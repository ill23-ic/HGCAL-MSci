"""Scientific contract tests and real CPU fixture training/inference smoke tests."""

import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import experiment_job_specs as jobs
import next_experiments as nx
import numpy as np
import torch
from clue_readout import clue
from data import parse_event, split_files
from io_utils import read_manifest
from test_benchmark import make_fixture


def dense_oracle(x, w, dc, rhoc, outlier=2.0):
    # Independent dense reference: global density sorting, parent label inheritance.
    d = np.linalg.norm(x[:, None] - x[None, :], axis=-1)
    rho = (d <= dc) @ w
    labels = np.full(len(x), -1, dtype=int)
    next_label = 0
    for i in sorted(range(len(x)), key=lambda i: (-rho[i], i)):
        higher = [
            j
            for j in range(len(x))
            if (rho[j] > rho[i] or (rho[j] == rho[i] and j < i))
            and d[i, j] <= max(1.0, outlier) * dc
        ]
        parent = min(higher, key=lambda j: (d[i, j], j)) if higher else None
        delta = d[i, parent] if parent is not None else np.inf
        if rho[i] >= rhoc and delta > dc:
            labels[i] = next_label
            next_label += 1
        elif rho[i] < rhoc and delta > outlier * dc:
            pass
        elif parent is not None:
            labels[i] = labels[parent]
    return labels


class NextExperimentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def invoke(self, args):
        with contextlib.redirect_stdout(io.StringIO()):
            nx.main(args)

    def test_clue_matches_independent_dense_reference(self):
        rng = np.random.default_rng(7)
        for dim in (2, 3, 8):
            x = rng.normal(size=(60, dim))
            for weights in (np.ones(60), rng.uniform(0, 3, 60)):
                for dc in (0.3, 1.0, 3.0):
                    actual = clue(x, weights, dc=dc, rhoc=3.0)
                    expected = dense_oracle(x, weights, dc, 3.0)
                    np.testing.assert_array_equal(actual < 0, expected < 0)
                    np.testing.assert_array_equal(
                        actual[:, None] == actual[None, :],
                        expected[:, None] == expected[None, :],
                    )

    def test_clue_clusters_ties_noise_and_input_validation(self):
        x = np.array([[0.0, 0.0], [0.1, 0.0], [5.0, 0.0], [5.1, 0.0], [20.0, 0.0]])
        result = clue(x, dc=0.3, rhoc=2.0)
        self.assertEqual(result.tolist(), [0, 0, 1, 1, -1])
        self.assertEqual(clue(np.zeros((3, 2)), dc=0.1, rhoc=2.0).tolist(), [0, 0, 0])
        self.assertTrue((clue(x, dc=0.3, rhoc=100.0) == -1).all())
        self.assertTrue((clue(x, dc=0.3, rhoc=2.0, min_cluster_size=3) == -1).all())
        self.assertEqual(len(clue(np.empty((0, 3)), dc=0.1, rhoc=2.0)), 0)
        for bad in (np.array([[np.nan, 0.0]]), np.ones(3)):
            with self.assertRaises(ValueError):
                clue(bad, dc=0.1, rhoc=2.0)

    def test_validation_split_is_model_cap_order_independent(self):
        from test_benchmark import record

        a = [parse_event(record(i, [0, 0, 1, 1]), 0, 42)[0] for i in range(20)]
        b = [
            parse_event(record(i, [0, 0, 1, 1]), 2, 43)[0] for i in reversed(range(20))
        ]
        ca, ra = nx.validation_halves(a)
        cb, rb = nx.validation_halves(b)
        self.assertEqual({a[i].event_id for i in ca}, {b[i].event_id for i in cb})
        self.assertFalse(set(ca) & set(ra))
        self.assertEqual(len(ca) + len(ra), 20)

    def test_seed_isolation_training_readout_and_frozen_records(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            data = root / "data"
            make_fixture(data)
            # Any accidental test access fails decompression.
            for path in split_files(data)["test"]:
                (data / path).write_text("TEST PAYLOAD MUST NEVER BE OPENED")
            common = ["--data-dir", str(data), "--device", "cpu", "--cpu-threads", "1"]
            outputs = []
            for seed in (42, 43):
                output = root / f"train{seed}"
                outputs.append(output)
                self.invoke(
                    [
                        "train",
                        *common,
                        "--output",
                        str(output),
                        "--epochs",
                        "2",
                        "--lc-cap",
                        "10",
                        "--batch-size",
                        "2",
                        "--train-seed",
                        str(seed),
                    ]
                )
                self.assertTrue((output / "PASS.json").is_file())
                self.assertFalse(list(output.rglob("test_*")))
            self.assertEqual(
                (outputs[0] / "manifest.json.gz").read_bytes(),
                (outputs[1] / "manifest.json.gz").read_bytes(),
            )
            weights = [
                torch.load(path / "transformer/best.pt", weights_only=True)["model"]
                for path in outputs
            ]
            self.assertTrue(
                any(not torch.equal(weights[0][k], weights[1][k]) for k in weights[0])
            )
            readout = root / "readout"
            self.invoke(
                [
                    "readout",
                    *common,
                    "--source-run",
                    str(outputs[0]),
                    "--output",
                    str(readout),
                    "--latent-dc",
                    ".2",
                    "--physical-dc",
                    "20",
                    "--rhoc",
                    "2",
                    "--evaluation-cap",
                    "0",
                ]
            )
            summary = json.loads((readout / "PASS.json").read_text())
            self.assertEqual(len(summary["comparisons"]), 5)
            settings = json.loads((readout / "settings.json").read_text())
            self.assertEqual(
                (settings["training_lc_cap"], settings["evaluation_lc_cap"]), (10, 0)
            )
            self.assertTrue(
                all(
                    len(indices) == 14
                    for indices in settings["evaluation_selected_indices"]
                )
            )
            self.assertFalse(
                set(map(tuple, settings["calibration_ids"]))
                & set(map(tuple, settings["reporting_ids"]))
            )
            with self.assertRaises(FileExistsError):
                self.invoke(
                    [
                        "readout",
                        *common,
                        "--source-run",
                        str(outputs[0]),
                        "--output",
                        str(readout),
                    ]
                )
            # Raw fingerprint protection is exercised by the actual loader.
            manifest = read_manifest(outputs[0] / "manifest.json.gz")
            entry = manifest["events"]["val"][0]
            (data / entry["file"]).write_text("changed")
            import gzip

            with self.assertRaises(gzip.BadGzipFile):
                self.invoke(
                    [
                        "readout",
                        *common,
                        "--source-run",
                        str(outputs[0]),
                        "--output",
                        str(root / "bad"),
                    ]
                )

    def test_paired_models_and_reference_manifest(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            data = root / "data"
            make_fixture(data)
            common = [
                "--data-dir",
                str(data),
                "--device",
                "cpu",
                "--cpu-threads",
                "1",
                "--epochs",
                "1",
                "--batch-size",
                "2",
            ]
            first, second = root / "a", root / "b"
            self.invoke(
                [
                    "train",
                    *common,
                    "--output",
                    str(first),
                    "--models",
                    "transformer",
                    "edgeconv",
                ]
            )
            self.invoke(
                [
                    "train",
                    *common,
                    "--output",
                    str(second),
                    "--reference-run",
                    str(first),
                    "--embedding-dim",
                    "4",
                ]
            )
            self.assertEqual(
                set(json.loads((first / "PASS.json").read_text())["models"]),
                {"transformer", "edgeconv"},
            )
            with self.assertRaisesRegex(ValueError, "cohort differs"):
                self.invoke(
                    [
                        "train",
                        *common,
                        "--output",
                        str(root / "bad"),
                        "--reference-run",
                        str(first),
                        "--train-events",
                        "2",
                    ]
                )
            with contextlib.redirect_stdout(io.StringIO()):
                jobs.main(
                    [
                        "plan",
                        "--group",
                        "dimensions",
                        "--source-run",
                        str(first),
                        "--data-dir",
                        str(data),
                        "--output-root",
                        str(root / "results"),
                        "--spec-dir",
                        str(root / "specs"),
                    ]
                )
            specs = list((root / "specs").glob("*.json"))
            self.assertEqual(len(specs), 6)
            for spec in specs:
                parsed = nx.parser().parse_args(json.loads(spec.read_text())["argv"])
                self.assertEqual(parsed.selection_seed, 42)

    def test_job_execution_and_submission_reservation(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            data = root / "data"
            make_fixture(data)
            spec = root / "job.json"
            spec.write_text(
                json.dumps(
                    {
                        "schema": 1,
                        "argv": [
                            "train",
                            "--data-dir",
                            str(data),
                            "--output",
                            str(root / "result"),
                            "--device",
                            "cpu",
                            "--cpu-threads",
                            "1",
                            "--epochs",
                            "1",
                            "--train-events",
                            "2",
                            "--val-events",
                            "2",
                        ],
                    }
                )
            )
            environment = dict(
                os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1"
            )
            execute = subprocess.run(
                [
                    sys.executable,
                    str(nx.HERE.parent / "run.py"),
                    "jobs",
                    "execute",
                    str(spec),
                ],
                capture_output=True,
                text=True,
                env=environment,
                timeout=90,
            )
            self.assertEqual(execute.returncode, 0, execute.stderr)
            self.assertTrue((root / "result/PASS.json").exists())
            submit = str(nx.HERE.parent / "scripts/hpc/submit_experiment_spec.sh")
            dry = subprocess.run(
                ["bash", submit, str(spec)], capture_output=True, text=True
            )
            self.assertEqual(dry.returncode, 0, dry.stderr)
            self.assertFalse(Path(str(spec) + ".submitted").exists())
            fake = root / "qsub"
            fake.write_text("#!/bin/bash\necho 123.fixture\n")
            fake.chmod(0o755)
            environment["HGCAL_QSUB"] = str(fake)
            first = subprocess.run(
                ["bash", submit, str(spec), "--submit"],
                capture_output=True,
                text=True,
                env=environment,
            )
            second = subprocess.run(
                ["bash", submit, str(spec), "--submit"],
                capture_output=True,
                text=True,
                env=environment,
            )
            self.assertEqual(first.returncode, 0, first.stderr)
            self.assertNotEqual(second.returncode, 0)
            receipt = Path(str(spec) + ".submitted/receipt.tsv").read_text()
            self.assertIn("123.fixture", receipt)


if __name__ == "__main__":
    unittest.main()

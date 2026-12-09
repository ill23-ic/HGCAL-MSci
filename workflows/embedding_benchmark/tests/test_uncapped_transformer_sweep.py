"""Real fixture exports and scheduler-contract checks for the uncapped study."""

import contextlib
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import next_experiments as nx
import numpy as np
import torch
import uncapped_transformer_sweep as tonight
from data import parse_event, scan_dataset
from io_utils import sha256, write_json
from run_diagnostics import diagnostic_indices, embedding_summary
from test_benchmark import make_fixture, record


class TonightTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def fixture_plan(self, root):
        data = root / "data"
        make_fixture(data)
        _, manifest = scan_dataset(data, 0, 42, {"train": None, "val": None})
        reference = root / "reference"
        reference.mkdir()
        write_json(reference / "manifest.json.gz", manifest, compressed=True)
        write_json(reference / "config.json", {"lc_cap": 0})
        with patch.object(
            tonight, "REFERENCE_DIGEST", sha256(reference / "manifest.json.gz")
        ):
            tonight.main(
                [
                    "plan",
                    "--source-run",
                    str(reference),
                    "--data-dir",
                    str(data),
                    "--output-root",
                    str(root / "runs"),
                ]
            )
        return root / "runs/PLAN.json", data

    def test_exact_requested_runs_and_shared_control(self):
        with (
            tempfile.TemporaryDirectory() as temporary,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            path, _ = self.fixture_plan(Path(temporary))
            plan = tonight.load_plan(path)
            self.assertEqual(len(plan["runs"]), 12)
            parsed = [
                nx.parser().parse_args(json.loads(Path(r["spec"]).read_text())["argv"])
                for r in plan["runs"]
            ]
            self.assertEqual(
                {a.embedding_dim for a in parsed if a.epochs == 100 and a.layers == 3},
                {2, 3, 4, 8, 16, 32},
            )
            self.assertEqual(
                {a.layers for a in parsed if a.epochs == 100 and a.embedding_dim == 3},
                {2, 3, 4, 5, 6},
            )
            self.assertEqual(
                {a.epochs for a in parsed if a.embedding_dim == 3 and a.layers == 3},
                {60, 100, 150},
            )
            self.assertTrue(
                all(
                    a.lc_cap == 0
                    and a.loss == "supcon"
                    and a.microbatch_size == 8
                    and a.diagnostic_events == 24
                    for a in parsed
                )
            )
            before = list((path.parent).iterdir())
            tonight.main(["submit", "--plan", str(path), "--preset", "all"])
            self.assertEqual(before, list(path.parent.iterdir()))
            spec = Path(plan["runs"][0]["spec"])
            spec.write_text(spec.read_text() + " ")
            with self.assertRaisesRegex(ValueError, "specification changed"):
                tonight.load_plan(path)

    def test_real_uncapped_training_exports_and_test_isolation(self):
        with (
            tempfile.TemporaryDirectory() as temporary,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            root = Path(temporary)
            path, data = self.fixture_plan(root)
            plan = tonight.load_plan(path)
            # Poison the test files: training and diagnostic snapshots cannot decode them.
            from data import split_files

            for name in split_files(data)["test"]:
                (data / name).write_text("DO NOT OPEN TEST")
            output = root / "smoke"
            nx.main(
                [
                    "train",
                    "--data-dir",
                    str(data),
                    "--output",
                    str(output),
                    "--reference-run",
                    plan["source_run"],
                    "--epochs",
                    "2",
                    "--lc-cap",
                    "0",
                    "--device",
                    "cpu",
                    "--cpu-threads",
                    "1",
                    "--batch-size",
                    "2",
                    "--embedding-dim",
                    "8",
                    "--layers",
                    "5",
                    "--export-val-embeddings",
                    "--diagnostic-events",
                    "3",
                    "--diagnostic-epochs",
                    "1",
                    "2",
                ]
            )
            config = json.loads((output / "config.json").read_text())
            self.assertEqual(config["models"]["transformer"]["dropout"], 0.0)
            self.assertTrue((output / "PASS.json").exists())
            best = output / "transformer/diagnostics/best"
            metadata = json.loads((best / "SNAPSHOT.json").read_text())
            self.assertFalse(metadata["test_records_opened"])
            self.assertEqual(len(metadata["files"]), 3)
            for item in metadata["files"]:
                with np.load(best / item["file"], allow_pickle=False) as saved:
                    self.assertEqual(saved["raw"].shape, (14, 8))
                    self.assertEqual(len(saved["selected_indices"]), 14)
                    self.assertIn("reco", saved.files)
                    self.assertTrue(np.isfinite(saved["unit"]).all())
                self.assertEqual(sha256(best / item["file"]), item["sha256"])
            self.assertTrue((best / "fragmentation.csv").exists())
            self.assertTrue(
                (output / "transformer/diagnostics/epoch_001/SNAPSHOT.json").exists()
            )
            cache = output / "transformer/validation_embeddings"
            index = json.loads((cache / "CACHE.json").read_text())
            from io_utils import read_manifest

            self.assertEqual(
                len(index["files"]),
                len(read_manifest(output / "manifest.json.gz")["events"]["val"]),
            )
            self.assertEqual(
                index["checkpoint_sha256"], sha256(output / "transformer/best.pt")
            )
            for item in index["files"]:
                with np.load(cache / item["file"], allow_pickle=False) as saved:
                    self.assertEqual(saved["raw"].shape, (14, 8))
            # Diagnostics must not change weights, losses or RNG consumed by training.
            control = root / "control"
            nx.main(
                [
                    "train",
                    "--data-dir",
                    str(data),
                    "--output",
                    str(control),
                    "--reference-run",
                    plan["source_run"],
                    "--epochs",
                    "2",
                    "--lc-cap",
                    "0",
                    "--device",
                    "cpu",
                    "--cpu-threads",
                    "1",
                    "--batch-size",
                    "2",
                    "--embedding-dim",
                    "8",
                    "--layers",
                    "5",
                ]
            )
            a = torch.load(output / "transformer/last.pt", weights_only=True)["model"]
            b = torch.load(control / "transformer/last.pt", weights_only=True)["model"]
            self.assertTrue(all(torch.equal(a[k], b[k]) for k in a))

    def test_diagnostic_selection_and_collapse_known_geometry(self):
        events = [
            parse_event(record(i, [0, 0] + [1] * (i + 2)), 0, 42)[0] for i in range(12)
        ]
        selected = diagnostic_indices(events, 6)
        reverse = list(reversed(events))
        self.assertEqual(
            {events[i].event_id for i in selected},
            {reverse[i].event_id for i in diagnostic_indices(reverse, 6)},
        )
        self.assertEqual(len(set(selected)), 6)
        summary, _, _ = embedding_summary(np.ones((4, 3)), np.array([0, 0, 1, -1]), 42)
        self.assertEqual(summary["unit_effective_rank"], 0.0)
        self.assertEqual(summary["valid_supcon_anchors"], 2)
        self.assertEqual(summary["n_labelled"], 3)

    def test_two_lane_submissions_are_gated_and_duplicate_safe(self):
        with (
            tempfile.TemporaryDirectory() as temporary,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            root = Path(temporary)
            plan, _ = self.fixture_plan(root)
            log = root / "qsub.jsonl"
            fake = root / "qsub"
            fake.write_text(
                "#!"
                + sys.executable
                + "\nimport json,sys\nfrom pathlib import Path\n"
                + f"p=Path({str(log)!r})\n"
                + "n=len(p.read_text().splitlines()) if p.exists() else 0\n"
                + 'with p.open("a") as f: f.write(json.dumps(sys.argv[1:])+"\\n")\n'
                + 'print(str(100+n)+".fixture")\n'
            )
            fake.chmod(0o755)
            environment = {"HGCAL_QSUB": str(fake), "HGCAL_PYTHON": sys.executable}
            with patch.dict(os.environ, environment):
                tonight.main(
                    [
                        "submit",
                        "--plan",
                        str(plan),
                        "--preset",
                        "core",
                        "--lanes",
                        "2",
                        "--submit",
                    ]
                )
                with self.assertRaises(ValueError):
                    tonight.main(
                        ["submit", "--plan", str(plan), "--preset", "core", "--submit"]
                    )
            commands = [json.loads(v) for v in log.read_text().splitlines()]
            self.assertEqual(len(commands), 4)
            self.assertTrue(any("profile_uncapped_sweep.pbs" in v for v in commands[0]))
            self.assertIn("depend=afterok:100.fixture", commands[1])
            self.assertIn("depend=afterok:100.fixture", commands[2])
            self.assertIn(
                "depend=afterok:100.fixture,afterany:102.fixture", commands[3]
            )
            self.assertIn("walltime=06:00:00", commands[1])
            self.assertIn("walltime=04:00:00", commands[2])
            self.assertIn("walltime=08:00:00", commands[3])
            self.assertEqual(len(list(plan.parent.glob("submission-*/*.json"))), 5)

    def test_wrong_reference_rejected_before_output_creation(self):
        with (
            tempfile.TemporaryDirectory() as temporary,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            root = Path(temporary)
            plan, data = self.fixture_plan(root)
            source = json.loads(plan.read_text())["source_run"]
            with self.assertRaisesRegex(ValueError, "Reference manifest differs"):
                tonight.main(
                    [
                        "plan",
                        "--source-run",
                        source,
                        "--data-dir",
                        str(data),
                        "--output-root",
                        str(root / "bad"),
                    ]
                )
            self.assertFalse((root / "bad").exists())


if __name__ == "__main__":
    unittest.main()

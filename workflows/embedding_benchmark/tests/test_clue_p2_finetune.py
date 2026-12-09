"""End-to-end tests for the P2 fine-tuning CLI on the synthetic fixture."""

import contextlib
import csv
import io
import json
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import clue_p1_tune as p1
import clue_p2_finetune as p2
import numpy as np
import torch
from clue_reference import reference_clue
from data import scan_dataset
from io_utils import sha256, write_json
from models import ModelConfig

try:
    from test_benchmark import make_fixture
except ImportError:  # loaded as tests.test_clue_p2_finetune
    from tests.test_benchmark import make_fixture
from train import train_both


def stub_native(points, weights, dc, rhoc, do, dm, *, method="auto", kernel=None):
    """Deterministic stand-in when the CLUEstering binding is unavailable."""
    res = reference_clue(points, weights, dc, rhoc, do, dm, kernel=kernel)
    return res["labels"], "stub-reference"


def native_available():
    try:
        p1.native_labels(
            np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=np.float32),
            np.ones(2),
            0.2,
            0.5,
            1.4,
            0.6,
            method="auto",
        )
        return True
    except Exception:
        return False


class P2FinetuneTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def fixture(self, root):
        data = root / "data"
        make_fixture(data)
        events, manifest = scan_dataset(
            data, 0, 42, {"train": None, "val": None, "test": None}
        )
        config = dict(
            lc_cap=0,
            mode="full",
            train=dict(
                epochs=1,
                batch_size=8,
                microbatch_size=8,
                lr=1e-4,
                weight_decay=0.01,
                grad_clip=1.0,
                seed=42,
                bf16=False,
                temperature=0.1,
                checkpoint_every=100,
                milestone_every=0,
                warmup=0.05,
            ),
            evaluation=dict(
                cosine_cut=0.5,
                truth_energy_fraction=0.7,
                reco_energy_fraction=0.5,
                min_cluster_size=2,
                core_threshold=0.4,
                outlier_delta_min=0.05,
            ),
            models={
                k: asdict(ModelConfig(k, dropout=0.0))
                for k in ("transformer", "edgeconv")
            },
            loss=dict(name="supervised_infonce", temperature=0.1, precision="float32"),
        )
        source = root / "reference"
        source.mkdir()
        write_json(source / "config.json", config)
        write_json(source / "manifest.json.gz", manifest, compressed=True)
        digest = sha256(source / "manifest.json.gz")
        train_both(source, events, config, digest, torch.device("cpu"), lambda: None)
        (source / "evaluation").mkdir()
        write_json(
            source / "evaluation" / "summary.json",
            dict(selected_thresholds=dict(transformer=0.05, edgeconv=0.05)),
        )
        # Poison the test payload: runtime must never open these files.
        for file in manifest["file_splits"]["test"]:
            (data / file).write_bytes(b"NOT A GZIP TEST PAYLOAD")
        return source, config, manifest, digest, data

    def args(self, mode, source, data, output, **kw):
        base = dict(
            mode=mode,
            arm=None,
            arms=None,
            pilot_only=False,
            source_run=source,
            data_dir=data,
            output=output,
            device="cpu",
            forest_backend="reference",
            native="auto",
            workers=1,
            retune_trials=4,
            epochs=1,
            cpu_threads=1,
        )
        base.update(kw)
        return SimpleNamespace(**base)

    def train(self, root, name, **kw):
        args = self.args(
            "train", root["source"], root["data"], root["root"] / name, **kw
        )
        with patch.object(
            p2,
            "reference",
            return_value=(
                root["source"],
                root["config"],
                root["manifest"],
                root["digest"],
            ),
        ):
            if not root["native"]:
                with (
                    patch.object(p1, "native_labels", side_effect=stub_native),
                    patch.object(p2, "native_labels", side_effect=stub_native),
                ):
                    p2.run(args)
            else:
                p2.run(args)
        return args.output

    def setUp(self):
        self._temp = tempfile.TemporaryDirectory()
        self.addCleanup(self._temp.cleanup)
        root = Path(self._temp.name)
        source, config, manifest, digest, data = self.fixture(root)
        self.root = dict(
            root=root,
            source=source,
            config=config,
            manifest=manifest,
            digest=digest,
            data=data,
            native=native_available(),
        )

    def test_train_a3_then_a0_then_compare(self):
        out_a3 = self.train(self.root, "arm_a3", arm="A3", forest_backend="torch")
        run = json.loads((out_a3 / "RUN.json").read_text())
        self.assertEqual(run["status"], "complete")
        self.assertFalse(run["test_records_opened"])
        self.assertEqual(run["arm"], "A3")
        self.assertEqual(run["train"]["epochs"], 1)
        summary = json.loads((out_a3 / "SUMMARY.json").read_text())
        self.assertEqual(summary["status"], "ok")
        self.assertEqual(summary["arm"], "A3")
        self.assertFalse(summary["test_records_opened"])
        self.assertEqual(summary["diag_parity_failed"], [])
        self.assertTrue((out_a3 / "transformer" / "best.pt").is_file())
        self.assertTrue((out_a3 / "transformer" / "loss_curve.csv").is_file())
        with (out_a3 / "transformer" / "loss_curve.csv").open(newline="") as stream:
            curve = list(csv.DictReader(stream))
        self.assertEqual(len(curve), 1)
        self.assertIn("train_supcon", curve[0])
        self.assertIn("train_follower", curve[0])
        # Scoring outputs: retune, readout summary, per-event CSVs, cache.
        with (out_a3 / "retune_trials.csv").open(newline="") as stream:
            trials = list(csv.DictReader(stream))
        self.assertEqual(len(trials), 4 + 1 + len(p1.ARCHIVED_GRID))
        self.assertTrue((out_a3 / "retune_selected.json").is_file())
        readouts = json.loads((out_a3 / "readout_summary.json").read_text())
        seen = {(r["readout"], r["half"]) for r in readouts["readouts"]}
        self.assertEqual(
            seen, {(r, h) for r in p2.READOUTS for h in ("calibration", "reporting")}
        )
        for name in (
            "calibration_events.csv",
            "reporting_events.csv",
            "diag_category_totals.csv",
        ):
            self.assertTrue((out_a3 / name).is_file(), name)
        cache = json.loads((out_a3 / "CACHE.json").read_text())
        for item in cache["files"]:
            self.assertTrue((out_a3 / "validation_embeddings" / item["file"]).is_file())
        # best.pt reloads under the archived manifest fingerprint.
        model, state = p2.reload_trained(
            out_a3 / "transformer" / "best.pt",
            self.root["digest"],
            self.root["config"],
            torch.device("cpu"),
        )
        self.assertIn("model", state)
        # A0 control arm.
        out_a0 = self.train(self.root, "arm_a0", arm="A0")
        self.assertEqual(
            json.loads((out_a0 / "SUMMARY.json").read_text())["status"], "ok"
        )
        # Compare A3 vs A0.
        compare_out = self.root["root"] / "compare"
        with contextlib.redirect_stdout(io.StringIO()):
            code = p2.run(
                self.args(
                    "compare", None, None, compare_out, arms=[str(out_a0), str(out_a3)]
                )
            )
        self.assertEqual(code, 0)
        with (compare_out / "comparison.csv").open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(
            {(r["arm"], r["readout"]) for r in rows},
            {("A3", "frozen"), ("A3", "retuned")},
        )
        with (compare_out / "bootstrap.csv").open(newline="") as stream:
            self.assertEqual(len(list(csv.DictReader(stream))), 2 * 4)
        self.assertTrue((compare_out / "category_shift.csv").is_file())
        self.assertEqual(
            json.loads((compare_out / "SUMMARY.json").read_text())["status"], "ok"
        )

    def test_pilot_only_records_all_arms(self):
        args = self.args(
            "train",
            self.root["source"],
            self.root["data"],
            self.root["root"] / "pilot",
            pilot_only=True,
            arms=list(p2.ARMS),
        )
        with patch.object(
            p2,
            "reference",
            return_value=(
                self.root["source"],
                self.root["config"],
                self.root["manifest"],
                self.root["digest"],
            ),
        ):
            p2.run(args)
        out = args.output
        run = json.loads((out / "RUN.json").read_text())
        self.assertEqual(run["status"], "pilot_complete")
        pilot = json.loads((out / "PILOT.json").read_text())
        seen = {(r["arm"], r["forest_backend"]) for r in pilot["updates"]}
        expected = {
            (arm, backend)
            for arm in p2.ARMS
            for backend in (
                ("reference", "torch") if arm in ("A3", "A4", "A5") else ("reference",)
            )
        }
        self.assertEqual(seen, expected)
        for record in pilot["updates"]:
            self.assertGreater(record["seconds"], 0.0)
            self.assertTrue(np.isfinite(record["loss"]))
        # No checkpoint or scoring artefacts in pilot mode.
        self.assertFalse((out / "transformer" / "best.pt").exists())
        self.assertFalse((out / "SUMMARY.json").exists())


if __name__ == "__main__":
    unittest.main()

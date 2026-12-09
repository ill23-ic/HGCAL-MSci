"""Real CPU resume equivalence, data isolation and schedule fork regression tests."""

import contextlib
import copy
import io
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np
import scipy
import summarize_transformer_study as summarize
import torch
import transformer_study as study
from data import epoch_order, scan_dataset, split_files
from io_utils import sha256, write_json
from models import Encoder, ModelConfig
from test_benchmark import make_fixture
from train import TrainConfig, TrainingRun


class StudyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.data, self.source = self.root / "data", self.root / "source"
        make_fixture(self.data)
        self.source.mkdir()
        with contextlib.redirect_stdout(io.StringIO()):
            self.events, self.manifest = scan_dataset(
                self.data, 0, 42, {"train": None, "val": None, "test": None}
            )
        write_json(self.source / "manifest.json.gz", self.manifest, compressed=True)
        self.digest = sha256(self.source / "manifest.json.gz")
        cfg = TrainConfig(
            epochs=4, batch_size=8, checkpoint_every=1000, milestone_every=1
        )
        model_cfg = ModelConfig("transformer", width=16, heads=4, layers=1, dropout=0)
        from dataclasses import asdict

        self.config = {
            "data_dir": str(self.data),
            "lc_cap": 0,
            "gpu": "cpu",
            "versions": {
                "torch": str(torch.__version__),
                "numpy": np.__version__,
                "scipy": scipy.__version__,
            },
            "train": asdict(cfg),
            "models": {"transformer": asdict(model_cfg)},
            "evaluation": {
                "thresholds": [0.035, 0.05, 0.075],
                "min_cluster_size": 1,
                "truth_overlap_cut": 0.7,
                "reco_overlap_cut": 0.5,
                "pairs_per_class": 8,
            },
        }
        write_json(self.source / "config.json", self.config)
        self.boundaries = study.update_boundaries(self.events["train"], cfg, 6)
        torch.manual_seed(42)
        with contextlib.redirect_stdout(io.StringIO()):
            run = TrainingRun(
                Encoder(model_cfg),
                model_cfg,
                cfg,
                self.source / "transformer",
                self.digest,
                torch.device("cpu"),
                self.boundaries[4],
            )
            for epoch in range(1, 5):
                run.train_epoch(
                    epoch,
                    epoch_order(len(self.events["train"]), 42, epoch),
                    self.events["train"],
                    self.events["val"],
                    lambda: None,
                )
        self.plan = study.read_json(study.DEFAULT_PLAN)
        self.plan.update(
            manifest_sha256=self.digest,
            baseline={"lc_cap": 0, "models.transformer.dropout": 0},
            core_sha256={},
            monitor_events=2,
            monitor_every=1,
            diagnostic_every_updates=1,
        )
        self.plan["runs"] = {
            "control": {
                "schedule": "original_cosine",
                "start_epoch": 2,
                "end_epoch": 3,
            },
            "hold1e4": {
                "schedule": "hold_then_decay",
                "start_epoch": 2,
                "hold_lr": 0.0001,
                "cooldown_epoch": 3,
                "end_epoch": 4,
            },
            "hold3e5": {
                "schedule": "hold_then_decay",
                "start_epoch": 2,
                "hold_lr": 0.00003,
                "cooldown_epoch": 3,
                "end_epoch": 4,
            },
            "extend150": {
                "schedule": "hold_then_decay",
                "start_epoch": 3,
                "cooldown_epoch": 5,
                "end_epoch": 6,
            },
        }
        self.plan_path = self.root / "plan.json"
        write_json(self.plan_path, self.plan)
        self.cohort = self.root / "cohort"
        self.cohort.mkdir()
        # All study actions must succeed while the test payload is unreadable.
        (self.data / split_files(self.data)["test"][0]).write_text(
            "DO NOT OPEN TEST PAYLOAD"
        )

    def invoke(self, label, *extra):
        args = [
            "--plan",
            str(self.plan_path),
            "run",
            "--run",
            label,
            "--source-run",
            str(self.source),
            "--output",
            str(self.cohort / label),
            "--device",
            "cpu",
            "--cpu-threads",
            "1",
        ]
        if label != "control":
            args += ["--control-pass", str(self.cohort / "control/PASS.json")]
        with contextlib.redirect_stdout(io.StringIO()):
            study.main([*args, *extra])

    def test_control_preserves_exact_weights_adam_state_scheduler_and_source(self):
        checkpoint = self.source / "transformer/epoch_002.pt"
        before = sha256(checkpoint)
        self.invoke("control")
        original = torch.load(
            self.source / "transformer/epoch_003.pt", weights_only=True
        )
        resumed = torch.load(
            self.cohort / "control/transformer/epoch_003.pt", weights_only=True
        )
        for key in original["model"]:
            torch.testing.assert_close(
                original["model"][key], resumed["model"][key], rtol=0, atol=0
            )
        for parameter, state in original["optimizer"]["state"].items():
            for key, value in state.items():
                torch.testing.assert_close(
                    value, resumed["optimizer"]["state"][parameter][key], rtol=0, atol=0
                )
        self.assertEqual(original["scheduler"], resumed["scheduler"])
        self.assertEqual(before, sha256(checkpoint))
        self.assertTrue(
            study.read_json(self.cohort / "control/PASS.json")["replay_passed"]
        )
        self.assertFalse(list(self.cohort.rglob("test_*")))

    def test_held_rate_and_extension_preserve_pre_cooldown_state(self):
        self.invoke("control")
        self.invoke("hold1e4")
        parent = self.cohort / "hold1e4/transformer/epoch_003.pt"
        self.invoke("extend150", "--parent-checkpoint", str(parent))
        terminal = torch.load(
            self.cohort / "extend150/transformer/epoch_006.pt", weights_only=True
        )
        self.assertEqual(terminal["steps"], self.boundaries[6])
        self.assertEqual(terminal["scheduler"]["_last_lr"], [0.0, 0.0])
        receipt = study.read_json(self.cohort / "extend150/PASS.json")
        self.assertFalse(receipt["test_records_opened"])
        diagnostics = study.read_curve(self.cohort / "extend150/update_diagnostics.csv")
        self.assertEqual(float(diagnostics[0]["lr"]), 0.0001)
        self.assertTrue(
            all(float(r["gradient_norm_before_clip"]) >= 0 for r in diagnostics)
        )
        for name in ("best", "epoch_006"):
            result = study.read_json(
                self.cohort / "extend150/evaluation" / name / "summary.json"
            )
            self.assertEqual(result["metrics"]["events"], len(self.events["val"]))
            self.assertEqual(result["pair_seed"], 42)

    def test_source_and_control_guards_fail_before_output_is_created(self):
        self.plan["baseline"]["models.transformer.dropout"] = 0.1
        write_json(self.plan_path, self.plan)
        with self.assertRaisesRegex(ValueError, "Baseline mismatch"):
            self.invoke("control")
        self.plan["baseline"]["models.transformer.dropout"] = 0
        write_json(self.plan_path, self.plan)
        with self.assertRaises(FileNotFoundError):
            self.invoke("hold1e4")
        self.assertFalse((self.cohort / "hold1e4").exists())

    def test_manifest_mutation_and_partial_epoch_are_rejected(self):
        state = torch.load(self.source / "transformer/epoch_002.pt", weights_only=True)
        state["epoch_complete"] = False
        broken = self.root / "partial.pt"
        torch.save(state, broken)
        with self.assertRaisesRegex(ValueError, "completed epoch"):
            study.load_checkpoint(broken, self.config, self.digest)
        bad = copy.deepcopy(self.manifest)
        bad["events"]["train"][0]["record_sha256"] = "changed"
        with (
            contextlib.redirect_stdout(io.StringIO()),
            self.assertRaisesRegex(ValueError, "raw records"),
        ):
            study.scan_frozen(
                self.source, self.config, bad, self.data, ("train", "val"), lambda: None
            )

    def test_control_mismatch_does_not_write_pass(self):
        curve = self.source / "transformer/loss_curve.csv"
        rows = study.read_curve(curve)
        rows[2]["validation_loss"] = "100"
        from io_utils import write_csv

        write_csv(curve, rows)
        with self.assertRaisesRegex(
            ValueError, "Control replay validation_loss mismatch"
        ):
            self.invoke("control")
        self.assertFalse((self.cohort / "control/PASS.json").exists())

    def test_audit_and_comparison_are_validation_only(self):
        self.invoke("control")
        self.invoke("hold1e4")
        self.invoke("hold3e5")
        with contextlib.redirect_stdout(io.StringIO()):
            study.main(
                [
                    "--plan",
                    str(self.plan_path),
                    "audit",
                    "--source-run",
                    str(self.source),
                    "--output",
                    str(self.cohort / "audit"),
                    "--device",
                    "cpu",
                    "--cpu-threads",
                    "1",
                ]
            )
            summarize.main([str(self.cohort), "--plan", str(self.plan_path)])
        report = study.read_json(self.cohort / "comparison.json")
        self.assertEqual(len(report["comparisons"]), 2)
        self.assertFalse(report["test_records_opened"])
        self.assertFalse(list(self.cohort.rglob("test_*")))

    def test_bootstrap_rejects_changed_population_and_uses_pooled_counts(self):
        row = dict(
            run="1",
            luminosityBlock="1",
            event="1",
            file="x",
            line_index="0",
            original_lcs="2",
            selected_lcs="2",
            labelled_lcs="2",
            truth_showers="2",
            reco_labelled="4",
            matched_showers="1",
            ari="0.2",
        )
        other = dict(row, matched_showers="2", ari="0.4")
        result = summarize.paired_intervals([row], [other], reps=10)
        np.testing.assert_allclose(result["matching_efficiency"], [0.5, 0.5])
        np.testing.assert_allclose(result["matching_purity"], [0.25, 0.25])
        with self.assertRaisesRegex(ValueError, "populations differ"):
            summarize.paired_intervals([row], [dict(other, selected_lcs="3")])

    def test_schedule_boundaries_and_foreign_prefix_rejection(self):
        cfg = TrainConfig(**self.config["train"])
        spec = self.plan["runs"]["hold1e4"]
        self.assertEqual(
            study.absolute_lr(self.boundaries[3], spec, cfg, self.boundaries), 0.0001
        )
        self.assertEqual(
            study.absolute_lr(self.boundaries[4], spec, cfg, self.boundaries), 0
        )
        self.invoke("control")
        self.invoke("hold1e4")
        parent = self.cohort / "hold1e4/transformer/epoch_003.pt"
        shutil.copy2(
            self.cohort / "hold1e4/transformer/epoch_004.pt",
            parent.with_name("best_through_epoch_003.pt"),
        )
        with self.assertRaisesRegex(ValueError, "after the fork"):
            self.invoke("extend150", "--parent-checkpoint", str(parent))

    def test_submission_dry_run_and_duplicate_protection(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for name in ("submit_transformer_study.sh", "run_transformer_study.pbs"):
                shutil.copy2(study.ROOT / "scripts/hpc" / name, root / name)
            mock = root / "qsub"
            mock.write_text('#!/bin/bash\nprintf "12345.pbs-8\\n"\n')
            mock.chmod(0o755)
            env = dict(os.environ, HGCAL_QSUB=str(mock))
            dry = subprocess.run(
                [
                    "bash",
                    "submit_transformer_study.sh",
                    "control",
                    "results/cohort",
                    "--dry-run",
                ],
                cwd=root,
                env=env,
                text=True,
                capture_output=True,
                check=True,
            )
            self.assertIn("DRY RUN", dry.stdout)
            self.assertFalse((root / "results").exists())
            command = [
                "bash",
                "submit_transformer_study.sh",
                "control",
                "results/cohort",
            ]
            subprocess.run(
                command, cwd=root, env=env, text=True, capture_output=True, check=True
            )
            duplicate = subprocess.run(
                command, cwd=root, env=env, text=True, capture_output=True
            )
            self.assertNotEqual(duplicate.returncode, 0)
            self.assertIn("already reserved", duplicate.stderr)
            self.assertEqual(
                len((root / "results/cohort/jobs.tsv").read_text().splitlines()), 1
            )


if __name__ == "__main__":
    unittest.main()

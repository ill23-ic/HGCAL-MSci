"""Effective-batch math, uncapped pipeline, pilot safety and mocked PBS submission."""

import contextlib
import copy
import csv
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import benchmark
import evaluate
import torch
import uncapped100
from data import parse_event, split_files
from io_utils import read_manifest
from models import Encoder, ModelConfig
from test_benchmark import make_fixture, record
from train import TrainConfig, TrainingRun


class UncappedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_accumulation_preserves_event_mean_partial_batches_and_update_count(self):
        labels = ([0, 0, 1, 1, -1], [0, 1, 2, -1], [1, 1, 1, 2, 2, -1], [0, 0, 1], [0])
        events = [parse_event(record(i, lab), 0, 42)[0] for i, lab in enumerate(labels)]
        with tempfile.TemporaryDirectory() as tmp:
            for kind in ("transformer", "edgeconv"):
                torch.manual_seed(42)
                model_config = ModelConfig(kind, width=16, heads=4, layers=1, dropout=0)
                model = Encoder(model_config)
                runs = []
                for micro in (None, 2):
                    cfg = TrainConfig(
                        batch_size=8, microbatch_size=micro, grad_clip=0.1
                    )
                    run = TrainingRun(
                        copy.deepcopy(model),
                        model_config,
                        cfg,
                        Path(tmp) / f"{kind}_{micro}",
                        "fixture",
                        torch.device("cpu"),
                        10,
                    )
                    # SGD makes this an update-equivalence check without Adam's
                    # sensitivity to floating-point signs on near-zero gradients.
                    run.optimizer = torch.optim.SGD(run.model.parameters(), lr=0.01)
                    run.scheduler = torch.optim.lr_scheduler.LambdaLR(
                        run.optimizer, lambda _: 1
                    )
                    runs.append(run)
                # Five events form a partial effective batch; two have no positives.
                losses = [r.update_batch(events) for r in runs]
                self.assertAlmostEqual(*losses, places=5)
                for a, b in zip(runs[0].model.parameters(), runs[1].model.parameters()):
                    torch.testing.assert_close(a, b, atol=1e-6, rtol=1e-5)
                for r in runs:
                    self.assertEqual(r.steps, 1)
                    self.assertEqual(r.scheduler.last_epoch, 1)
                    self.assertEqual(r.update_batch([events[1], events[4]]), 0)
                    self.assertEqual(r.steps, 1)
                self.assertAlmostEqual(
                    runs[0].validate(events, lambda: None),
                    runs[1].validate(events, lambda: None),
                    places=5,
                )

    def test_uncapped_pipeline_uses_microbatches_and_retains_milestones(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = root / "data"
            make_fixture(data)
            argv = [
                "benchmark.py",
                "run",
                "--mode",
                "full",
                "--epochs",
                "2",
                "--data-dir",
                str(data),
                "--output-root",
                str(root / "results"),
                "--device",
                "cpu",
                "--cpu-threads",
                "1",
                "--lc-cap",
                "0",
                "--batch-size",
                "8",
                "--microbatch-size",
                "2",
                "--milestone-every",
                "1",
            ]
            with (
                patch.object(sys, "argv", argv),
                patch.object(
                    evaluate, "infer_events", wraps=evaluate.infer_events
                ) as inference,
                contextlib.redirect_stdout(io.StringIO()),
            ):
                benchmark.main()
            self.assertTrue(all(call.args[2] == 2 for call in inference.call_args_list))
            full = next((root / "results").glob("full-*"))
            manifest = read_manifest(full / "manifest.json.gz")
            for part in manifest["events"].values():
                for event in part:
                    self.assertEqual(event["selected_indices"], list(range(14)))
            config = json.loads((full / "config.json").read_text())
            self.assertEqual(config["lc_cap"], 0)
            self.assertEqual(config["train"]["batch_size"], 8)
            self.assertEqual(config["train"]["microbatch_size"], 2)
            for kind in ("transformer", "edgeconv"):
                for epoch in (1, 2):
                    checkpoint = torch.load(
                        full / kind / f"epoch_{epoch:03d}.pt", weights_only=True
                    )
                    self.assertEqual(checkpoint["epoch"], epoch)
                    self.assertTrue(checkpoint["epoch_complete"])
                    self.assertEqual(checkpoint["steps"], epoch * 2)
            self.assertTrue((full / "PASS.json").is_file())

    def test_pilot_selection_profiles_both_encoders_without_test_records(self):
        events = [
            parse_event(record(i, [0] * (3 + i) + [1, 1]), 0, 42)[0] for i in range(4)
        ]

        class Unreadable:
            def __iter__(self):
                raise AssertionError("Test records must not be used by pilot")

        samples = uncapped100.select_pilot_events(
            {"train": events, "val": events, "test": Unreadable()}
        )
        self.assertEqual(len(samples["stress_train"][0].labels), 8)
        cfg = uncapped100.pilot_config(1)
        for model in cfg["models"].values():
            model.update(width=16, heads=4, layers=1)
        with (
            tempfile.TemporaryDirectory() as tmp,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            result = uncapped100.profile_candidate(
                samples, cfg, Path(tmp) / "profile", "cpu"
            )
        self.assertEqual(result["status"], "ok")
        self.assertEqual(set(result["timings"]), {"transformer", "edgeconv"})
        self.assertFalse(
            uncapped100.candidate_fits(result, 0.8)
        )  # CPU isn't GPU evidence.
        self.assertTrue(
            uncapped100.candidate_fits(
                {"status": "ok", "peak_device_fraction": 0.7}, 0.8
            )
        )
        self.assertFalse(
            uncapped100.candidate_fits(
                {"status": "ok", "peak_device_fraction": 0.9}, 0.8
            )
        )
        self.assertFalse(uncapped100.candidate_fits({"status": "oom"}, 0.8))
        cmd = uncapped100.long_command(Path("data"), Path("out"), 2, 4)
        args = dict(zip(cmd[4::2], cmd[5::2]))
        self.assertEqual(args["--epochs"], "100")
        self.assertEqual(args["--lc-cap"], "0")
        self.assertEqual(args["--batch-size"], "8")
        self.assertEqual(args["--microbatch-size"], "2")
        self.assertEqual(args["--milestone-every"], "20")

    def test_pbs_launcher_submits_one_job_and_logs_failure(self):
        source = Path(__file__).resolve().parents[1] / "scripts/hpc"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ("submit_uncapped100.sh", "run_uncapped100.pbs"):
                shutil.copy2(source / name, root / name)
            mock = root / "qsub"
            mock.write_text(
                '#!/bin/bash\nset -eu\nprintf "%s\\n" "$HGCAL_UNCAPPED_PILOT_ONLY|$*" >> "$MOCK_RECEIPT"\nif [[ "${MOCK_FAIL:-0}" == 1 ]]; then exit 1; fi\nprintf "99999.pbs-8\\n"\n'
            )
            mock.chmod(0o755)
            env = dict(
                os.environ, HGCAL_QSUB=str(mock), MOCK_RECEIPT=str(root / "calls")
            )
            dry = subprocess.run(
                ["bash", "submit_uncapped100.sh", "--dry-run"],
                cwd=root,
                env=env,
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertIn("100 epochs", dry.stdout)
            self.assertFalse((root / "results").exists())
            subprocess.run(
                ["bash", "submit_uncapped100.sh"],
                cwd=root,
                env=env,
                capture_output=True,
                text=True,
                check=True,
            )
            calls = (root / "calls").read_text().splitlines()
            self.assertEqual(len(calls), 1)
            self.assertIn("0|-N hgu100", calls[0])
            receipt = next((root / "results").glob("*/jobs.tsv"))
            with receipt.open() as stream:
                rows = list(csv.DictReader(stream, delimiter="\t"))
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["pbs_job_id"], "99999.pbs-8")
            pilot = subprocess.run(
                ["bash", "submit_uncapped100.sh", "--pilot-only"],
                cwd=root,
                env=env,
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertIn("99999.pbs-8", pilot.stdout)
            self.assertIn("1|-N hgu100pilot", (root / "calls").read_text())
            failed = subprocess.run(
                ["bash", "submit_uncapped100.sh"],
                cwd=root,
                env=dict(env, MOCK_FAIL="1"),
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(failed.returncode, 0)
            self.assertTrue(
                any(
                    "FAILED" in p.read_text()
                    for p in (root / "results").glob("*/jobs.tsv")
                )
            )

    def test_pilot_gate_falls_back_and_never_launches_after_all_candidates_fail(self):
        class FakeProcess:
            def __init__(self, target, args):
                self.target, self.args, self.exitcode = target, args, 0

            def start(self):
                self.target(*self.args)

            def join(self, timeout):
                pass

            def is_alive(self):
                return False

        def report_worker(samples, config, directory, report_path):
            micro = config["train"]["microbatch_size"]
            result = {
                "status": "oom" if micro == 8 else "ok",
                "microbatch_size": micro,
                "peak_device_fraction": 0.9 if micro == 4 else 0.6,
                "timings": {
                    kind: {
                        "training_seconds_per_event": 0.01,
                        "validation_seconds_per_event": 0.001,
                    }
                    for kind in ("transformer", "edgeconv")
                },
            }
            report_path.write_text(json.dumps(result))

        def oom_worker(samples, config, directory, report_path):
            report_path.write_text(
                json.dumps(
                    {
                        "status": "oom",
                        "microbatch_size": config["train"]["microbatch_size"],
                    }
                )
            )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = root / "data"
            make_fixture(data)
            (data / split_files(data)["test"][0]).write_text(
                "Test deliberately unreadable"
            )
            for fail in (False, True):
                output = root / ("failure" if fail else "success")
                argv = [
                    "uncapped100.py",
                    "--data-dir",
                    str(data),
                    "--output-root",
                    str(output),
                ]
                with (
                    patch.object(sys, "argv", argv),
                    patch.object(torch.cuda, "is_available", return_value=True),
                    patch.object(
                        uncapped100.multiprocessing,
                        "get_context",
                        return_value=SimpleNamespace(Process=FakeProcess),
                    ),
                    patch.object(
                        uncapped100,
                        "profile_worker",
                        side_effect=oom_worker if fail else report_worker,
                    ),
                    patch.object(uncapped100.os, "execv") as launch,
                    contextlib.redirect_stdout(io.StringIO()),
                ):
                    if fail:
                        with self.assertRaisesRegex(RuntimeError, "Even microbatch 1"):
                            uncapped100.main()
                        launch.assert_not_called()
                    else:
                        uncapped100.main()
                        launch.assert_called_once()
                        self.assertEqual(
                            launch.call_args.args[1][
                                launch.call_args.args[1].index("--epochs") + 1
                            ],
                            "100",
                        )
                summary = json.loads((output / "pilot/summary.json").read_text())
                self.assertFalse(summary["test_records_opened"])
                self.assertEqual(
                    summary["selected_microbatch_size"], None if fail else 2
                )
                self.assertEqual((output / "launch.json").exists(), not fail)
                self.assertEqual((output / "pilot/PASS.json").exists(), not fail)


if __name__ == "__main__":
    unittest.main()

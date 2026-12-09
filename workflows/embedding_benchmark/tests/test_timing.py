"""Timing reports preserve checkpoints and compare the same validation batches."""

import contextlib
import io
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import benchmark
import torch
from compare_timing import benchmark_inference, historical_timings
from data import split_files
from io_utils import sha256
from test_benchmark import make_fixture


class TimingTests(unittest.TestCase):
    def test_history_and_inference_are_separate_and_do_not_read_test(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data, results = root / "data", root / "results"
            make_fixture(data)
            argv = [
                "benchmark.py",
                "run",
                "--mode",
                "full",
                "--epochs",
                "1",
                "--data-dir",
                str(data),
                "--output-root",
                str(results / "fixture.pbs-8"),
                "--device",
                "cpu",
                "--cpu-threads",
                "1",
                "--batch-size",
                "8",
                "--microbatch-size",
                "2",
                "--lc-cap",
                "0",
            ]
            with (
                patch.object(sys, "argv", argv),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                benchmark.main()
            run = next(results.glob("*/full-*"))
            summaries, epochs = historical_timings(results)
            self.assertEqual(len(summaries), 2)
            self.assertEqual(len(epochs), 2)
            for row in summaries:
                self.assertEqual(row["optimizer_updates"], 2)
                self.assertAlmostEqual(
                    row["mean_training_ms_per_update"], row["training_seconds"] * 500
                )
                self.assertEqual(row["effective_batch"], 8)
                self.assertEqual(row["microbatch"], 2)
            fingerprints = {
                kind: sha256(run / kind / "best.pt")
                for kind in ("transformer", "edgeconv")
            }
            (data / split_files(data)["test"][0]).write_text("No timing access to test")
            with contextlib.redirect_stdout(io.StringIO()):
                report, rows = benchmark_inference(
                    run,
                    data,
                    torch.device("cpu"),
                    batch_size=2,
                    n_events=3,
                    repeats=2,
                    warmup=1,
                )
            self.assertEqual(len(rows), 8)
            self.assertEqual(report["kind"], "encoder_forward_only_eval_mode")
            self.assertEqual(report["batch_size"], 2)
            a = [
                (r["repeat"], r["batch_index"], r["events"], r["selected_lcs"])
                for r in rows
                if r["model"] == "transformer"
            ]
            b = [
                (r["repeat"], r["batch_index"], r["events"], r["selected_lcs"])
                for r in rows
                if r["model"] == "edgeconv"
            ]
            self.assertEqual(a, b)
            self.assertTrue(all(r["forward_ms"] > 0 for r in rows))
            for summary in report["summary"]:
                times = [
                    r["forward_ms"] for r in rows if r["model"] == summary["model"]
                ]
                self.assertAlmostEqual(
                    summary["amortized_ms_per_event"], sum(times) / 6
                )
            self.assertEqual(
                fingerprints,
                {kind: sha256(run / kind / "best.pt") for kind in fingerprints},
            )


if __name__ == "__main__":
    unittest.main()

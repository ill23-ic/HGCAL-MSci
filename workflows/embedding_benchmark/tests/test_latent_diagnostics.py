"""Numerical and saved-checkpoint integration checks for new diagnostics."""

import contextlib
import csv
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from latent_diagnostics import (
    analyse_run,
    cluster_geometry,
    fragmentation,
    selected_sample,
)


class GeometryTests(unittest.TestCase):
    def test_weighted_centroid_pair_rms_and_singleton(self):
        x = np.array([[0.0, 0.0], [2.0, 0.0], [10.0, 0.0]])
        clusters, summary = cluster_geometry(
            x, np.array([0, 0, 1]), np.array([1.0, 3.0, 2.0])
        )
        self.assertAlmostEqual(clusters[0]["radius_mean"], 0.75)
        self.assertAlmostEqual(clusters[0]["radius_rms"], np.sqrt(0.75))
        self.assertAlmostEqual(clusters[0]["within_pair_rms"], 2.0)
        self.assertAlmostEqual(clusters[0]["nearest_center"], 8.5)
        self.assertEqual(clusters[1]["radius_mean"], 0.0)
        self.assertAlmostEqual(summary["singleton_fraction"], 0.5)

    def test_periodic_phi_and_undefined_separation(self):
        x = np.array([[1.0, np.pi - 0.01], [1.0, -np.pi + 0.01]])
        clusters, summary = cluster_geometry(
            x, np.array([0, 0]), np.ones(2), space="eta_phi"
        )
        self.assertAlmostEqual(clusters[0]["radius_mean"], 0.01)
        self.assertTrue(np.isnan(summary["mean_nearest_center"]))
        clusters, summary = cluster_geometry(np.zeros((2, 2)), np.arange(2), np.ones(2))
        self.assertEqual(summary["coincident_center_clusters"], 2)
        self.assertTrue(np.isnan(summary["mean_radius_over_nearest"]))

    def test_zero_weight_clusters_and_unknowns(self):
        clusters, summary = cluster_geometry(
            np.array([[1.0], [2.0], [99.0]]), np.array([0, 1, -1]), np.zeros(3)
        )
        self.assertEqual(len(clusters), 2)
        self.assertEqual(summary["invalid_center_clusters"], 2)
        self.assertTrue(np.isnan(summary["mean_radius"]))

    def test_fragmentation_distinguishes_splits_merges_and_loss(self):
        truth = np.array([0, 0, 1, 1])
        split, _ = fragmentation(truth, np.arange(4), np.ones(4))
        self.assertEqual([r["n_reco_significant"] for r in split], [2, 2])
        self.assertEqual([r["effective_fragments"] for r in split], [2.0, 2.0])
        merged, reco = fragmentation(truth, np.zeros(4, int), np.ones(4))
        self.assertEqual([r["n_reco_with_lc"] for r in merged], [1, 1])
        self.assertEqual(reco[0]["n_truth_significant"], 2)
        lost, _ = fragmentation(truth, np.full(4, -1), np.ones(4))
        self.assertEqual(lost[0]["assigned_fraction"], 0.0)
        dust, _ = fragmentation(
            np.zeros(3, int), np.arange(3), np.array([98.0, 1.0, 1.0])
        )
        self.assertEqual(dust[0]["n_reco_with_lc"], 3)
        self.assertEqual(dust[0]["n_reco_significant"], 1)

    def test_full_saved_checkpoint_pipeline_and_split_isolation(self):
        import benchmark
        import torch
        from data import split_files
        from io_utils import sha256
        from test_benchmark import make_fixture

        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            data, results = root / "data", root / "results"
            make_fixture(data)
            args = [
                "benchmark.py",
                "run",
                "--mode",
                "full",
                "--epochs",
                "1",
                "--data-dir",
                str(data),
                "--output-root",
                str(results),
                "--lc-cap",
                "0",
                "--batch-size",
                "2",
                "--device",
                "cpu",
                "--cpu-threads",
                "1",
            ]
            with (
                patch.object(sys, "argv", args),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                benchmark.main()
            run = next(results.glob("full-*"))
            fingerprints = {
                m: sha256(run / m / "best.pt") for m in ("transformer", "edgeconv")
            }
            # Requested validation diagnostics must not open an unusable test file.
            (data / split_files(data)["test"][0]).write_bytes(b"not gzip")
            output = root / "diagnostics"
            with contextlib.redirect_stdout(io.StringIO()):
                result = analyse_run(
                    run, data, output, events=2, device="cpu", repeats=2, warmup=1
                )
            self.assertEqual(result["sample_events"], 2)
            self.assertEqual(result["lc_cap"], 0)
            self.assertTrue((output / "DIAGNOSTICS_PASS.json").is_file())
            self.assertEqual(len(list((output / "embeddings").glob("*.npz"))), 4)
            for model in fingerprints:
                self.assertEqual(sha256(run / model / "best.pt"), fingerprints[model])
            with (output / "event_geometry.csv").open() as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 2 * 2 * 3 * 2)
            npz = next((output / "embeddings").glob("*.npz"))
            with np.load(npz, allow_pickle=False) as cache:
                self.assertEqual(len(cache["truth"]), 14)
                self.assertEqual(cache["raw_embeddings"].shape, (14, 3))
            with self.assertRaises(FileExistsError):
                analyse_run(
                    run, data, output, events=1, device="cpu", repeats=1, warmup=0
                )
            # The manifest record digest detects a selected raw record being altered.
            manifest, _ = selected_sample(run, data, "val", 1, 42)
            path = data / manifest["file_splits"]["val"][0]
            import gzip

            with gzip.open(path, "rt") as stream:
                records = [json.loads(line) for line in stream]
            for record in records:
                record["layer_clusters"]["x"][0] += 1
            with gzip.open(path, "wt") as stream:
                stream.writelines(json.dumps(r) + "\n" for r in records)
            with self.assertRaisesRegex(ValueError, "fingerprint differs"):
                selected_sample(run, data, "val", 1, 42)


if __name__ == "__main__":
    unittest.main()

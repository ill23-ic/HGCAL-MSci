import hashlib
import importlib.util
import json
import unittest
from pathlib import Path

import numpy as np

from hgcal.metrics import (
    METRICS_VERSION,
    caloembed,
    embedding,
    energy,
    evaluate_event,
    matching,
    partition,
    summary,
)

ROOT = Path(__file__).resolve().parents[2]
BENCH = ROOT / "workflows/embedding_benchmark"


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


old = load("frozen_metrics", BENCH / "src/metrics.py")
legacy = load(
    "lab_metrics", ROOT / "archive/grouping_lab/hgcal_eval/hgcal_eval/metrics.py"
)
extras = load(
    "lab_extras", ROOT / "archive/grouping_lab/hgcal_lab/hgcal_lab/eval/extras.py"
)
diag = load("frozen_diagnostics", BENCH / "src/latent_diagnostics.py")


class ParityTests(unittest.TestCase):
    def assert_nested(self, actual, expected):
        if isinstance(expected, np.ndarray):
            self.assertEqual(actual.dtype, expected.dtype)
            self.assertEqual(actual.shape, expected.shape)
            np.testing.assert_array_equal(actual, expected)
        elif isinstance(expected, dict):
            self.assertEqual(set(actual), set(expected))
            for key in expected:
                self.assert_nested(actual[key], expected[key])
        elif isinstance(expected, (list, tuple)):
            self.assertEqual(len(actual), len(expected))
            for a, b in zip(actual, expected):
                self.assert_nested(a, b)
        elif expected is None:
            self.assertIsNone(actual)
        else:
            np.testing.assert_allclose(
                actual, expected, rtol=1e-14, atol=1e-14, equal_nan=True
            )

    def fixtures(self):
        rng = np.random.default_rng(20261202)
        for n in (0, 1, 2, 10, 50):
            for _ in range(12):
                yield (rng.integers(-1, 5, n), rng.integers(-1, 6, n), rng.random(n))
        for truth in (
            np.array([], dtype=int),
            np.array([-1]),
            np.array([0]),
            np.zeros(10, dtype=int),
            np.arange(10),
            np.full(10, -1),
        ):
            for reco in (np.full(len(truth), -1), np.zeros(len(truth), dtype=int)):
                yield truth, reco, np.zeros(len(truth))

    def test_six_pinned_sources_unchanged(self):
        plan = json.loads((BENCH / "configs/transformer_study_plan.json").read_text())

        def find(value):
            if isinstance(value, dict):
                if "core_sha256" in value:
                    return value["core_sha256"]
                for child in value.values():
                    found = find(child)
                    if found:
                        return found

        pins = find(plan)
        self.assertEqual(len(pins), 6)
        for name, digest in pins.items():
            self.assertEqual(
                hashlib.sha256((BENCH / "src" / name).read_bytes()).hexdigest(), digest
            )

    def test_benchmark_event_and_partition(self):
        for truth, reco, weights in self.fixtures():
            with self.subTest(truth=truth, reco=reco):
                self.assert_nested(
                    partition.partition_scores(reco, truth),
                    old.partition_scores(reco, truth),
                )
                self.assert_nested(
                    matching.event_metrics(reco, truth, weights, 0.5, 0.7),
                    old.event_metrics(reco, truth, weights, 0.5, 0.7),
                )

    def test_legacy_ari_and_pair_conventions(self):
        for truth, reco, _ in self.fixtures():
            self.assert_nested(
                partition.adjusted_rand_index(
                    truth, reco, rejected="group", undefined="nan"
                ),
                legacy.adjusted_rand_index(truth, reco),
            )
            self.assert_nested(
                partition.pair_metrics(truth, reco, undefined="nan"),
                legacy.pair_metrics(truth, reco),
            )

    def test_learned_f1_zero_convention(self):
        for truth, reco, _ in self.fixtures():
            known = truth >= 0
            y, p = truth[known], reco[known]
            i, j = np.triu_indices(len(y), 1)
            same_y = y[i] == y[j]
            same_p = (p[i] == p[j]) & (p[i] >= 0) & (p[j] >= 0)
            tp = int((same_y & same_p).sum())
            denom = int(same_y.sum() + same_p.sum())
            self.assertEqual(
                partition.pair_metrics(truth, reco, undefined="zero")["pair_f1"],
                2 * tp / denom if denom else 0.0,
            )

    def test_rejection_difference_is_explicit(self):
        truth = np.array([0, 0, 0, 0, 1, 1, 1, 1, 2, 2])
        reco = np.array([0, 0, -1, -1, 1, 1, -1, -1, 2, 2])
        self.assertNotEqual(
            partition.adjusted_rand_index(truth, reco),
            partition.adjusted_rand_index(truth, reco, rejected="group"),
        )
        self.assertEqual(
            partition.adjusted_rand_index([0, 0], [-1, -2], rejected="group"), 1.0
        )
        self.assertEqual(
            partition.adjusted_rand_index([0, 0], [-1, -2], rejected="singletons"), 0.0
        )
        self.assertEqual(
            partition.pair_metrics([0, 0], [-1, -2], undefined="zero")["pair_recall"],
            0.0,
        )

    def test_energy_and_fragmentation(self):
        for truth, reco, weights in self.fixtures():
            self.assert_nested(
                energy.energy_completeness_contamination(truth, reco, weights),
                legacy.energy_completeness_contamination(truth, reco, weights),
            )
            self.assert_nested(
                energy.fragmentation(truth, reco, weights),
                diag.fragmentation(truth, reco, weights),
            )
        truth, reco, weights = (
            np.array([0, -1]),
            np.array([-1, 0]),
            np.array([2.0, 8.0]),
        )
        self.assertEqual(
            energy.rejected_energy_fraction(truth, reco, weights, denominator="all"),
            0.2,
        )
        self.assertEqual(
            energy.rejected_energy_fraction(
                truth, reco, weights, denominator="labelled"
            ),
            1.0,
        )
        weights = np.array([40000.0, 40000.0], dtype=np.float16)
        self.assertEqual(
            energy.rejected_energy_fraction(
                [0, 1], [0, -1], weights, denominator="all"
            ),
            0.5,
        )

    def test_energy_attribution_ceiling(self):
        for values in (
            np.zeros((0, 3)),
            np.zeros((4, 3)),
            np.array([[1.0, 2.0], [3.0, 0.0], [0.0, 0.0]]),
        ):
            self.assert_nested(
                energy.energy_attribution_ceiling(values),
                extras.energy_attribution_ceiling(values),
            )

    def test_embedding(self):
        rng = np.random.default_rng(7)
        for n in (0, 1, 2, 20):
            truth = rng.integers(-1, 3, n)
            z = rng.normal(size=(n, 4))
            if n:
                z[0] = 0
            self.assert_nested(embedding.normalize(z), old.normalize(z))
            pairs = embedding.sample_pairs(truth, 9, 42)
            self.assert_nested(pairs, old.sample_pairs(truth, 9, 42))
            scores = [embedding.cosine_scores(embedding.normalize(z), p) for p in pairs]
            self.assert_nested(embedding.roc_auc(*scores), old.roc_auc(*scores))
            for metric in ("cosine", "euclidean"):
                self.assert_nested(
                    embedding.knn_purity(z, truth, 3, metric),
                    legacy.knn_purity(z, truth, 3, metric),
                )
            self.assert_nested(
                embedding.recall_at_k(z, truth, 3), extras.recall_at_k(z, truth, 3)
            )
        z = np.array([[1e-14, 0.0], [0.0, 1e-14], [1e-14, 1e-14]])
        y = np.array([0, 1, 0])
        self.assert_nested(embedding.recall_at_k(z, y, 1), extras.recall_at_k(z, y, 1))
        z = np.array([[1.0, 0.0], [1.0, 2e-5], [1.0, 1e-5]], dtype=np.float32)
        y = np.array([0, 0, 1])
        self.assertEqual(embedding.recall_at_k(z, y, 1), extras.recall_at_k(z, y, 1))
        self.assertEqual(embedding.knn_purity(z, y, 1), legacy.knn_purity(z, y, 1))

    def test_matching_cardinality_and_fragment_efficiency(self):
        overlap = np.array([[5.0, 4.0], [4.0, 0.0]])
        self.assertEqual(
            matching.match_showers(
                overlap, np.array([9.0, 4.0]), np.array([9.0, 4.0]), 0.4, 0.4
            )[0],
            2,
        )
        truth, reco, weights = np.zeros(6, dtype=int), np.repeat([0, 1], 3), np.ones(6)
        cp = np.array([6.0, 10.0])
        purity = caloembed.compute_purity(reco, weights, truth, cp)
        efficiency = caloembed.compute_efficiency(reco, weights, truth, cp, purity)
        self.assertEqual(efficiency["efficiency"].tolist(), [1.0, 0.0])
        self.assertEqual(
            matching.event_metrics(reco, truth, weights, 0.7, 0.5)[
                "matching_efficiency"
            ],
            0.0,
        )
        self.assertEqual(caloembed.compute_number_ratio(purity, len(cp))["ratio"], 1.0)

    def test_summary(self):
        rows, scores = [], []
        for truth, reco, weights in self.fixtures():
            rows.append(old.event_metrics(reco, truth, weights, 0.5, 0.5))
            scores.append((np.array([0.5]), np.array([0.1])))
        self.assert_nested(summary.summarize(rows, scores), old.summarize(rows, scores))
        self.assertIsNone(summary.summarize([], [])["mean_event_ari"])

    def test_pairing_requires_exact_identity_and_selection(self):
        a = [
            {
                "event_id": 0,
                "source_sha256": "A",
                "selection_digest": "x",
                "score": 0.2,
            },
            {
                "event_id": ("file", (1, 2, 3)),
                "source_sha256": "B",
                "selection_digest": "y",
                "score": 0.4,
            },
        ]
        b = json.loads(
            json.dumps([{**row, "score": row["score"] + 0.1} for row in reversed(a)])
        )
        result = summary.paired_bootstrap(a, b, "score", draws=200, seed=4)
        self.assertAlmostEqual(result["mean_difference"], 0.1)
        self.assertAlmostEqual(result["low"], 0.1)
        self.assertEqual(
            result["identity_fields"], ["event_id", "source_sha256", "selection_digest"]
        )
        self.assertEqual(
            result,
            summary.paired_bootstrap(a[::-1], b[::-1], "score", draws=200, seed=4),
        )
        for bad in ([{**b[0], "selection_digest": "z"}, b[1]], b[:1], [b[0], b[0]]):
            with self.assertRaises(ValueError):
                summary.paired_bootstrap(a, bad, "score")
        with self.assertRaises(ValueError):
            summary.paired_bootstrap(a, [{**b[0], "score": np.nan}, b[1]], "score")
        with self.assertRaisesRegex(ValueError, "source hashes differ"):
            summary.paired_bootstrap(
                a, [{**b[0], "source_sha256": "changed"}, b[1]], "score"
            )
        with self.assertRaisesRegex(ValueError, "nonempty source_sha256"):
            summary.paired_bootstrap(
                a, [{**b[0], "source_sha256": None}, b[1]], "score"
            )

    def test_bootstrap_unsigned_counts_keep_signed_deltas(self):
        row = {"event_id": 0, "source_sha256": "A", "selection_digest": "x"}
        left = [{**row, "score": np.uint64(2**63 + 2)}]
        right = [{**row, "score": np.uint64(2**63)}]
        result = summary.paired_bootstrap(left, right, "score", draws=10)
        self.assertEqual(
            (result["mean_difference"], result["low"], result["high"]),
            (-2.0, -2.0, -2.0),
        )

    def test_invalid_inputs_and_empty_results(self):
        for truth, reco, weights in (
            ([0], [0, 1], [1.0]),
            ([0], [0], [-1.0]),
            ([0], [0], [np.nan]),
            ([0.5], [0], [1.0]),
        ):
            with self.assertRaises(ValueError):
                matching.event_metrics(reco, truth, weights, 0.5, 0.5)
        for kwargs in ({"rejected": "unknown"}, {"undefined": "unknown"}):
            with self.assertRaises(ValueError):
                partition.adjusted_rand_index([0], [0], **kwargs)
        with self.assertRaises(ValueError):
            caloembed.compute_purity([0], [1.0], [-1], [10.0])
        with self.assertRaises(ValueError):
            caloembed.compute_purity([0], [1.0], [1], [10.0])
        result = evaluate_event([], [], [], truth_cut=0.7, reco_cut=0.5, cp_energies=[])
        self.assertIsNone(result["metrics"]["ari"])
        self.assertEqual(result["metrics"]["caloembed_n_sim"], 0)
        self.assertEqual(result["metrics"]["caloembed_reco_sim_ratio"], 0.0)
        self.assertIsNone(result["metrics"]["caloembed_efficiency"])

    def test_hand_calculated_caloembed_thresholds(self):
        reco = np.array([0, 0, 1, 1, -1])
        truth = np.array([0, 1, 0, 0, 0])
        weights = np.array([2.0, 1.0, 1.0, 1.0, 1.0])
        cp = np.array([10.0, 20.0, 30.0])
        purity = caloembed.compute_purity(reco, weights, truth, cp, min_lc=2)
        self.assertEqual(purity["matched_cp_idx"].tolist(), [0, 0])
        self.assertEqual(purity["score"].tolist(), [1 - 4 / 5, 0.0])
        boundary = caloembed.compute_purity(
            reco, weights, truth, cp, 2, purity["score"][0]
        )
        self.assertEqual(boundary["is_pure"].tolist(), [False, True])
        efficiency = caloembed.compute_efficiency(reco, weights, truth, cp, purity, 0.8)
        self.assertEqual(efficiency["efficiency"].tolist(), [0.8, 0.0, 0.0])
        self.assertEqual(efficiency["is_efficient"].tolist(), [True, False, False])
        self.assertEqual(caloembed.compute_number_ratio(purity, 3)["ratio"], 2 / 3)

    def test_public_interface_records_protocol(self):
        result = evaluate_event(
            [0, 0], [0, -1], [1.0, 1.0], truth_cut=0.7, reco_cut=0.5
        )
        self.assertEqual(result["metrics_version"], METRICS_VERSION)
        self.assertEqual(result["protocol"]["ari_rejected"], "singletons")
        self.assertEqual(result["protocol"]["truth_cut"], 0.7)
        self.assertIn("benchmark_matching_efficiency", result["metrics"])
        self.assertNotIn("matching_efficiency", result["metrics"])
        with self.assertRaises(ValueError):
            evaluate_event([0], [0, 0], [1.0], truth_cut=0.7, reco_cut=0.5)


class UpstreamParityTests(unittest.TestCase):
    assert_nested = ParityTests.assert_nested

    @classmethod
    def setUpClass(cls):
        import os

        path = Path(
            os.environ.get("CALOEMBED_PATH", ROOT.parent / "external/CaloEmbed")
        )
        if not (path / "caloembed/metrics/physics.py").exists():
            if "CALOEMBED_PATH" in os.environ:
                raise AssertionError(
                    "Explicit CALOEMBED_PATH has no metrics/physics.py"
                )
            raise unittest.SkipTest(
                "Pinned external CaloEmbed unavailable; set CALOEMBED_PATH"
            )
        import subprocess

        pin = subprocess.check_output(
            ["git", "-C", str(path), "rev-parse", "HEAD"], text=True
        ).strip()
        if pin != "e4eeb293a71e35a403884183c32b0d2e194581d4":
            raise AssertionError("CaloEmbed reference is not at the pinned commit")
        dirty = subprocess.check_output(
            ["git", "-C", str(path), "status", "--porcelain", "--untracked-files=no"],
            text=True,
        )
        if dirty.strip():
            raise AssertionError("CaloEmbed reference has tracked changes")
        cls.upstream = load("upstream_physics", path / "caloembed/metrics/physics.py")

    def test_caloembed(self):
        rng = np.random.default_rng(82)
        for n in (0, 1, 3, 20, 100):
            for dtype in (np.float32, np.float64):
                for _ in range(5):
                    y = rng.integers(0, 4, n)
                    p = rng.integers(-1, 5, n)
                    w = rng.random(n).astype(dtype)
                    cp = np.array([10.0, 20.0, 30.0, 40.0, 50.0])
                    for min_lc in (1, 3):
                        for threshold in (0.2, 0.5):
                            a = caloembed.compute_purity(p, w, y, cp, min_lc, threshold)
                            b = self.upstream.compute_purity(
                                p, w, y, cp, min_lc, threshold
                            )
                            self.assert_nested(a, b)
                            self.assert_nested(
                                caloembed.compute_efficiency(p, w, y, cp, a, threshold),
                                self.upstream.compute_efficiency(
                                    p, w, y, cp, b, threshold
                                ),
                            )
                            self.assert_nested(
                                caloembed.compute_number_ratio(a, len(cp)),
                                self.upstream.compute_number_ratio(b, len(cp)),
                            )


if __name__ == "__main__":
    unittest.main()

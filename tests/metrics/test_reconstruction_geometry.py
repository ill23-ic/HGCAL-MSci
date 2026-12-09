import json
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

from hgcal.metrics.geometry import cluster_centroids, event_geometry, geometry_metrics
from hgcal.metrics.multiplicity import (
    COSINE_RATIO_NAME,
    INPUT_PREFIX,
    SPREAD_RATIO_NAME,
    MultiplicityStratifiedReco,
    event_multiplicity,
    load_metrics,
    save_metrics,
    spread_ratio,
)
from hgcal.metrics.reco_counts import (
    RECO_EFFICIENCY,
    RECO_MULTIPLICITY_RATIO,
    RECO_PURITY,
)
from hgcal.metrics.reconstruction import (
    NOISE_LABEL,
    ReconstructionCounts,
    drop_small_clusters,
    event_counts,
    reconstruction_report,
)

EMBEDDINGS = np.array(
    [[0.0, 0.0, 1.0], [2.0, 0.0, 1.0], [0.0, 4.0, 1.0], [0.0, 6.0, 1.0]],
    dtype=np.float32,
)
LABELS = np.array([7, 7, 3, 3])


class ReconstructionTests(unittest.TestCase):
    def test_perfect_reconstruction_counts(self) -> None:
        counts = event_counts(np.array([0, 0, 1, 1]), LABELS, np.ones(4))

        self.assertEqual(
            (counts.n_sim, counts.n_matched, counts.n_reco, counts.n_pure),
            (2, 2, 2, 2),
        )
        self.assertEqual(counts.efficiency, 1.0)
        self.assertEqual(counts.purity, 1.0)
        self.assertEqual(counts.multiplicity_ratio, 1.0)

    def test_split_shower_below_match_fraction_is_unmatched(self) -> None:
        reco = np.array([0, 1, 2, 2])
        energy = np.array([6.0, 4.0, 1.0, 1.0])
        counts = event_counts(reco, LABELS, energy)

        self.assertEqual(
            (counts.n_sim, counts.n_matched, counts.n_reco, counts.n_pure),
            (2, 1, 3, 3),
        )
        self.assertEqual(counts.multiplicity_ratio, 1.5)

    def test_merged_cluster_is_pure_only_below_impurity_threshold(self) -> None:
        merged = np.zeros(4, dtype=np.int64)
        balanced = event_counts(merged, LABELS, np.ones(4))
        dominated = event_counts(merged, LABELS, np.array([45.0, 45.0, 5.0, 5.0]))

        self.assertEqual((balanced.n_reco, balanced.n_pure), (1, 1))
        self.assertEqual((balanced.n_matched, dominated.n_matched), (2, 2))
        self.assertEqual(dominated.n_pure, 1)

    def test_noise_is_excluded_from_reco_but_not_from_sim_energy(self) -> None:
        reco = np.array([0, NOISE_LABEL, NOISE_LABEL, NOISE_LABEL])
        counts = event_counts(reco, LABELS, np.ones(4))
        all_noise = event_counts(np.full(4, NOISE_LABEL), LABELS, np.ones(4))

        self.assertEqual(
            (counts.n_sim, counts.n_matched, counts.n_reco, counts.n_pure),
            (2, 0, 1, 1),
        )
        self.assertEqual((all_noise.n_sim, all_noise.n_reco), (2, 0))

    def test_drop_small_clusters_and_accumulation(self) -> None:
        labels = np.array([5, 5, 5, 9, 2, 2])

        np.testing.assert_array_equal(drop_small_clusters(labels, 1), labels)
        np.testing.assert_array_equal(
            drop_small_clusters(labels, 2), [5, 5, 5, NOISE_LABEL, 2, 2]
        )
        np.testing.assert_array_equal(
            drop_small_clusters(labels, 3),
            [5, 5, 5, NOISE_LABEL, NOISE_LABEL, NOISE_LABEL],
        )

        total = ReconstructionCounts()
        total.add(ReconstructionCounts(n_sim=2, n_matched=1, n_reco=4, n_pure=3))
        total.add(ReconstructionCounts(n_sim=2, n_matched=2, n_reco=2, n_pure=1))

        self.assertEqual(total.efficiency, 0.75)
        self.assertEqual(total.purity, 4 / 6)
        self.assertIn(
            "reco efficiency:           0.7500", reconstruction_report("val", total)
        )
        self.assertEqual(ReconstructionCounts().efficiency, 0.0)


class GeometryTests(unittest.TestCase):
    def test_centroids_follow_sorted_label_order(self) -> None:
        centroids, inverse = cluster_centroids(EMBEDDINGS, LABELS)

        np.testing.assert_allclose(centroids, [[0.0, 5.0, 1.0], [1.0, 0.0, 1.0]])
        np.testing.assert_array_equal(inverse, [1, 1, 0, 0])

    def test_spread_separation_and_cosines(self) -> None:
        geometry = event_geometry(EMBEDDINGS, LABELS)
        intra_distances, separation = geometry_metrics(EMBEDDINGS, LABELS)

        np.testing.assert_allclose(
            geometry.intra_distances,
            [[-1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 1.0, 0.0]],
        )
        np.testing.assert_array_equal(intra_distances, geometry.intra_distances)
        assert geometry.separation is not None
        assert geometry.axis_separation is not None
        assert geometry.centroid_cosine is not None
        self.assertAlmostEqual(geometry.separation, math.sqrt(26.0), places=6)
        self.assertEqual(separation, geometry.separation)
        np.testing.assert_allclose(geometry.axis_separation, [1.0, 5.0, 0.0])
        self.assertAlmostEqual(
            geometry.centroid_cosine, 1.0 / math.sqrt(26.0 * 2.0), places=6
        )
        np.testing.assert_allclose(
            geometry.axis_intra_cosine.sum(axis=1), geometry.intra_cosine
        )
        ratio = spread_ratio(geometry)
        assert ratio is not None
        self.assertAlmostEqual(ratio, 1.0 / math.sqrt(26.0), places=6)

    def test_single_cluster_has_no_separation(self) -> None:
        geometry = event_geometry(EMBEDDINGS, np.zeros(4, dtype=np.int64))

        self.assertIsNone(geometry.separation)
        self.assertIsNone(geometry.axis_centroid_cosine)
        self.assertIsNone(spread_ratio(geometry))


class MultiplicityTests(unittest.TestCase):
    def test_stratified_metrics_round_trip(self) -> None:
        stratified = MultiplicityStratifiedReco()
        multiplicity = event_multiplicity(LABELS)
        geometry = event_geometry(EMBEDDINGS, LABELS)

        for reco in (np.array([0, 0, 1, 1]), np.array([0, 1, 2, 2])):
            stratified.add(
                multiplicity, event_counts(reco, LABELS, np.ones(4)), geometry
            )
            stratified.add_input_geometry(multiplicity, geometry)

        single = np.zeros(4, dtype=np.int64)
        stratified.add(
            1,
            event_counts(single, single, np.ones(4)),
            event_geometry(EMBEDDINGS, single),
        )
        metrics = stratified.metrics()

        self.assertEqual(stratified.n_events, {1: 1, 2: 2})
        self.assertEqual(metrics[RECO_EFFICIENCY], {1: 1.0, 2: 0.75})
        self.assertEqual(metrics[RECO_MULTIPLICITY_RATIO][2], 1.25)
        self.assertAlmostEqual(
            metrics[SPREAD_RATIO_NAME][2], 1.0 / math.sqrt(26.0), places=6
        )
        self.assertTrue(math.isnan(metrics[SPREAD_RATIO_NAME][1]))
        self.assertAlmostEqual(metrics[f"{SPREAD_RATIO_NAME} dim 0"][2], 0.5, places=6)
        self.assertTrue(math.isnan(metrics[f"{SPREAD_RATIO_NAME} dim 2"][2]))
        self.assertEqual(
            metrics[INPUT_PREFIX + COSINE_RATIO_NAME][2], metrics[COSINE_RATIO_NAME][2]
        )

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "nested" / "metrics.json"
            save_metrics(metrics, stratified.n_events, path)
            loaded, n_events = load_metrics(path)

        self.assertEqual(n_events, stratified.n_events)
        self.assertEqual(loaded[RECO_EFFICIENCY], metrics[RECO_EFFICIENCY])
        self.assertEqual(loaded.keys(), metrics.keys())

    def test_load_metrics_renames_pre_1_1_keys(self) -> None:
        legacy = {"efficiency": {"2": 0.5}, "purity": {"2": 1.0}}

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "metrics.json"
            path.write_text(json.dumps({"metrics": legacy, "n_events": {"2": 1}}))
            loaded, _ = load_metrics(path)

        self.assertEqual(loaded, {RECO_EFFICIENCY: {2: 0.5}, RECO_PURITY: {2: 1.0}})


if __name__ == "__main__":
    unittest.main()

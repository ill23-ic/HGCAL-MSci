import math
import unittest

import numpy as np

from hgcal.metrics.geometry import event_geometry
from hgcal.metrics.multiplicity import MultiplicityStratifiedReco
from hgcal.metrics.reco_counts import event_counts
from hgcal.metrics.shower_distances import (
    INTER_MEDIAN_NAME,
    INTRA_Q99_NAME,
    MARGIN_NAME,
    MARGIN_RATIO_NAME,
    ShowerDistances,
    core_mask,
    pair_distances,
    shower_distances,
)

LINE = np.array([[0.0], [1.0], [10.0], [12.0]])
LABELS = np.array([0, 0, 1, 1])


class CoreTests(unittest.TestCase):
    def test_core_keeps_lcs_until_95_percent_of_shower_energy(self) -> None:
        labels = np.array([0, 0, 0, 1, 1, 1, 1])
        energy = np.array([0.1, 10.0, 0.4, 5.0, 3.0, 1.0, 1.0])

        np.testing.assert_array_equal(
            core_mask(labels, energy), [False, True, False, True, True, True, True]
        )

    def test_zero_energy_shower_and_unlabelled_lcs(self) -> None:
        np.testing.assert_array_equal(
            core_mask(np.array([0, 0, -1]), np.array([0.0, 0.0, 5.0])),
            [True, True, False],
        )


class DistanceTests(unittest.TestCase):
    def test_euclidean_hand_case(self) -> None:
        intra, inter = pair_distances(LINE, LABELS, "euclidean")
        np.testing.assert_allclose(sorted(intra), [1.0, 2.0])
        np.testing.assert_allclose(sorted(inter), [9.0, 10.0, 11.0, 12.0])

        result = shower_distances(LINE, LABELS, np.ones(4), metric="euclidean")
        assert result.q99_intra is not None and result.margin is not None
        self.assertAlmostEqual(result.q99_intra, 1.99)
        self.assertEqual(result.median_inter, 10.5)
        self.assertAlmostEqual(result.margin, 10.5 - 1.99)
        self.assertAlmostEqual(result.values()[MARGIN_RATIO_NAME] or 0.0, 10.5 / 1.99)

    def test_cosine_distance_is_scale_invariant(self) -> None:
        points = np.array([[1.0, 0.0], [2.0, 0.0], [0.0, 3.0], [0.0, 0.5]])
        result = shower_distances(points, LABELS, np.ones(4))

        self.assertAlmostEqual(result.q99_intra or 0.0, 0.0)
        self.assertAlmostEqual(result.median_inter or 0.0, 1.0)
        self.assertIsNone(result.ratio)
        self.assertAlmostEqual(result.margin or 0.0, 1.0)

    def test_undefined_cases(self) -> None:
        single = shower_distances(LINE, np.zeros(4, dtype=int), np.ones(4))
        self.assertIsNone(single.median_inter)
        self.assertIsNone(single.margin)
        singletons = shower_distances(LINE[:2], np.array([0, 1]), np.ones(2))
        self.assertIsNone(singletons.q99_intra)
        self.assertEqual(ShowerDistances(None, None).values()[MARGIN_NAME], None)

    def test_stratified_means_and_event_values(self) -> None:
        stratified = MultiplicityStratifiedReco()
        geometry = event_geometry(LINE, LABELS)
        latent = ShowerDistances(median_inter=0.8, q99_intra=0.2)
        stratified.add(2, event_counts(LABELS, LABELS, np.ones(4)), geometry, latent)
        stratified.add(
            2,
            event_counts(LABELS, LABELS, np.ones(4)),
            geometry,
            ShowerDistances(median_inter=0.4, q99_intra=None),
        )
        stratified.add_input_geometry(
            2, geometry, shower_distances(LINE, LABELS, np.ones(4), metric="euclidean")
        )
        metrics = stratified.metrics()
        values = stratified.distance_values()

        self.assertAlmostEqual(metrics[INTER_MEDIAN_NAME][2], 0.6)
        self.assertAlmostEqual(metrics[INTRA_Q99_NAME][2], 0.2)
        self.assertAlmostEqual(metrics[MARGIN_NAME][2], 0.6)
        self.assertEqual(values[INTER_MEDIAN_NAME][2], [0.8, 0.4])
        self.assertEqual(metrics["input " + INTER_MEDIAN_NAME][2], 10.5)
        self.assertTrue(math.isfinite(metrics[MARGIN_RATIO_NAME][2]))


if __name__ == "__main__":
    unittest.main()

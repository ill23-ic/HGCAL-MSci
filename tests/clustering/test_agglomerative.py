import unittest

import numpy as np

from hgcal.clustering.agglomerative import build_linkage, cluster_at, run_agglomerative

POINTS = np.array(
    [[1.0, 0.0], [0.99, 0.05], [0.0, 1.0], [0.05, 0.99], [-1.0, 0.0]],
    dtype=np.float32,
)


class AgglomerativeTests(unittest.TestCase):
    def test_cosine_threshold_separates_directions(self) -> None:
        labels = run_agglomerative(POINTS, 0.05)

        self.assertEqual(labels.dtype, np.int32)
        self.assertEqual(labels[0], labels[1])
        self.assertEqual(labels[2], labels[3])
        self.assertEqual(len(set(labels.tolist())), 3)

    def test_one_linkage_serves_every_threshold(self) -> None:
        link = build_linkage(POINTS)

        self.assertEqual(len(set(cluster_at(link, len(POINTS), 1e-6).tolist())), 5)
        self.assertEqual(len(set(cluster_at(link, len(POINTS), 10.0).tolist())), 1)
        np.testing.assert_array_equal(
            cluster_at(link, len(POINTS), 0.05), run_agglomerative(POINTS, 0.05)
        )

    def test_fewer_than_two_points_form_one_cluster(self) -> None:
        self.assertIsNone(build_linkage(POINTS[:1]))
        np.testing.assert_array_equal(run_agglomerative(POINTS[:1], 0.05), [0])
        self.assertEqual(len(run_agglomerative(POINTS[:0], 0.05)), 0)

    def test_euclidean_metric(self) -> None:
        labels = run_agglomerative(POINTS, 0.5, method="average", metric="euclidean")

        self.assertEqual(len(set(labels.tolist())), 3)


if __name__ == "__main__":
    unittest.main()

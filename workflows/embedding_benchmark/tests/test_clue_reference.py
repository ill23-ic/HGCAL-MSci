"""Exact-semantics checks of the float32 CLUE reference vs hand-derived cases.

Each case asserts reference fields against manual expectations, and — when a
native CLUEstering 2.14.0 binding is importable — partition equality with the
serial backend. The binding path used is printed once per run.
"""

import unittest

import numpy as np
from clue_reference import (
    labels_from_forest,
    native_labels,
    partitions_equal,
    reference_clue,
)


def check(
    points,
    weights,
    params,
    *,
    rho=None,
    parent=None,
    is_seed=None,
    labels=None,
    root=None,
    delta=None,
):
    res = reference_clue(points, weights, *params)
    if rho is not None:
        np.testing.assert_allclose(res["rho"], rho, rtol=0, atol=1e-9)
    if parent is not None:
        np.testing.assert_array_equal(res["parent"], parent)
    if is_seed is not None:
        np.testing.assert_array_equal(res["is_seed"], is_seed)
    if labels is not None:
        np.testing.assert_array_equal(res["labels"], labels)
    if root is not None:
        np.testing.assert_array_equal(res["root"], root)
    if delta is not None:
        np.testing.assert_allclose(res["delta"], delta, atol=1e-7)
    return res


class ReferenceCases(unittest.TestCase):
    NATIVE_METHOD = None

    @classmethod
    def setUpClass(cls):
        try:
            _, cls.NATIVE_METHOD = native_labels(
                np.zeros((1, 3), dtype=np.float32), np.ones(1), 0.1, 0.5, 0.2, 0.08
            )
        except ImportError as exc:
            cls.NATIVE_METHOD = None
            cls.NATIVE_ERROR = str(exc)
        else:
            print(f"\n[native binding path: {cls.NATIVE_METHOD}]", flush=True)

    def native(self, points, weights, *params):
        if self.NATIVE_METHOD is None:
            self.skipTest(
                f"native binding unavailable: {getattr(self, 'NATIVE_ERROR', '?')}"
            )
        labels, _ = native_labels(points, weights, *params)
        return labels

    def assert_native_parity(self, res, points, weights, *params):
        labels = self.native(points, weights, *params)
        self.assertTrue(partitions_equal(res, labels)["equal"])

    def test_empty_and_single(self):
        res = reference_clue(
            np.zeros((0, 3), np.float32), np.zeros(0), 0.1, 0.5, 0.2, 0.08
        )
        self.assertEqual(res["labels"].shape, (0,))
        self.assertEqual(res["near_tie"]["rhoc"], 0)
        # Single point: weight above rhoc -> seed/cluster 0; below -> rejected.
        res = check(
            [[0.0, 0.0, 0.0]],
            [2.0],
            (0.1, 1.0, 0.2, 0.08),
            rho=[2.0],
            parent=[-1],
            is_seed=[True],
            labels=[0],
            root=[0],
        )
        self.assert_native_parity(res, [[0.0, 0.0, 0.0]], [2.0], 0.1, 1.0, 0.2, 0.08)
        res = check(
            [[0.0, 0.0, 0.0]],
            [0.5],
            (0.1, 1.0, 0.2, 0.08),
            rho=[0.5],
            parent=[-1],
            is_seed=[False],
            labels=[-1],
        )
        self.assertTrue(res["is_rejected_root"][0])
        self.assert_native_parity(res, [[0.0, 0.0, 0.0]], [0.5], 0.1, 1.0, 0.2, 0.08)

    def test_equal_density_tie_higher_index_wins(self):
        # Both points have rho 1.5 (1 + 0.5*1) >= rhoc; point 0 ties -> point 1.
        points = [[0.0, 0.0, 0.0], [0.04, 0.0, 0.0]]
        res = check(
            points,
            [1.0, 1.0],
            (0.1, 0.5, 0.2, 0.08),
            rho=[1.5, 1.5],
            parent=[1, -1],
            is_seed=[False, True],
            labels=[0, 0],
            root=[1, 1],
        )
        self.assert_native_parity(res, points, [1.0, 1.0], 0.1, 0.5, 0.2, 0.08)

    def test_duplicate_points(self):
        # Coincident but distinct points still get the flat 0.5 kernel weight.
        points = [[0.25, 0.0, 0.0], [0.25, 0.0, 0.0], [5.0, 0.0, 0.0]]
        res = check(
            points,
            [1.0, 1.0, 1.0],
            (0.1, 0.5, 0.2, 0.08),
            rho=[1.5, 1.5, 1.0],
            parent=[1, -1, -1],
            is_seed=[False, True, True],
            labels=[0, 0, 1],
            root=[1, 1, 2],
        )
        self.assert_native_parity(res, points, [1.0, 1.0, 1.0], 0.1, 0.5, 0.2, 0.08)

    def test_boundary_dc_inclusive(self):
        # d == dc exactly: inside the density ball. rho 1.5 >= rhoc uses dm so
        # the same-distance neighbour is out of nh range: two seeds.
        points = [[0.0, 0.0, 0.0], [0.125, 0.0, 0.0]]
        res = check(
            points,
            [1.0, 1.0],
            (0.125, 1.2, 0.2, 0.06),
            rho=[1.5, 1.5],
            parent=[-1, -1],
            is_seed=[True, True],
            labels=[0, 1],
            root=[0, 1],
        )
        self.assert_native_parity(res, points, [1.0, 1.0], 0.125, 1.2, 0.2, 0.06)

    def test_boundary_dc_excluded_rejected_root_chain(self):
        # d just beyond dc: rho stays 1 < rhoc. Equal-rho tie lets index 1
        # parent index 0 within do, but index 1 has no higher-rho candidate and
        # is below rhoc -> rejected root; its follower is rejected too.
        points = [[0.0, 0.0, 0.0], [0.126, 0.0, 0.0]]
        res = check(
            points,
            [1.0, 1.0],
            (0.125, 1.2, 0.2, 0.06),
            rho=[1.0, 1.0],
            parent=[1, -1],
            is_seed=[False, False],
            labels=[-1, -1],
            root=[1, 1],
        )
        self.assertTrue(res["is_rejected_root"][1])
        self.assert_native_parity(res, points, [1.0, 1.0], 0.125, 1.2, 0.2, 0.06)

    def test_rhoc_boundary_uses_dm_vs_do(self):
        # rho_i == rhoc exactly -> dm; below -> do. The candidate sits in
        # (dm, do], so it is reached only when rho_i < rhoc.
        points = [[0.0, 0.0, 0.0], [0.15, 0.0, 0.0]]
        # i weight 2 -> rho 2 == rhoc -> eff dm=0.05; j (rho 3) out of reach.
        res = check(
            points,
            [2.0, 3.0],
            (0.1, 2.0, 0.2, 0.05),
            rho=[2.0, 3.0],
            parent=[-1, -1],
            is_seed=[True, True],
            labels=[0, 1],
            root=[0, 1],
        )
        self.assert_native_parity(res, points, [2.0, 3.0], 0.1, 2.0, 0.2, 0.05)
        # i weight 1 -> rho 1 < rhoc -> eff do=0.2; j inside -> i follows j.
        res = check(
            points,
            [1.0, 3.0],
            (0.1, 2.0, 0.2, 0.05),
            rho=[1.0, 3.0],
            parent=[1, -1],
            is_seed=[False, True],
            labels=[0, 0],
            root=[1, 1],
        )
        self.assert_native_parity(res, points, [1.0, 3.0], 0.1, 2.0, 0.2, 0.05)

    def test_equal_distance_tie_rho_then_index(self):
        # i at origin; j1,j2 equidistant. Equal rho -> higher index j2 wins.
        points = [
            [0.0, 0.0, 0.0],
            [0.05, 0.0, 0.0],
            [-0.05, 0.0, 0.0],
            [0.05, 0.015, 0.0],
            [-0.06, 0.0, 0.0],
        ]
        weights = [1.0, 1.0, 1.0, 1.0, 1.0]
        params = (0.02, 1.2, 0.051, 0.06)
        res = check(
            points,
            weights,
            params,
            rho=[1.0, 1.5, 1.5, 1.5, 1.5],
            parent=[2, 3, 4, -1, -1],
            is_seed=[False, False, False, True, True],
            labels=[1, 0, 1, 0, 1],
            root=[4, 3, 4, 3, 4],
        )
        self.assert_native_parity(res, points, weights, *params)

    def test_equal_distance_higher_rho_wins(self):
        # Same geometry; j1's neighbour k1 is heavier so rho_j1 > rho_j2 ->
        # j1 wins the equal-distance tie despite its lower index.
        points = [
            [0.0, 0.0, 0.0],
            [0.05, 0.0, 0.0],
            [-0.05, 0.0, 0.0],
            [0.05, 0.015, 0.0],
            [-0.06, 0.0, 0.0],
        ]
        weights = [1.0, 1.0, 1.0, 4.0, 1.0]
        params = (0.02, 1.2, 0.051, 0.06)
        res = check(
            points,
            weights,
            params,
            rho=[1.0, 3.0, 1.5, 4.5, 1.5],
            parent=[1, 3, 4, -1, -1],
            is_seed=[False, False, False, True, True],
            labels=[0, 0, 1, 0, 1],
            root=[3, 3, 4, 3, 4],
        )
        self.assert_native_parity(res, points, weights, *params)

    def test_rejected_root_with_followers(self):
        # i -> mid -> root, root below rhoc: the whole chain is rejected.
        points = [[0.0, 0.0, 0.0], [0.08, 0.0, 0.0], [0.16, 0.0, 0.0]]
        weights = [1.0, 4.0, 9.0]
        params = (0.05, 10.0, 0.2, 0.1)
        res = check(
            points,
            weights,
            params,
            rho=[1.0, 4.0, 9.0],
            parent=[1, 2, -1],
            labels=[-1, -1, -1],
            root=[2, 2, 2],
        )
        self.assertTrue(res["is_rejected_root"][2])
        self.assert_native_parity(res, points, weights, *params)

    def test_zero_weights_no_tie_parent(self):
        # Zero-weight points in a heavy ball: rho 2.5 each via flat kernel;
        # equal positive rho can still tie-parent.
        points = [[0.0, 0.0, 0.0], [0.05, 0.0, 0.0], [0.05, 0.02, 0.0]]
        res = check(
            points,
            [0.0, 0.0, 5.0],
            (0.1, 0.5, 0.2, 0.08),
            rho=[2.5, 2.5, 5.0],
            parent=[1, 2, -1],
            labels=[0, 0, 0],
            root=[2, 2, 2],
        )
        self.assert_native_parity(res, points, [0.0, 0.0, 5.0], 0.1, 0.5, 0.2, 0.08)
        # rho 0 == rho 0 cannot tie-parent (rho_j > 0 required); both rejected.
        res = check(
            [[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]],
            [0.0, 0.0],
            (0.1, 0.5, 0.2, 0.08),
            rho=[0.0, 0.0],
            parent=[-1, -1],
            labels=[-1, -1],
        )
        self.assert_native_parity(
            res, [[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]], [0.0, 0.0], 0.1, 0.5, 0.2, 0.08
        )

    def test_fuzz_parity_and_invariants(self):
        rng = np.random.default_rng(20261201)
        for trial in range(8):
            n = int(rng.integers(50, 200))
            points = rng.uniform(0, 2, size=(n, 3)).astype(np.float32)
            weights = rng.integers(1, 6, size=n).astype(np.float64)
            params = (0.08, 0.5, 0.56, 0.24)
            res = reference_clue(points, weights, *params)
            labels = res["labels"]
            # Invariants independent of native availability.
            for c in np.unique(labels[labels >= 0]):
                self.assertEqual(int(res["is_seed"][labels == c].sum()), 1)
            self.assertTrue(res["is_seed"][res["root"][labels >= 0]].all())
            self.assertTrue((res["rho"][res["is_seed"]] >= 0.5).all())
            self.assertTrue((res["parent"][res["is_seed"]] == -1).all())
            self.assertTrue(
                (
                    res["is_rejected_root"] == ((res["parent"] == -1) & ~res["is_seed"])
                ).all()
            )
            try:
                native = self.native(points, weights, *params)
            except unittest.SkipTest:
                raise
            same = partitions_equal(res, native)
            self.assertTrue(
                same["equal"], f"trial {trial}: {same}, near_tie={res['near_tie']}"
            )

    def test_terminals_cycle_detection(self):
        with self.assertRaises(AssertionError):
            labels_from_forest(np.array([1, 0]), np.array([True, True]))


if __name__ == "__main__":
    unittest.main()

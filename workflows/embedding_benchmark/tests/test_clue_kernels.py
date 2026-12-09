"""Kernel extension checks: hand-derived gaus/exp rho, flat regression, native parity."""

import unittest

import numpy as np
from clue_reference import (
    FLAT,
    FLAT_KERNEL,
    kernel_weights,
    native_labels,
    partitions_equal,
    reference_clue,
    validate_kernel,
)


def dist32(a, b):
    """Native float32 euclidean distance: sequential per-dim accumulation, sqrt."""
    diff = np.float32(a) - np.float32(b)
    d2 = np.float32(0.0)
    for k in range(np.asarray(diff).shape[-1]):
        d2 = np.float32(d2 + np.float32(diff[..., k] * diff[..., k]))
    return np.sqrt(d2)


def kernel_rho(points, weights, dc, kernel):
    """Hand rho: w_i + sum_{j != i, d_ij <= dc} k(d_ij) * w_j."""
    name, params = kernel
    pts = np.asarray(points, dtype=np.float32)
    rho = np.zeros(len(pts))
    for i in range(len(pts)):
        total = weights[i]
        for j in range(len(pts)):
            if i == j:
                continue
            d = dist32(pts[i], pts[j])
            if d <= np.float32(dc):
                total += (
                    float(
                        kernel_weights(np.array([[d]], np.float32), name, params)[0, 0]
                    )
                    * weights[j]
                )
        rho[i] = total
    return rho


class KernelSpecs(unittest.TestCase):
    def test_validate_kernel(self):
        self.assertEqual(validate_kernel(FLAT), ("flat", (0.5,)))
        self.assertEqual(validate_kernel(("gaus", [0.1, 0.5])), ("gaus", (0.1, 0.5)))
        self.assertEqual(validate_kernel(["exp", (2, 0.5)]), ("exp", (2.0, 0.5)))
        for bad in (
            ("gaussian", (0.1, 0.5)),
            ("flat", (0.5, 1.0)),
            ("gaus", (0.1,)),
            ("exp", (0.0, 0.5)),
            ("exp", (1.0, -1.0)),
            ("flat", (float("nan"),)),
            ("flat", (float("inf"),)),
            "flat",
            0.5,
            None,
            ("flat", "x"),
        ):
            with self.assertRaises(ValueError, msg=str(bad)):
                validate_kernel(bad)
            with self.assertRaises(ValueError, msg=str(bad)):
                reference_clue(
                    np.zeros((2, 3), np.float32),
                    np.ones(2),
                    0.1,
                    0.5,
                    0.2,
                    0.08,
                    kernel=bad,
                )

    def test_kernel_weights_float32(self):
        d = np.array([[0.0, 0.1, 0.3]], dtype=np.float32)
        gaus = kernel_weights(d, "gaus", (0.1, 0.5))
        self.assertEqual(gaus.dtype, np.float32)
        np.testing.assert_array_equal(
            gaus,
            np.float32(0.5) * np.exp(-d * d / (np.float32(2) * np.float32(0.1) ** 2)),
        )
        exp = kernel_weights(d, "exp", (20.0, 0.5))
        np.testing.assert_array_equal(
            exp, np.float32(0.5) * np.exp(-np.float32(20.0) * d)
        )
        flat = kernel_weights(d, "flat", (0.5,))
        self.assertTrue((flat == np.float32(0.5)).all())


class KernelHandCases(unittest.TestCase):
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

    def native(self, points, weights, *params, kernel=FLAT):
        if self.NATIVE_METHOD is None:
            self.skipTest(
                f"native binding unavailable: {getattr(self, 'NATIVE_ERROR', '?')}"
            )
        labels, _ = native_labels(points, weights, *params, kernel=kernel)
        return labels

    def check(self, points, weights, params, kernel, rho, parent, labels, root):
        res = reference_clue(points, weights, *params, kernel=kernel)
        np.testing.assert_allclose(res["rho"], rho, rtol=0, atol=1e-9)
        np.testing.assert_array_equal(res["parent"], parent)
        np.testing.assert_array_equal(res["labels"], labels)
        np.testing.assert_array_equal(res["root"], root)
        np.testing.assert_allclose(
            res["rho"],
            kernel_rho(points, weights, params[0], kernel),
            rtol=0,
            atol=1e-9,
        )
        native = self.native(points, weights, *params, kernel=kernel)
        same = partitions_equal(res, native)
        self.assertTrue(same["equal"], f"{same}, near_tie={res['near_tie']}")
        return res

    def test_gaus_chain(self):
        points = [[0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [0.3, 0.0, 0.0]]
        kernel = ("gaus", (0.1, 0.5))
        rho = kernel_rho(points, [1.0, 2.0, 3.0], 0.15, kernel)
        self.check(
            points,
            [1.0, 2.0, 3.0],
            (0.15, 1.5, 0.25, 0.12),
            kernel,
            rho,
            [1, -1, -1],
            [0, 0, 1],
            [1, 1, 2],
        )

    def test_exp_chain(self):
        points = [[0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [0.3, 0.0, 0.0]]
        kernel = ("exp", (20.0, 0.5))
        rho = kernel_rho(points, [1.0, 2.0, 3.0], 0.15, kernel)
        self.check(
            points,
            [1.0, 2.0, 3.0],
            (0.15, 1.2, 0.25, 0.12),
            kernel,
            rho,
            [1, -1, -1],
            [0, 0, 1],
            [1, 1, 2],
        )

    def test_dc_inclusive_gaus(self):
        # d == dc exactly is inside the kernel ball; equal rho tie -> higher index.
        points = [[0.0, 0.0, 0.0], [0.125, 0.0, 0.0]]
        kernel = ("gaus", (0.125, 0.5))
        rho = kernel_rho(points, [1.0, 1.0], 0.125, kernel)
        self.assertAlmostEqual(rho[0], rho[1])
        self.check(
            points,
            [1.0, 1.0],
            (0.125, 1.2, 0.2, 0.1),
            kernel,
            rho,
            [-1, -1],
            [0, 1],
            [0, 1],
        )
        # Same pair below rhoc: index 0 follows 1 within do, 1 is a rejected root.
        res = self.check(
            points,
            [1.0, 1.0],
            (0.125, 1.4, 0.2, 0.1),
            kernel,
            rho,
            [1, -1],
            [-1, -1],
            [1, 1],
        )
        self.assertTrue(res["is_rejected_root"][1])

    def test_exp_duplicate_points(self):
        # Coincident points: k(0) = amp, so duplicates still pull each other.
        points = [[0.25, 0.0, 0.0], [0.25, 0.0, 0.0], [5.0, 0.0, 0.0]]
        kernel = ("exp", (3.0, 0.5))
        rho = kernel_rho(points, [1.0, 1.0, 1.0], 0.1, kernel)
        self.check(
            points,
            [1.0, 1.0, 1.0],
            (0.1, 0.5, 0.2, 0.08),
            kernel,
            rho,
            [1, -1, -1],
            [0, 0, 1],
            [1, 1, 2],
        )

    def test_flat_path_unchanged(self):
        points = [
            [0.0, 0.0, 0.0],
            [0.05, 0.0, 0.0],
            [-0.05, 0.0, 0.0],
            [0.05, 0.015, 0.0],
            [-0.06, 0.0, 0.0],
        ]
        weights = [1.0, 1.0, 1.0, 4.0, 1.0]
        params = (0.02, 1.2, 0.051, 0.06)
        default = reference_clue(points, weights, *params)
        for kernel in (FLAT, ("flat", (FLAT_KERNEL,))):
            res = reference_clue(points, weights, *params, kernel=kernel)
            for key in ("rho", "delta", "parent", "is_seed", "root", "labels"):
                np.testing.assert_array_equal(res[key], default[key])
        np.testing.assert_allclose(
            default["rho"], [1.0, 3.0, 1.5, 4.5, 1.5], rtol=0, atol=1e-9
        )
        np.testing.assert_array_equal(default["parent"], [1, 3, 4, -1, -1])
        np.testing.assert_array_equal(default["labels"], [0, 0, 1, 0, 1])

    def test_fuzz_parity(self):
        rng = np.random.default_rng(20261201)
        for trial in range(8):
            n = int(rng.integers(50, 200))
            points = rng.uniform(0, 2, size=(n, 3)).astype(np.float32)
            weights = rng.integers(1, 6, size=n).astype(np.float64)
            if trial % 2:
                kernel = ("gaus", (float(rng.uniform(0.02, 0.1)), 0.5))
            else:
                kernel = ("exp", (float(rng.uniform(5.0, 50.0)), 0.5))
            params = (0.08, 0.37, 0.56, 0.24)
            res = reference_clue(points, weights, *params, kernel=kernel)
            native = self.native(points, weights, *params, kernel=kernel)
            same = partitions_equal(res, native)
            self.assertTrue(
                same["equal"],
                f"trial {trial} kernel {kernel}: {same}, near_tie={res['near_tie']}",
            )


if __name__ == "__main__":
    unittest.main()

"""ARCHIVED_GRID equality with clue_comparison_runs.default_grid (imports torch)."""

import unittest

from clue_p1_tune import ARCHIVED_GRID


class ArchivedGridTests(unittest.TestCase):
    def test_archived_grid_equals_default_grid_euclidean(self):
        try:
            from clue_comparison_runs import default_grid
        except ImportError as exc:
            self.skipTest(f"torch-dependent module unavailable: {exc}")
        expected = [
            {k: p[k] for k in ("dc", "rhoc", "do", "dm")} for p in default_grid(False)
        ]
        self.assertEqual(ARCHIVED_GRID, expected)


if __name__ == "__main__":
    unittest.main()

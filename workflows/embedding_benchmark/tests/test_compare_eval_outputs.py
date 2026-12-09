"""Overlay plots read only eval-outputs metrics files."""

import json
import sys
import tempfile
import unittest
from pathlib import Path

import compare_eval_outputs as compare
from shared_package import package_root

sys.path.insert(0, str(package_root()))

from hgcal.metrics.multiplicity import (
    COSINE_RATIO_NAME,
    INPUT_PREFIX,
    SPREAD_RATIO_NAME,
    save_metrics,
)
from hgcal.metrics.reco_counts import RECO_EFFICIENCY, RECO_PURITY


def write_route(
    run: Path,
    route: str,
    clusterings: tuple[str, ...],
    n_events: dict[int, int],
    offset: float,
) -> None:
    metrics = {
        RECO_EFFICIENCY: {k: 0.5 + offset for k in n_events},
        RECO_PURITY: {k: 0.6 + offset for k in n_events},
        SPREAD_RATIO_NAME: {k: 0.4 + offset for k in n_events},
        INPUT_PREFIX + SPREAD_RATIO_NAME: {k: 0.9 for k in n_events},
        COSINE_RATIO_NAME: {k: 0.3 + offset for k in n_events},
    }
    for clustering in clusterings:
        save_metrics(
            metrics,
            n_events,
            run / "eval_outputs" / route / f"{route}_{clustering}_metrics.json",
        )


class CompareEvalOutputsTests(unittest.TestCase):
    def test_overlays_matching_routes_and_skips_missing_clusterings(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            counts = {2: 3, 3: 4}
            write_route(root / "pure", "pure_clue", ("clue",), counts, 0.0)
            write_route(
                root / "pure",
                "transformer_clue",
                ("clue", "average_linkage", "agglomerative"),
                counts,
                0.0,
            )
            write_route(
                root / "bias",
                "eta_phi_infonce",
                ("clue", "average_linkage", "agglomerative"),
                counts,
                0.1,
            )
            with self.assertRaisesRegex(ValueError, "use reference="):
                compare.parse_series(f"reference={root / 'pure'}")
            series = [
                compare.parse_series(f"reference={root / 'pure'}:transformer_clue"),
                compare.parse_series(f"eta-phi={root / 'bias'}"),
            ]
            self.assertEqual(series[1].route, "eta_phi_infonce")
            output = root / "comparison"
            output.mkdir()
            written = {path.name for path in compare.write_comparison(series, output)}
            for clustering in ("clue", "average_linkage", "agglomerative"):
                self.assertIn(f"comparison_{clustering}_by_multiplicity.png", written)
            self.assertIn("comparison_spread_ratio.png", written)
            self.assertIn("comparison_cosine_ratio.png", written)
            saved = json.loads((output / "comparison_clue_metrics.json").read_text())
            self.assertEqual(set(saved), {"reference", "eta-phi"})

    def test_rejects_routes_scored_on_different_events(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            write_route(root / "a", "route_a", ("clue",), {2: 3}, 0.0)
            write_route(root / "b", "route_b", ("clue",), {2: 4}, 0.0)
            series = [
                compare.parse_series(f"a={root / 'a'}"),
                compare.parse_series(f"b={root / 'b'}"),
            ]
            with self.assertRaisesRegex(ValueError, "different events"):
                compare.write_comparison(series, root / "out", ("clue",))

    def test_requires_existing_eval_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            with self.assertRaisesRegex(FileNotFoundError, "run eval-outputs first"):
                compare.parse_series(f"x={temporary}")


if __name__ == "__main__":
    unittest.main()

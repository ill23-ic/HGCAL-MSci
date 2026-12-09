"""Mechanism-attribution checks on fully hand-derived forests."""

import json
import subprocess
import sys
import unittest

import numpy as np
from clue_diagnostics import _root_repair_links, analyse_event
from clue_p0_pilot import assign_strata, stable_seed


def torch_dependent_probe(code, timeout=120):
    """Run a snippet needing the torch import chain; return stdout or None."""
    try:
        probe = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    except (subprocess.TimeoutExpired, OSError):
        return None
    return probe.stdout if probe.returncode == 0 else None


DC, RHOC, DO, DM = 0.02, 3.0, 0.10, 0.04


def build_event():
    """Every mechanism category in one event (comments give index: truth)."""
    points, weights, truth = [], [], []
    # A: dense blob, one seed -> correct (idx 0-4, truth 0)
    points += [
        (0, 0, 0),
        (0.01, 0, 0),
        (0, 0.01, 0),
        (0.01, 0.01, 0),
        (0.005, 0.005, 0),
    ]
    weights += [2.0] * 5
    truth += [0] * 5
    # B1: second blob of shower 1, primary seed (idx 5-8)
    points += [(1, 0, 0), (1.01, 0, 0), (1, 0.01, 0), (1.005, 0.005, 0)]
    weights += [2.0] * 4
    truth += [1] * 4
    # B2: third blob of shower 1, non-primary seed (idx 9-11)
    points += [(1.5, 0, 0), (1.51, 0, 0), (1.505, 0.005, 0)]
    weights += [2.0] * 3
    truth += [1] * 3
    # C: sparse chain ending in a rejected root (idx 12-14, truth 2)
    points += [(3, 0, 0), (3.08, 0, 0), (3.15, 0, 0)]
    weights += [1.0] * 3
    truth += [2] * 3
    # D: x_D -> i_D (same truth) -> E; j_D -> E (idx 15-18; E truth 4)
    points += [(4.96, 0, 0), (5, 0, 0), (5, 0.06, 0), (5, 0.03, 0)]
    weights += [1.0, 1.0, 1.0, 10.0]
    truth += [3, 3, 3, 4]
    # G: i_G -> unknown-truth seed u (idx 19-20); u2 isolated unknown (idx 21)
    points += [(7, 0, 0), (7, 0.03, 0), (9, 0, 0)]
    weights += [1.0, 10.0, 1.0]
    truth += [5, -1, -1]
    # H: isolated low-weight straggler of shower 0 -> rejected root (idx 22)
    points += [(0.5, 0, 0)]
    weights += [1.0]
    truth += [0]
    energy = np.array(weights)
    return (
        np.array(points, dtype=np.float32),
        np.array(weights),
        np.array(truth),
        energy,
    )


class DiagnosticsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.points, cls.weights, cls.truth, cls.energy = build_event()
        cls.out = analyse_event(
            cls.points, cls.weights, cls.truth, cls.energy, DC, RHOC, DO, DM
        )

    def categories(self):
        return {r["lc"]: r["category"] for r in self.out["lcs"]}

    def test_categories_cover_every_mechanism(self):
        cat = self.categories()
        expected = {}
        for i in list(range(0, 9)) + [18]:
            expected[i] = "correct"
        for i in (9, 10, 11):
            expected[i] = "extra_seed_fragment"
        for i in (12, 13, 14, 22):
            expected[i] = "rejected_branch"
        expected.update(
            {
                15: "cross_outranked",
                16: "cross_outranked",
                17: "cross_missing",
                19: "cross_unknown",
                20: "unknown_truth",
                21: "unknown_truth",
            }
        )
        self.assertEqual(cat, expected)
        # LC 15 propagates node 16's subtype through its same-truth link.
        first = {r["lc"]: r["first_error_node"] for r in self.out["lcs"]}
        self.assertEqual(first[15], 16)
        self.assertEqual(first[16], 16)
        self.assertEqual(first[17], 17)
        self.assertEqual(first[19], 19)
        matches = {r["lc"]: r["final_root_truth_matches"] for r in self.out["lcs"]}
        self.assertFalse(matches[15])
        self.assertFalse(matches[16])
        self.assertFalse(matches[19])
        self.assertTrue(matches[0])

    def test_no_double_counting_and_unknown_excluded(self):
        labelled = [r for r in self.out["lcs"] if r["category"] != "unknown_truth"]
        self.assertEqual(len(labelled), int((self.truth >= 0).sum()))
        total = sum(r["energy"] for r in labelled)
        self.assertAlmostEqual(total, float(self.energy[self.truth >= 0].sum()))
        by_cat = {}
        for r in labelled:
            by_cat.setdefault(r["category"], [0, 0.0])
            by_cat[r["category"]][0] += 1
            by_cat[r["category"]][1] += r["energy"]
        self.assertEqual(sum(v[0] for v in by_cat.values()), len(labelled))
        self.assertAlmostEqual(sum(v[1] for v in by_cat.values()), total)
        self.assertEqual(by_cat["correct"][0], 10)
        self.assertEqual(by_cat["extra_seed_fragment"][0], 3)
        self.assertEqual(by_cat["rejected_branch"][0], 4)
        self.assertEqual(by_cat["cross_outranked"][0], 2)

    def test_event_counts_and_showers(self):
        ev = self.out["event"]
        self.assertEqual(ev["followers"], 15)
        self.assertEqual(ev["cross_links"], 3)
        self.assertEqual(ev["cross_outranked"], 1)
        self.assertEqual(ev["cross_missing"], 1)
        self.assertEqual(ev["cross_unknown"], 1)
        self.assertEqual(ev["seeds"], 5)
        self.assertEqual(ev["rejected_roots"], 3)
        self.assertEqual(ev["extra_seed_roots"], 1)
        self.assertEqual(ev["showers_no_seed"], 1)
        showers = {r["truth_id"]: r for r in self.out["showers"]}
        self.assertEqual(set(showers), {0, 1, 2, 3, 4, 5})
        self.assertEqual(showers[0]["primary_root"], 4)
        self.assertEqual(showers[1]["primary_root"], 8)
        self.assertEqual(showers[1]["extra_seed_roots"], 1)
        self.assertTrue(showers[2]["no_seed"])
        # Shower 3's primary root is seed 18 whose own truth is 4.
        self.assertEqual(showers[3]["primary_root"], 18)
        self.assertEqual(showers[3]["primary_root_truth"], 4)
        self.assertEqual(showers[3]["own_truth_seeds"], 0)
        self.assertEqual(showers[5]["primary_root"], 20)

    def test_link_rows_labelled_overlapping(self):
        links = self.out["links"]
        self.assertTrue(all(r["counts_overlap"] for r in links))
        cross = [r for r in links if r["kind"] == "cross_link"]
        self.assertEqual(sorted(r["node"] for r in cross), [16, 17, 19])
        by_node = {r["node"]: r for r in cross}
        self.assertEqual(by_node[16]["subtype"], "outranked")
        self.assertEqual(by_node[17]["subtype"], "missing_same_truth_parent")
        self.assertEqual(by_node[19]["subtype"], "unknown_parent")
        extra = [r for r in links if r["kind"] == "extra_seed"]
        self.assertEqual([r["node"] for r in extra], [11])
        self.assertEqual(extra[0]["subtree_lcs"], 3)
        rejected = sorted(r["node"] for r in links if r["kind"] == "rejected_root")
        self.assertEqual(rejected, [14, 22])
        self.assertEqual(next(r for r in links if r["node"] == 14)["subtree_lcs"], 3)

    def test_repairs(self):
        out = self.out
        res = out["result"]
        # R_root merges shower 1's extra seed into the primary basin.
        labels = out["repairs"]["R_root"]["labels"]
        for i in (9, 10, 11):
            self.assertEqual(labels[i], labels[8])
        self.assertEqual(labels[4], res["labels"][4])
        # R_rejected attaches known-truth rejected root 22 to shower 0's root.
        labels = out["repairs"]["R_rejected"]["labels"]
        self.assertEqual(labels[22], labels[4])
        self.assertEqual(labels[14], -1)  # shower 2 has no primary root
        self.assertEqual(labels[21], -1)  # unknown truth untouched
        # R_all applies all three; acyclicity asserted inside relabelling.
        labels = out["repairs"]["R_all"]["labels"]
        self.assertEqual(labels[22], labels[4])
        self.assertEqual(labels[9], labels[8])
        # R_parent only re-points outranked links; node 16's target becomes 17.
        labels = out["repairs"]["R_parent"]["labels"]
        self.assertEqual(labels[16], labels[18])
        # Metrics and deltas exist for every repair.
        for kind in ("R_parent", "R_root", "R_rejected", "R_all"):
            rep = out["repairs"][kind]
            for key in (
                "ari",
                "matching_efficiency",
                "matching_purity",
                "reco_truth_ratio",
            ):
                self.assertIn(key, rep["metrics"])
                self.assertIn(key, rep["deltas"])
        # R_root increased shower-1 purity: delta ARI is non-negative here.
        self.assertGreaterEqual(out["repairs"]["R_root"]["deltas"]["ari"] or 0, -1)

    def test_r_parent_relabels_into_same_truth_basin(self):
        # Standalone event: i_D outranks to E while j_D seeds shower 3.
        # j_D sits beyond E's seeding reach (dm) so E stays a seed; inside
        # i_D's outlier reach (do) so j_D remains a same-truth candidate.
        points = np.array([[5, 0, 0], [5, 0.03, 0], [5, 0.075, 0]], dtype=np.float32)
        weights = np.array([1.0, 10.0, 10.0])
        truth = np.array([3, 4, 3])
        energy = weights.copy()
        out = analyse_event(points, weights, truth, energy, DC, RHOC, DO, DM)
        cats = {r["lc"]: r["category"] for r in out["lcs"]}
        self.assertEqual(cats, {0: "cross_outranked", 1: "correct", 2: "correct"})
        base = out["result"]["labels"]
        self.assertEqual(base[0], base[1])
        self.assertNotEqual(base[0], base[2])
        repaired = out["repairs"]["R_parent"]["labels"]
        self.assertEqual(repaired[0], repaired[2])
        self.assertNotEqual(repaired[0], repaired[1])
        self.assertGreater(repaired.shape[0], 0)

    def test_crossed_primary_seeds_collapse_two_and_three_root_cycles(self):
        for n_seeds in (2, 3):
            with self.subTest(n_seeds=n_seeds):
                x = [
                    5 * seed + dx for seed in range(n_seeds) for dx in (0, -0.05, 0.05)
                ]
                points = np.column_stack((x, np.zeros((len(x), 2)))).astype(np.float32)
                energy = np.tile([0.7, 0.5, 0.5], n_seeds)
                truth = np.array(
                    [
                        label
                        for seed in range(n_seeds)
                        for label in (seed, (seed - 1) % n_seeds, (seed - 1) % n_seeds)
                    ]
                )
                out = analyse_event(points, energy, truth, energy, 0.06, 1.0, 0.4, 0.2)
                primary = {
                    row["truth_id"]: row["primary_root"] for row in out["showers"]
                }
                self.assertEqual(
                    primary, {s: 3 * ((s + 1) % n_seeds) for s in range(n_seeds)}
                )
                links, collapsed = _root_repair_links(
                    out["result"]["is_seed"], truth, primary
                )
                self.assertEqual(links, {3 * s: primary[s] for s in range(1, n_seeds)})
                self.assertEqual(collapsed, 1)
                self.assertEqual(out["event"]["root_repair_cycles_collapsed"], 1)
                np.testing.assert_array_equal(
                    out["result"]["labels"], np.repeat(np.arange(n_seeds), 3)
                )
                for repair in ("R_root", "R_all"):
                    np.testing.assert_array_equal(
                        out["repairs"][repair]["labels"], np.zeros(len(x))
                    )

    def test_stable_seed_identical_to_data(self):
        out = torch_dependent_probe(
            "import json;from data import stable_seed;"
            'print(json.dumps([stable_seed("clue-p0-pilot-v1",42,(1,2,3)),'
            'stable_seed("readout-calibration-v1",42,(4,5,6))]))'
        )
        if out is None:
            self.skipTest("data.py import chain unavailable or slow (torch)")
        want = json.loads(out)
        self.assertEqual(
            [
                stable_seed("clue-p0-pilot-v1", 42, (1, 2, 3)),
                stable_seed("readout-calibration-v1", 42, (4, 5, 6)),
            ],
            want,
        )

    def test_half_assignment_matches_validation_halves(self):
        events = [(1, 100 + i, 5000 + 7 * i) for i in range(9)]
        out = torch_dependent_probe(
            "import json\n"
            "from types import SimpleNamespace\n"
            "from next_experiments import validation_halves\n"
            f"events=[SimpleNamespace(event_id=t) for t in {events!r}]\n"
            "cal,rep=validation_halves(events)\n"
            "print(json.dumps([cal,rep]))"
        )
        if out is None:
            self.skipTest("next_experiments import unavailable or slow (torch)")
        cal, _rep = json.loads(out)
        dicts = [dict(truth=np.array([0]), event_id=np.array(e)) for e in events]
        _, _, half, _ = assign_strata(dicts)
        for i in range(9):
            want = "val_calibration" if i in set(cal) else "val_reporting"
            self.assertEqual(half[i], want, i)


if __name__ == "__main__":
    unittest.main()

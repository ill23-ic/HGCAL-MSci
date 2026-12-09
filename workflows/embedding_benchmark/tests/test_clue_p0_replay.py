"""Replay accuracy and the scope of the full-cohort archival check."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import clue_p0_pilot as pilot
import numpy as np
from clue_reference import reference_clue


class P0ReplayTests(unittest.TestCase):
    def test_archive_gate_requires_canonical_route_complete_cohort_and_hash(self):
        route = "transformer_clue"
        n = pilot.ARCHIVED_TRANSFORMER_EVENTS
        digest = pilot.ARCHIVED_MANIFEST_SHA256
        self.assertEqual(
            pilot._archive_expected_ari(route, n, n, digest),
            pilot.EXPECTED_MEAN_EVENT_ARI,
        )
        for fixture in (
            ("edgeconv_clue", n, n, digest),
            (route, 1, n, digest),
            (route, 1, 1, digest),
            (route, n, n, "other"),
            (route, n, n, None),
        ):
            self.assertIsNone(pilot._archive_expected_ari(*fixture))

    def test_same_ari_does_not_hide_partition_mismatch(self):
        event = dict(
            clustering_points=np.zeros((4, 3)),
            energy=np.ones(4),
            truth=np.array([0, 0, 1, 1]),
            reco=np.array([0, 1, 0, 1]),
            event_id=(1, 2, 3),
        )
        different = np.array([0, 1, 1, 0])
        with patch.object(pilot, "native_labels", return_value=(different, "test")):
            _, summary, _ = pilot.replay_stage(
                [event], pilot.FROZEN_TRANSFORMER_PARAMETERS, "auto"
            )
        self.assertTrue(summary["ari_match"])
        self.assertFalse(summary["all_partitions_equal"])
        self.assertEqual(summary["status"], "mismatch")

    def test_archive_gate_can_fail_independently_of_selected_scores(self):
        labels = np.array([0, 0, 1, 1])
        event = dict(
            clustering_points=np.zeros((4, 3)),
            energy=np.ones(4),
            truth=labels,
            reco=labels,
            event_id=(1, 2, 3),
        )
        with patch.object(pilot, "native_labels", return_value=(labels, "test")):
            _, summary, _ = pilot.replay_stage(
                [event],
                pilot.FROZEN_TRANSFORMER_PARAMETERS,
                "auto",
                archive_expected_ari=pilot.EXPECTED_MEAN_EVENT_ARI,
            )
        self.assertTrue(summary["all_partitions_equal"])
        self.assertTrue(summary["ari_match"])
        self.assertFalse(summary["archive_ari_match"])
        self.assertEqual(summary["status"], "mismatch")

    def test_subset_replay_reports_success_and_real_mismatch_exits_nonzero(self):
        points = np.repeat([[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]], 3, axis=0)
        energy = np.ones(len(points))
        params = {
            k: v
            for k, v in pilot.FROZEN_TRANSFORMER_PARAMETERS.items()
            if k != "metric"
        }
        labels = reference_clue(points, energy, **params)["labels"]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            route = root / "transformer_clue"
            route.mkdir()
            for i, reco in enumerate((labels, np.zeros_like(labels))):
                for j in range(2):
                    np.savez(
                        route / f"event_{j:05d}.npz",
                        raw=points,
                        clustering_points=points,
                        energy=energy,
                        truth=labels,
                        reco=reco,
                        event_id=[1, 2, j],
                    )
                args = SimpleNamespace(
                    run_dir=root,
                    output=root / f"out{i}",
                    route=route.name,
                    max_events=1,
                    skip_export_hashes=True,
                    native="auto",
                    per_stratum=1,
                    seed=42,
                    diagnose="pilot",
                )
                with patch.object(
                    pilot, "native_labels", return_value=(labels, "test")
                ):
                    self.assertEqual(pilot.run(args), i)
                replay = json.loads(
                    (args.output / "historical_replay.json").read_text()
                )
                self.assertEqual(replay["mean_event_ari"], 1.0)
                self.assertIsNone(replay["archive_ari_match"])
                summary = json.loads((args.output / "SUMMARY.json").read_text())
                self.assertEqual(summary["status"], ("ok", "replay_mismatch")[i])

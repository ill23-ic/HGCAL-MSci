"""P1 tuning unit checks plus a synthetic end-to-end tune/merge/final run.

Native CLUE is used when importable; otherwise native_labels is patched with a
deterministic reference_clue stand-in so the orchestration still runs. The
synthetic run dirs carry the real NPZ key set under --skip-export-hashes.
"""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import clue_p1_tune as p1
import numpy as np
from clue_p0_pilot import FROZEN_TRANSFORMER_PARAMETERS, assign_strata
from clue_reference import FLAT, native_labels, reference_clue
from io_utils import sha256
from metrics import normalize


def mock_native(points, weights, dc, rhoc, do, dm, method="auto", kernel=FLAT):
    """Deterministic native stand-in with real CLUE semantics."""
    return reference_clue(points, weights, dc, rhoc, do, dm, kernel=kernel)[
        "labels"
    ], "mock-reference"


def fake_event(rng, index):
    n = int(rng.integers(80, 160))
    assign = rng.integers(0, 3, n)
    centers = np.array([[0.0, 0.0, 0.0], [0.9, 0.2, 0.1], [-0.2, 0.8, 0.3]])
    raw = centers[assign] + rng.normal(0, 0.02, size=(n, 3))
    truth = assign.astype(np.int64)
    truth[rng.random(n) < 0.1] = -1
    unit = normalize(raw)
    event_id = np.array([1, index + 1, index + 1], dtype=np.int64)
    return dict(
        raw=raw.astype(np.float32),
        unit=unit.astype(np.float32),
        clustering_points=unit.astype(np.float32),
        energy=rng.uniform(0.5, 3.0, n),
        truth=truth,
        reco=np.zeros(n, dtype=np.int64),
        event_id=event_id,
        selected_indices=np.arange(n),
        features=raw.astype(np.float32),
        physical_xyz=raw.astype(np.float32),
    )


def write_run_dir(root, n_events, seed=7):
    rng = np.random.default_rng(seed)
    run_dir = root / "pure-and-controls"
    max_dir = root / "max-recipe"
    for route in ("transformer_clue", "pure_clue", "edgeconv_clue"):
        (run_dir / route).mkdir(parents=True)
    (max_dir / "max_geo_recipe").mkdir(parents=True)
    events = [fake_event(rng, i) for i in range(n_events)]
    for i, event in enumerate(events):
        for route in ("transformer_clue", "edgeconv_clue"):
            np.savez(run_dir / route / f"event_{i:05d}.npz", **event)
        pure = dict(event, clustering_points=event["raw"])
        np.savez(run_dir / "pure_clue" / f"event_{i:05d}.npz", **pure)
        np.savez(max_dir / "max_geo_recipe" / f"event_{i:05d}.npz", **pure)
    return run_dir, max_dir, events


def write_export_run(root, n_events, route="edgeconv_clue", parameters=None, seed=7):
    """Synthetic run dir with real RUN.json/EXPORT/file hashes (non-smoke)."""
    rng = np.random.default_rng(seed)
    run_dir = root / "pure-and-controls"
    route_dir = run_dir / route
    route_dir.mkdir(parents=True)
    events = [fake_event(rng, i) for i in range(n_events)]
    for i, event in enumerate(events):
        np.savez(route_dir / f"event_{i:05d}.npz", **event)
    frozen = run_dir / "FROZEN_CLUE.json"
    frozen.write_text('{"frozen": true}')
    manifest = run_dir / "manifest.json.gz"
    manifest.write_bytes(b"manifest")
    files = [
        dict(
            file=f"event_{i:05d}.npz",
            sha256=sha256(route_dir / f"event_{i:05d}.npz"),
            entry=dict(
                event_id=[int(v) for v in event["event_id"]],
                selected_indices=[int(v) for v in event["selected_indices"]],
            ),
        )
        for i, event in enumerate(events)
    ]
    export = dict(
        parameters=(
            FROZEN_TRANSFORMER_PARAMETERS if parameters is None else parameters
        ),
        split="val",
        lc_cap=0,
        files=files,
        timing=dict(checkpoint_sha256="checkpoint"),
    )
    (route_dir / "EXPORT.json").write_text(json.dumps(export))
    run = dict(
        artifacts={
            "FROZEN_CLUE.json": sha256(frozen),
            f"{route}/EXPORT.json": sha256(route_dir / "EXPORT.json"),
        },
        reference_manifest_sha256=sha256(manifest),
    )
    (run_dir / "RUN.json").write_text(json.dumps(run))
    return run_dir, events


def fake_job_dir(root, route):
    """Minimal stage-B job output feeding final-mode collect_settings."""
    output = root / f"job_{route}"
    output.mkdir()
    row = dict(
        trial=0,
        kind="sobol",
        space="unit",
        weight="E",
        kernel="flat",
        kernel_params="[0.5]",
        dc=0.08,
        rhoc=0.5,
        do=0.56,
        dm=0.24,
        mean_event_ari=0.4,
        ari_events=8,
        matching_efficiency=0.5,
        matching_purity=0.6,
        f1=0.55,
        reco_truth_ratio=1.0,
        rejected_lcs=0,
        rejected_energy_fraction=0.0,
    )
    (output / "selected.json").write_text(
        json.dumps(
            dict(
                job=dict(
                    stage="B",
                    job_index=4,
                    route=route,
                    space="unit",
                    weight="E",
                    kernel="flat",
                ),
                best_ari=row,
                best_f1=dict(row, trial=1),
                frozen=row,
                candidates=2,
            )
        )
    )
    return output


class FrozenGateTests(unittest.TestCase):
    NATIVE = True

    @classmethod
    def setUpClass(cls):
        try:
            native_labels(np.zeros((1, 3), np.float32), np.ones(1), 0.1, 0.5, 0.2, 0.08)
        except ImportError:
            cls.NATIVE = False

    def tune_args(self, **kw):
        base = dict(
            mode="tune",
            stage="A",
            config_index=None,
            stage_b_plan=None,
            job_index=None,
            inputs=[],
            run_dir=None,
            max_run_dir=None,
            sibling_run_dir=None,
            output=None,
            native="auto",
            workers=1,
            trials=8,
            max_events=None,
            skip_export_hashes=True,
        )
        base.update(kw)
        return SimpleNamespace(**base)

    def run_patched(self, args):
        if self.NATIVE:
            return p1.run(args)
        with patch.object(p1, "native_labels", side_effect=mock_native):
            return p1.run(args)

    def test_export_parameters_assertion(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            run_dir, _ = write_export_run(root, 4)
            identity = p1.route_identity("edgeconv_clue", run_dir, 4, False)
            self.assertEqual(identity["status"], "ok")
            params, source = p1.frozen_parameters("edgeconv_clue", identity, False)
            self.assertEqual(source, "EXPORT.json")
            self.assertEqual(
                params,
                {
                    k: FROZEN_TRANSFORMER_PARAMETERS[k]
                    for k in ("dc", "rhoc", "do", "dm")
                },
            )
            wrong = dict(dc=0.09, rhoc=0.5, do=0.56, dm=0.24, metric="euclidean")
            run_dir2, _ = write_export_run(root / "bad", 4, parameters=wrong)
            identity2 = p1.route_identity("edgeconv_clue", run_dir2, 4, False)
            self.assertEqual(identity2["status"], "failed")
            checks = {c["check"]: c["ok"] for c in identity2["checks"]}
            self.assertFalse(checks["EXPORT frozen parameters"])

    def test_edgeconv_replay_gate(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            run_dir, _ = write_export_run(root, 8)
            job = fake_job_dir(root, "edgeconv_clue")
            args = self.tune_args(
                mode="final",
                inputs=[job],
                run_dir=run_dir,
                output=root / "final",
                skip_export_hashes=False,
            )
            self.assertEqual(self.run_patched(args), 1)
            summary = json.loads((root / "final" / "SUMMARY.json").read_text())
            self.assertEqual(summary["status"], "replay_mismatch")
            replay = summary["historical_replay"]
            self.assertTrue(replay["checked"])
            self.assertEqual(
                replay["expected_mean_event_ari"],
                p1.ARCHIVED_MEAN_EVENT_ARI["edgeconv_clue"],
            )

    def test_bootstrap_zero_and_shared_draws(self):
        stats = [
            dict(
                ari=0.5 + i * 0.01,
                matched_showers=3 + i % 2,
                truth_showers=5,
                reco_labelled=4 + i % 3,
            )
            for i in range(10)
        ]
        rows = p1.bootstrap_deltas(stats, stats, draws=200)
        for row in rows:
            self.assertEqual(row["observed_delta"], 0)
            self.assertEqual(row["bootstrap_mean"], 0)
            self.assertEqual(row["ci_lo"], 0)
            self.assertEqual(row["ci_hi"], 0)
            self.assertEqual(row["fraction_delta_le_zero"], 1.0)
        frozen = [
            dict(ari=0.4, matched_showers=2, truth_showers=5, reco_labelled=4)
            for _ in range(10)
        ]
        rows = p1.bootstrap_deltas(stats, frozen, draws=200)
        by_name = {r["statistic"]: r for r in rows}
        idx = np.random.default_rng(p1.BOOTSTRAP_SEED).integers(0, 10, size=(200, 10))
        ari_s = np.array([s["ari"] for s in stats])
        ari_f = np.array([f["ari"] for f in frozen])
        delta_ari = ari_s[idx].mean(1) - ari_f[idx].mean(1)
        self.assertAlmostEqual(
            by_name["mean_event_ari"]["bootstrap_mean"],
            float(delta_ari.mean()),
            places=12,
        )
        matched_s = np.array([s["matched_showers"] for s in stats])
        matched_f = np.array([f["matched_showers"] for f in frozen])
        delta_eff = (matched_s[idx].sum(1) - matched_f[idx].sum(1)) / 50.0
        self.assertAlmostEqual(
            by_name["matching_efficiency"]["bootstrap_mean"],
            float(delta_eff.mean()),
            places=12,
        )


class SearchSpaceTests(unittest.TestCase):
    def test_sobol_mapping_flat(self):
        bounds = dict(dc_lo=0.02, dc_hi=0.2)
        trials = p1.sobol_trials(256, bounds, 2.0, "flat")
        self.assertEqual(len(trials), 256)
        again = p1.sobol_trials(256, bounds, 2.0, "flat")
        for a, b in zip(trials, again):
            self.assertEqual(a["dc"], b["dc"])
            self.assertEqual(a["rhoc"], b["rhoc"])
        for entry in trials:
            self.assertTrue(bounds["dc_lo"] <= entry["dc"] <= bounds["dc_hi"])
            self.assertTrue(0.5 <= entry["rhoc"] / 2.0 <= 200.0)
            self.assertTrue(1.0 <= entry["dm"] / entry["dc"] <= 10.0)
            self.assertTrue(1.0 <= entry["do"] / entry["dc"] <= 20.0)
            self.assertAlmostEqual(entry["dc"], 0.02 * (0.2 / 0.02) ** entry["u_dc"])
            self.assertAlmostEqual(entry["rhoc"], entry["m"] * 2.0)
            self.assertEqual(entry["kernel"], FLAT)
        self.assertEqual(len({t["dc"] for t in trials}), 256)

    def test_sobol_mapping_kernel_dim(self):
        bounds = dict(dc_lo=0.02, dc_hi=0.2)
        for name, lo, hi in (("gaus", 0.25, 1.0), ("exp", 0.5, 5.0)):
            trials = p1.sobol_trials(64, bounds, 2.0, name)
            self.assertEqual(len(trials), 64)
            for entry in trials:
                s = entry["kernel_scale"]
                self.assertTrue(lo <= s <= hi)
                if name == "gaus":
                    self.assertEqual(entry["kernel"], ("gaus", (s * entry["dc"], 0.5)))
                else:
                    self.assertEqual(entry["kernel"], ("exp", (s / entry["dc"], 0.5)))
                self.assertAlmostEqual(s, lo * (hi / lo) ** entry["u_kernel"])

    def test_distance_bounds_zero_excluded(self):
        events = [
            dict(raw=np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])),
            dict(raw=np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]])),
            dict(raw=np.array([[0.0, 0.0, 0.0]])),
        ]
        bounds = p1.distance_bounds(events, [0, 1, 2], "raw")
        self.assertEqual(bounds["zero_distances"], 2)
        self.assertEqual(bounds["distances"], 3)
        self.assertAlmostEqual(
            bounds["dc_lo"], float(np.quantile([1.0, 2.0, 2.0], 0.01))
        )
        self.assertAlmostEqual(
            bounds["dc_hi"], float(np.quantile([1.0, 2.0, 2.0], 0.5))
        )

    def test_weights_and_calibration_e0(self):
        events = [
            dict(energy=np.array([1.0, 2.0])),
            dict(energy=np.array([3.0, 4.0])),
            dict(energy=np.array([100.0, 200.0])),
        ]
        e0 = p1.pooled_e0(events, [0, 1])
        self.assertAlmostEqual(e0, 2.5)
        event = events[2]
        np.testing.assert_allclose(p1.event_weights(event, "one", e0), [1.0, 1.0])
        np.testing.assert_allclose(p1.event_weights(event, "E", e0), [100.0, 200.0])
        np.testing.assert_allclose(
            p1.event_weights(event, "sqrtE", e0), [10.0, np.sqrt(200.0)]
        )
        np.testing.assert_allclose(
            p1.event_weights(event, "log1pE", e0), np.log1p([100.0 / 2.5, 200.0 / 2.5])
        )

    def test_selection_tiebreak_and_candidates(self):
        base = dict(
            space="unit",
            weight="E",
            kernel="flat",
            kernel_params="[0.5]",
            dc=None,
            rhoc=None,
            do=None,
            dm=None,
        )
        rows = [
            dict(
                base,
                trial=0,
                kind="sobol",
                mean_event_ari=0.5,
                f1=0.4,
                matching_efficiency=0.5,
                matching_purity=0.8,
            ),
            dict(
                base,
                trial=1,
                kind="sobol",
                mean_event_ari=0.5,
                f1=0.6,
                matching_efficiency=0.6,
                matching_purity=0.6,
            ),
            dict(
                base,
                trial=2,
                kind="frozen",
                mean_event_ari=0.4,
                f1=0.3,
                matching_efficiency=0.4,
                matching_purity=0.9,
            ),
            dict(
                base,
                trial=3,
                kind="frozen",
                space="raw",
                mean_event_ari=0.9,
                f1=0.9,
                matching_efficiency=0.9,
                matching_purity=0.9,
            ),
            dict(
                base,
                trial=4,
                kind="grid",
                mean_event_ari=0.2,
                f1=0.1,
                matching_efficiency=0.3,
                matching_purity=0.3,
            ),
        ]
        selected, candidates = p1.select_best(rows, "unit", "E", "flat")
        self.assertEqual([r["trial"] for r in candidates], [0, 1, 2, 4])
        self.assertEqual(selected["best_ari"]["trial"], 0)
        self.assertEqual(selected["best_f1"]["trial"], 1)
        selected, _ = p1.select_best(rows, "unit", "E", "gaus")
        self.assertEqual(selected["best_ari"]["trial"], 0)

    def test_pareto_front(self):
        def row(trial, eff, pur):
            return dict(
                trial=trial, kind="sobol", matching_efficiency=eff, matching_purity=pur
            )

        cand = [row(0, 0.5, 0.8), row(1, 0.6, 0.6), row(2, 0.4, 0.9), row(3, 0.3, 0.3)]
        front = p1.pareto_front(cand)
        self.assertEqual([r["trial"] for r in front], [0, 1, 2])

    def test_sensitivity_specs(self):
        selected = dict(
            dc=0.1, rhoc=1.0, do=0.5, dm=0.2, kernel="flat", kernel_params="[0.5]"
        )
        specs = p1.sensitivity_specs(selected, "flat")
        self.assertEqual(len(specs), 36)
        np.testing.assert_allclose(
            [s["factor"] for s in specs[:9]], np.linspace(0.5, 1.5, 9)
        )
        first = specs[0]
        self.assertEqual(first["parameter"], "dc")
        self.assertEqual(first["params"], dict(dc=0.05, rhoc=1.0, do=0.5, dm=0.2))
        self.assertEqual(first["kernel"], ("flat", (0.5,)))
        gaus = p1.sensitivity_specs(
            dict(selected, kernel="gaus", kernel_params="[0.05, 0.5]"), "gaus"
        )
        self.assertEqual(len(gaus), 45)
        std_specs = [s for s in gaus if s["parameter"] == "std"]
        self.assertEqual(len(std_specs), 9)
        self.assertEqual(std_specs[0]["kernel"], ("gaus", (0.025, 0.5)))
        self.assertEqual(std_specs[0]["params"], dict(dc=0.1, rhoc=1.0, do=0.5, dm=0.2))

    def test_pooled_metrics_hand(self):
        events = [
            dict(truth=np.array([0, 0, 1, 1, -1]), energy=np.ones(5)),
            dict(truth=np.array([0, 0]), energy=np.array([2.0, 2.0])),
        ]
        stats = [
            p1.event_stat(np.array([0, 0, 1, 1, -1]), events[0]),
            p1.event_stat(np.array([-1, -1]), events[1]),
        ]
        pooled = p1.pooled_metrics(stats)
        self.assertAlmostEqual(pooled["matching_efficiency"], 2.0 / 3.0)
        self.assertAlmostEqual(pooled["matching_purity"], 1.0)
        self.assertAlmostEqual(pooled["f1"], 0.8)
        self.assertAlmostEqual(pooled["reco_truth_ratio"], 2.0 / 3.0)
        self.assertAlmostEqual(pooled["mean_event_ari"], 0.5)
        self.assertEqual(pooled["ari_events"], 2)
        self.assertEqual(pooled["rejected_lcs"], 3)
        self.assertAlmostEqual(pooled["rejected_energy_fraction"], 5.0 / 9.0)


class EndToEndTests(unittest.TestCase):
    NATIVE = True

    @classmethod
    def setUpClass(cls):
        try:
            native_labels(np.zeros((1, 3), np.float32), np.ones(1), 0.1, 0.5, 0.2, 0.08)
        except ImportError:
            cls.NATIVE = False

    def tune_args(self, **kw):
        base = dict(
            mode="tune",
            stage="A",
            config_index=None,
            stage_b_plan=None,
            job_index=None,
            inputs=[],
            run_dir=None,
            max_run_dir=None,
            sibling_run_dir=None,
            output=None,
            native="auto",
            workers=1,
            trials=8,
            max_events=None,
            skip_export_hashes=True,
        )
        base.update(kw)
        return SimpleNamespace(**base)

    def run_patched(self, args, spy=None):
        target = native_labels if self.NATIVE else mock_native
        if spy is not None:

            def wrapper(points, weights, *a, **k):
                spy.append((points, weights))
                return target(points, weights, *a, **k)

            with patch.object(p1, "native_labels", side_effect=wrapper):
                return p1.run(args)
        if self.NATIVE:
            return p1.run(args)
        with patch.object(p1, "native_labels", side_effect=mock_native):
            return p1.run(args)

    def test_end_to_end(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            run_dir, max_dir, events = write_run_dir(root, 12)
            _, _, half, _ = assign_strata(events)
            calibration = {i for i in range(12) if half[i] == "val_calibration"}
            reporting = {i for i in range(12) if half[i] == "val_reporting"}
            self.assertTrue(calibration and reporting and not calibration & reporting)

            allowed_points = set()
            for space in ("unit", "raw"):
                for i in calibration:
                    allowed_points.add(p1.event_points(events[i], space).tobytes())

            stage_a = []
            spy = []
            for config_index in range(4):
                args = self.tune_args(
                    config_index=config_index,
                    run_dir=run_dir,
                    output=root / f"stageA_{config_index}",
                    workers=2 if config_index == 3 else 1,
                )
                self.assertEqual(self.run_patched(args, spy), 0)
                stage_a.append(args.output)
            self.assertTrue(spy)
            for points, weights in spy:
                self.assertIn(points.tobytes(), allowed_points)

            out = stage_a[0]
            for name in (
                "identity.json",
                "trials.csv",
                "selected.json",
                "pareto.csv",
                "sensitivity.csv",
                "SUMMARY.json",
            ):
                self.assertTrue((out / name).is_file(), name)
            summary = json.loads((out / "SUMMARY.json").read_text())
            self.assertEqual(summary["status"], "ok")
            self.assertFalse(summary["reporting_events_scored"])
            self.assertFalse(summary["test_records_opened"])
            self.assertEqual(summary["calibration_events"], len(calibration))
            trials = (out / "trials.csv").read_text().splitlines()
            self.assertEqual(len(trials) - 1, 8 + 1 + 17 + 2 * 4 * 9)
            selected = json.loads((out / "selected.json").read_text())
            self.assertIn("frozen", selected)
            self.assertIsNotNone(selected["best_ari"])

            with self.assertRaises(FileExistsError):
                self.run_patched(
                    self.tune_args(config_index=0, run_dir=run_dir, output=out)
                )

            merge = self.tune_args(
                mode="merge-a", inputs=stage_a, output=root / "merge"
            )
            self.assertEqual(self.run_patched(merge), 0)
            self.assertTrue((merge.output / "p1_stageA_summary.csv").is_file())
            plan = json.loads((merge.output / "stage_b_plan.json").read_text())
            self.assertEqual(len(plan["jobs"]), 6)
            self.assertEqual(
                [j["kernel"] for j in plan["jobs"]],
                ["gaus", "exp", "gaus", "exp", "flat", "flat"],
            )
            self.assertEqual(plan["jobs"][4]["route"], "edgeconv_clue")
            self.assertEqual(plan["jobs"][5]["route"], "max_geo_recipe")

            stage_b = []
            for job_index in (0, 4, 5):
                args = self.tune_args(
                    stage="B",
                    stage_b_plan=merge.output / "stage_b_plan.json",
                    job_index=job_index,
                    run_dir=run_dir,
                    max_run_dir=max_dir,
                    output=root / f"stageB_{job_index}",
                )
                self.assertEqual(self.run_patched(args), 0)
                stage_b.append(args.output)
            b0 = json.loads((stage_b[0] / "SUMMARY.json").read_text())
            self.assertEqual(b0["config"]["kernel"], "gaus")
            b0_trials = (stage_b[0] / "trials.csv").read_text().splitlines()
            self.assertEqual(len(b0_trials) - 1, 8 + 1 + 2 * 5 * 9)
            max_identity = json.loads((stage_b[2] / "identity.json").read_text())
            self.assertEqual(max_identity["status"], "ok")
            self.assertEqual(max_identity["parameters"], p1.FROZEN_MAX)

            final = self.tune_args(
                mode="final",
                inputs=[*stage_a, *stage_b],
                run_dir=run_dir,
                max_run_dir=max_dir,
                output=root / "final",
                workers=2,
            )
            self.assertEqual(self.run_patched(final), 0)
            for name in (
                "p1_summary.csv",
                "reporting_events.csv",
                "by_multiplicity.csv",
                "bootstrap.csv",
                "SUMMARY.json",
                "REPORTING.json",
            ):
                self.assertTrue((final.output / name).is_file(), name)
            fsum = json.loads((final.output / "SUMMARY.json").read_text())
            self.assertTrue(fsum["reporting_events_scored"])
            report = json.loads((final.output / "REPORTING.json").read_text())
            n_settings = len(report["settings"])
            routes = {s["route"] for s in report["settings"]}
            self.assertEqual(
                routes, {"transformer_clue", "edgeconv_clue", "max_geo_recipe"}
            )
            boot = (final.output / "bootstrap.csv").read_text().splitlines()
            self.assertEqual(len(boot) - 1, 4 * n_settings)
            reporting_lines = (
                (final.output / "reporting_events.csv").read_text().splitlines()
            )
            self.assertGreater(len(reporting_lines), n_settings * len(reporting))
            total_failed = sum(len(v) for v in report["diag_parity_failed"].values())
            if total_failed < 2 * len(reporting):
                self.assertTrue((final.output / "diag_category_totals.csv").is_file())
                self.assertTrue((final.output / "diag_category_shift.csv").is_file())
            replay = fsum["historical_replay"]["transformer_clue"]
            self.assertFalse(replay["checked"])
            self.assertIsNotNone(replay["mean_event_ari"])


if __name__ == "__main__":
    unittest.main()

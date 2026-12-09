"""Stage B2 plan, diagnostic regression and native end-to-end checks."""

import csv
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import clue_p1_b2 as b2
import clue_p1_b2_gate as gate
import clue_p1_tune as p1
import numpy as np
from clue_diagnostics import analyse_event, primary_roots
from clue_reference import (
    FLAT,
    labels_from_forest,
    native_labels,
    partitions_equal,
    reference_clue,
)
from io_utils import sha256
from test_clue_diagnostics import DC, DM, DO, RHOC, build_event
from test_clue_p1_tune import write_export_run

PLAN = Path(__file__).resolve().parents[1] / "configs/stage_b2.json"
STAGE_SCRIPT = Path(__file__).resolve().parents[1] / "scripts/hpc/stage_b2.sh"


class DiagnosticRegression(unittest.TestCase):
    def test_categories_and_repairs_on_crossed_seeds(self):
        for n in (2, 3):
            x = [5 * seed + dx for seed in range(n) for dx in (0.0, -0.05, 0.05)]
            points = np.column_stack((x, np.zeros(len(x))))
            energy = np.tile([0.7, 0.5, 0.5], n)
            truth = np.array(
                [s for seed in range(n) for s in (seed, (seed - 1) % n, (seed - 1) % n)]
            )
            args = points, energy, truth, energy, 0.06, 1.0, 0.4, 0.2
            out = analyse_event(*args)
            res = out["result"]
            parent = res["parent"].copy()
            old_primary = primary_roots(res, truth, energy)
            for seed in np.flatnonzero(res["is_seed"]):
                parent[seed] = old_primary[int(truth[seed])]
            with self.assertRaisesRegex(AssertionError, "contains a cycle"):
                labels_from_forest(parent, res["is_seed"])
            with patch(
                "clue_diagnostics._root_repair_links",
                side_effect=AssertionError("called repairs"),
            ):
                self.assertEqual(
                    analyse_event(*args, result=res, categories_only=True)["lcs"],
                    out["lcs"],
                )
            for name in ("R_root", "R_all"):
                np.testing.assert_array_equal(
                    out["repairs"][name]["labels"], np.zeros(len(x))
                )
            np.testing.assert_array_equal(res["labels"], np.repeat(np.arange(n), 3))
            labels, method = native_labels(
                points, energy, 0.06, 1.0, 0.4, 0.2, method="direct"
            )
            self.assertEqual(method, "direct-serial")
            self.assertTrue(partitions_equal(labels, res)["equal"])
            invalid = dict(res, parent=parent)
            for categories_only in (False, True):
                with self.assertRaisesRegex(AssertionError, "contains a cycle"):
                    analyse_event(
                        *args, result=invalid, categories_only=categories_only
                    )

    def test_categories_on_ordinary_forest(self):
        points, weights, truth, energy = build_event()
        args = points, weights, truth, energy, DC, RHOC, DO, DM
        out = analyse_event(*args)
        self.assertEqual(out["event"]["root_repair_cycles_collapsed"], 0)
        self.assertEqual(analyse_event(*args, categories_only=True)["lcs"], out["lcs"])
        self.assertTrue(
            partitions_equal(
                out["result"], reference_clue(points, weights, DC, RHOC, DO, DM)
            )["equal"]
        )


class CampaignTests(unittest.TestCase):
    def test_matched_sobol_and_substitution(self):
        plan = json.loads(PLAN.read_text())
        anchors = {
            "best_ari": dict(dc=0.05, rhoc=0.5, dm=0.15, do=0.35),
            "best_f1": dict(dc=0.08, rhoc=2.0, dm=0.24, do=0.56),
        }
        for offset in range(0, 12, 3):
            candidates = {}
            for index in range(offset, offset + 3):
                job = b2.job_config(plan, index)
                specs, bounds = b2.candidate_plan(plan, job, anchors, 1.0)
                candidates[job["kernel"]] = [
                    r["params"] for r in specs if r["kind"] == "sobol"
                ]
                self.assertEqual(len(candidates[job["kernel"]]), 128)
                for row in specs:
                    p = row["params"]
                    self.assertLessEqual(p["dm"], p["do"])
                    if row["kind"] == "anchor":
                        self.assertEqual(p, anchors[row["anchor"]])
                    else:
                        self.assertLessEqual(bounds["dc"][0], p["dc"])
                        self.assertLessEqual(p["dc"], bounds["dc"][1])
            self.assertEqual(candidates["flat"], candidates["gaus"])
            self.assertEqual(candidates["flat"], candidates["exp"])

    def test_native_pilot_sweep_and_final_on_hashed_validation_fixture(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            run_dir, events = write_export_run(root, 8, route="transformer_clue")
            _, _, half, _ = p1.assign_strata(events)
            allowed = {
                p1.event_points(e, "unit").tobytes()
                for e, h in zip(events, half)
                if h == "val_calibration"
            }
            plan = json.loads(PLAN.read_text())
            plan.update(
                validation_events=8,
                calibration_events=4,
                sobol_trials_per_job=4,
                pilot_sobol_indices=[0, 3],
            )
            plan_path = root / "fixture_plan.json"
            plan_path.write_text(json.dumps(plan))
            history = root / "history"
            stage_a = history / "stageA" / "config_2"
            stage_a.parent.mkdir(parents=True)
            args = SimpleNamespace(
                mode="tune",
                stage="A",
                config_index=2,
                trials=4,
                run_dir=run_dir,
                skip_export_hashes=False,
                max_events=None,
                workers=1,
                native="direct",
                output=stage_a,
            )
            self.assertEqual(p1.run(args), 0)

            observed = []

            def record(points, weights, *args, **kwargs):
                # The flat-limit synthetic toy has six LCs.
                if len(points) != 6:
                    observed.append(points.tobytes())
                return native_labels(points, weights, *args, **kwargs)

            with (
                patch.object(p1, "native_labels", side_effect=record),
                patch.object(b2, "native_labels", side_effect=record),
                patch.object(b2.importlib.metadata, "version", return_value="2.14.0"),
            ):
                for pilot in (True, False):
                    for index in (0, 1, 2):
                        args = SimpleNamespace(
                            plan=plan_path,
                            history=history,
                            run_dir=run_dir,
                            output=root / f"{pilot}_{index}",
                            job=index,
                            workers=1,
                            pilot=pilot,
                        )
                        self.assertEqual(b2.run(args), 0)
                        summary = json.loads((args.output / "SUMMARY.json").read_text())
                        self.assertEqual(summary["calibration_events"], 4)
                        self.assertFalse(summary["reporting_events_scored"])
                        self.assertFalse(summary["test_records_opened"])
                        self.assertEqual(summary["native_method"], ["direct-serial"])
                        self.assertEqual(
                            (args.output / "selected.json").exists(), not pilot
                        )
            self.assertTrue(observed)
            self.assertTrue(set(observed) <= allowed)
            for index in (0, 1, 2):
                pilot = json.loads((root / f"True_{index}/SUMMARY.json").read_text())
                sweep = json.loads((root / f"False_{index}/SUMMARY.json").read_text())
                self.assertEqual(pilot["candidate_sha256"], sweep["candidate_sha256"])
                self.assertEqual(
                    pilot["calibration_event_ids_sha256"],
                    sweep["calibration_event_ids_sha256"],
                )

            f = p1.FROZEN_READOUT["transformer_clue"]
            scores = [
                p1.event_stat(
                    native_labels(
                        p1.event_points(e, f["space"]),
                        e["energy"],
                        **f["params"],
                        kernel=FLAT,
                        method="direct",
                    )[0],
                    e,
                )
                for e in events
            ]
            expected = p1.pooled_metrics(scores)["mean_event_ari"]
            output = root / "report"
            args = SimpleNamespace(
                mode="final",
                inputs=[stage_a, root / "False_1", root / "False_2"],
                run_dir=run_dir,
                skip_export_hashes=False,
                max_events=None,
                workers=2,
                native="direct",
                output=output,
            )
            with patch.dict(p1.ARCHIVED_MEAN_EVENT_ARI, transformer_clue=expected):
                self.assertEqual(p1.run(args), 0)
            result = json.loads((output / "REPORTING.json").read_text())
            self.assertTrue(result["historical_replay"]["transformer_clue"]["match"])
            self.assertFalse(result["counterfactual_repairs_enabled"])
            self.assertFalse(result["test_records_opened"])
            self.assertTrue(
                any(
                    record["stage"] == "B2"
                    for setting in result["settings"]
                    for record in setting["selection_records"]
                )
            )
            with (output / "reporting_events.csv").open() as file:
                rows = list(csv.DictReader(file))
            self.assertEqual(
                {int(r["event_index"]) for r in rows},
                {i for i, label in enumerate(half) if label == "val_reporting"},
            )
            self.assertIn("exact_count", rows[0])


class StageB2ScriptGuards(unittest.TestCase):
    """stage_b2.sh must fail fast on environment mistakes, before release checks."""

    def run_script(self, mode="audit", env_overrides=None):
        env = {k: v for k, v in os.environ.items() if k != "B2_ROOT"}
        env.update(env_overrides or {})
        return subprocess.run(
            ["bash", str(STAGE_SCRIPT), mode],
            env=env,
            capture_output=True,
            text=True,
            timeout=60,
        )

    def test_b2_root_required(self):
        result = self.run_script()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("B2_ROOT", result.stderr)

    def test_b2_root_must_be_absolute(self):
        result = self.run_script(env_overrides={"B2_ROOT": "relative/results"})
        self.assertNotEqual(result.returncode, 0)

    def test_audit_refuses_existing_root(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            marker = root / "keep.txt"
            marker.write_text("keep")
            result = self.run_script(env_overrides={"B2_ROOT": str(root)})
            self.assertNotEqual(result.returncode, 0)
            self.assertEqual(marker.read_text(), "keep")
            self.assertEqual([p.name for p in root.iterdir()], ["keep.txt"])

    def test_pilot_requires_existing_audit_root(self):
        with tempfile.TemporaryDirectory() as directory:
            missing = Path(directory) / "results"
            result = self.run_script("pilot", {"B2_ROOT": str(missing)})
            self.assertNotEqual(result.returncode, 0)
            self.assertFalse(missing.exists())


class AuditRetryTests(unittest.TestCase):
    """A failed audit leaves no B2_ROOT, so the same path can be retried."""

    TRIAL_COLS = (
        "trial,kind,space,weight,kernel,kernel_params,dc,rhoc,do,dm,"
        "u_dc,u_m,u_a,u_b,u_kernel,m,a,b,kernel_scale,selection,"
        "parameter,factor,seconds,mean_event_ari,ari_events,"
        "matching_efficiency,matching_purity,f1,reco_truth_ratio,"
        "rejected_lcs,rejected_energy_fraction"
    ).split(",")
    STAGE_B = [
        (2, "gaus"),
        (2, "exp"),
        (3, "gaus"),
        (3, "exp"),
        (1, "gaus"),
        (1, "exp"),
        (5, "gaus"),
        (5, "exp"),
    ]
    KPARAMS = {"flat": "[0.5]", "gaus": "[0.5]", "exp": "[0.1]"}

    def row(self, trial, kind, space, weight, kernel, dc, ari, f1):
        r = dict(
            trial=trial,
            kind=kind,
            space=space,
            weight=weight,
            kernel=kernel,
            kernel_params=self.KPARAMS[kernel],
            dc=dc,
            rhoc=2.0,
            do=0.35,
            dm=0.15,
            seconds=1.0,
            mean_event_ari=ari,
            ari_events=600,
            matching_efficiency=0.8,
            matching_purity=0.8,
            f1=f1,
            reco_truth_ratio=1.0,
            rejected_lcs=0,
            rejected_energy_fraction=0.0,
        )
        return {k: r.get(k, "") for k in self.TRIAL_COLS}

    def selected_row(self, row):
        out = dict(row)
        for key in (
            "dc",
            "rhoc",
            "do",
            "dm",
            "seconds",
            "mean_event_ari",
            "f1",
            "matching_efficiency",
            "matching_purity",
            "reco_truth_ratio",
            "rejected_energy_fraction",
        ):
            out[key] = float(row[key])
        for key in ("trial", "ari_events", "rejected_lcs"):
            out[key] = int(row[key])
        for key in (
            "u_dc",
            "u_m",
            "u_a",
            "u_b",
            "u_kernel",
            "m",
            "a",
            "b",
            "kernel_scale",
            "selection",
            "parameter",
            "factor",
        ):
            out[key] = None
        return out

    def write_job(self, job_dir, job, rows, candidates, best_ari, best_f1):
        job_dir.mkdir(parents=True)
        with (job_dir / "trials.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(self.TRIAL_COLS))
            w.writeheader()
            w.writerows(rows)
        (job_dir / "SUMMARY.json").write_text(
            json.dumps(
                dict(
                    status="ok",
                    stage=job["stage"],
                    route="transformer_clue",
                    trials=len(rows),
                    sobol_trials=sum(r["kind"] == "sobol" for r in rows),
                    calibration_events=600,
                    reporting_events_scored=False,
                    test_records_opened=False,
                    bounds=dict(dc_lo=0.001, dc_hi=0.01, distances=1, zero_distances=0),
                )
            )
        )
        (job_dir / "selected.json").write_text(
            json.dumps(
                dict(
                    job=job,
                    candidates=candidates,
                    best_ari=self.selected_row(best_ari),
                    best_f1=self.selected_row(best_f1),
                )
            )
        )

    def make_stage_a(self, history):
        weights = ("one", "E", "sqrtE", "log1pE")
        for i in range(8):
            space, weight = ("unit", "raw")[i // 4], weights[i % 4]
            best = self.row(0, "sobol", space, weight, "flat", 0.005, 0.9, 0.9)
            filler = self.row(1, "anchor", space, weight, "flat", 0.05, 0.4, 0.5)
            job = dict(
                stage="A",
                config_index=i,
                route="transformer_clue",
                space=space,
                weight=weight,
                kernel="flat",
            )
            self.write_job(
                history / "stageA" / f"config_{i}", job, [best, filler], 1, best, best
            )

    def make_stage_b(self, history):
        for i, (config, kernel) in enumerate(self.STAGE_B):
            sel = json.loads(
                (history / "stageA" / f"config_{config}" / "selected.json").read_text()
            )
            space, weight = sel["job"]["space"], sel["job"]["weight"]
            rows = [
                self.row(
                    t,
                    "sobol",
                    space,
                    weight,
                    kernel,
                    0.005,
                    0.91 if t == 0 else 0.5,
                    0.92 if t == 1 else 0.6,
                )
                for t in range(256)
            ]
            rows += [
                self.row(t, "anchor", space, weight, kernel, 0.05, 0.4, 0.5)
                for t in range(256, 347)
            ]
            job = dict(
                stage="B",
                config_index=config,
                route="transformer_clue",
                space=space,
                weight=weight,
                kernel=kernel,
            )
            self.write_job(
                history / "stageB" / f"job_{i}", job, rows, 256, rows[0], rows[1]
            )

    def make_code_tree(self, code):
        for src in (
            "scripts/hpc/stage_b2.sh",
            "src/audit_clue_p1.py",
            "configs/stage_b2.json",
        ):
            dst = code / src
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes((PLAN.parents[1] / src).read_bytes())
        frozen = code.parent / "frozen"
        frozen.mkdir()
        (frozen / "marker.txt").write_text("frozen release")
        manifest = f"{sha256(frozen / 'marker.txt')}  marker.txt\n"
        (frozen / "SHA256SUMS").write_text(manifest)
        (code / "HISTORICAL_SHA256SUMS").write_text(manifest)
        files = (
            "scripts/hpc/stage_b2.sh",
            "src/audit_clue_p1.py",
            "configs/stage_b2.json",
            "HISTORICAL_SHA256SUMS",
        )
        (code / "SHA256SUMS").write_text(
            "".join(f"{sha256(code / f)}  {f}\n" for f in files)
        )
        return frozen

    def test_failed_audit_leaves_no_b2_root_and_retries(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            code = root / "code"
            code.mkdir()
            frozen = self.make_code_tree(code)
            history = root / "history"
            self.make_stage_a(history)
            results = root / "results" / "b2"
            env = {k: v for k, v in os.environ.items() if not k.startswith("B2_")}
            env["PATH"] = (
                str(Path(sys.executable).parent) + os.pathsep + env.get("PATH", "")
            )
            env.update(
                B2_ROOT=str(results),
                B2_HISTORY=str(history),
                B2_FROZEN_RELEASE=str(frozen),
            )
            script = code / "scripts/hpc/stage_b2.sh"

            def audit():
                return subprocess.run(
                    ["bash", str(script), "audit"],
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=120,
                )

            for attempt in (1, 2):
                result = audit()
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("stageB", result.stderr)
                self.assertNotIn("already exists", result.stderr)
                self.assertFalse(results.exists())

            self.make_stage_b(history)
            result = audit()
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertTrue((results / "audit" / "SUMMARY.json").is_file())


class GateHistoryTests(unittest.TestCase):
    def test_jobs_reads_explicit_history_not_root_parent(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            audit_dir = root / "audit"
            audit_dir.mkdir()
            good = root / "history_good"
            other = root / "history_other"
            good.mkdir()
            other.mkdir()
            (good / "evidence.json").write_text('{"ok": true}')
            (other / "evidence.json").write_text('{"ok": false}')
            audit = dict(
                status="ok",
                stage_b_verified=True,
                files={"evidence.json": sha256(good / "evidence.json")},
            )
            (audit_dir / "SUMMARY.json").write_text(json.dumps(audit))
            plan = root / "plan.json"
            plan.write_text("{}")
            with self.assertRaisesRegex(ValueError, "Historical audit file changed"):
                gate.jobs(root, "pilot", plan, root / "run_dir", other)

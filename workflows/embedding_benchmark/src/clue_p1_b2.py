"""Matched Stage B2 calibration-only kernel comparison."""

import argparse
import hashlib
import importlib.metadata
import json
import multiprocessing
import os
import resource
import sys
from pathlib import Path
from time import perf_counter

import clue_p1_tune as p1
import numpy as np
from clue_p0_pilot import pilot_selection
from clue_reference import FLAT, native_labels, partitions_equal, reference_clue
from io_utils import sha256, write_csv, write_json
from latent_diagnostics import clean_json
from scipy.stats import qmc

PARAMS = ("dc", "rhoc", "do", "dm")
OBJECTIVES = {"best_ari": "mean_event_ari", "best_f1": "f1"}
ROUTE = "transformer_clue"


def job_config(plan, index):
    jobs = [(a, kernel) for a in plan["stage_a_configs"] for kernel in plan["kernels"]]
    if not 0 <= index < len(jobs):
        raise ValueError(f"Job index {index} outside 0..{len(jobs) - 1}")
    a, kernel = jobs[index]
    return dict(
        stage="B2",
        route=ROUTE,
        config_index=a,
        job_index=index,
        space=p1.SPACES[a // 4],
        weight=p1.WEIGHTS[a % 4],
        kernel=kernel,
    )


def shape_at_edge(kind, attenuation, dc, amp):
    if kind == "gaus":
        return kind, (float(dc / np.sqrt(-2 * np.log(attenuation))), amp)
    if kind == "exp":
        return kind, (float(-np.log(attenuation) / dc), amp)
    return FLAT


def candidate_plan(plan, job, anchors, median_w):
    """Record absolute native parameters, including paired shape-only anchors."""
    kind, amp = job["kernel"], plan["amplitude"]
    radii = [row["dc"] for row in anchors.values()]
    rhocs = [row["rhoc"] for row in anchors.values()]
    radius_lo = min(radii) * plan["radius_multipliers"][0]
    radius_hi = max(radii) * plan["radius_multipliers"][1]
    if job["space"] == "unit":
        radius_hi = min(radius_hi, plan["unit_radius_cap"])
    rho_lo = min(min(rhocs), median_w) * plan["rhoc_multipliers"][0]
    rho_hi = max(max(rhocs), median_w) * plan["rhoc_multipliers"][1]
    bounds = dict(
        dc=[radius_lo, radius_hi],
        rhoc=[rho_lo, rho_hi],
        dm_over_dc=plan["dm_over_dc"],
        do_over_dm=plan["do_over_dm"],
        gaus_sigma_over_dc=plan["gaus_sigma_over_dc"],
        exp_decay_times_dc=plan["exp_decay_times_dc"],
    )
    if not all(
        np.isfinite(x) and x > 0 for x in (radius_lo, radius_hi, rho_lo, rho_hi)
    ):
        raise ValueError("Nonpositive or nonfinite search bound")
    candidates = []
    for objective, row in anchors.items():
        params = {k: row[k] for k in PARAMS}
        scales = [1.0] if kind == "flat" else plan["anchor_edge_attenuations"]
        for edge in scales:
            candidates.append(
                dict(
                    kind="anchor",
                    anchor=objective,
                    edge=edge,
                    params=params,
                    kernel=shape_at_edge(kind, edge, params["dc"], amp),
                )
            )
    # Five shared Sobol coordinates. Flat ignores coordinate 5, so the three
    # kernels see exactly the same first four coordinates at each trial index.
    samples = qmc.Sobol(5, scramble=True, seed=plan["sobol_seed"]).random(
        plan["sobol_trials_per_job"]
    )
    for index, u in enumerate(samples):
        dc = float(p1.log_uniform(u[0], *bounds["dc"]))
        rhoc = float(p1.log_uniform(u[1], *bounds["rhoc"]))
        dm = float(p1.log_uniform(u[2], *bounds["dm_over_dc"]) * dc)
        do = float(p1.log_uniform(u[3], *bounds["do_over_dm"]) * dm)
        if kind == "gaus":
            kernel = (
                kind,
                (float(p1.log_uniform(u[4], *bounds["gaus_sigma_over_dc"]) * dc), amp),
            )
        elif kind == "exp":
            kernel = (
                kind,
                (float(p1.log_uniform(u[4], *bounds["exp_decay_times_dc"]) / dc), amp),
            )
        else:
            kernel = FLAT
        candidates.append(
            dict(
                kind="sobol",
                sobol_index=index,
                params=dict(dc=dc, rhoc=rhoc, do=do, dm=dm),
                kernel=kernel,
            )
        )
    return candidates, bounds


def validate_split(run_dir, plan):
    route_dir = run_dir / ROUTE
    expected = plan["validation_events"]
    # Inspect the declared split before loading any event records.
    export = json.loads((route_dir / "EXPORT.json").read_text())
    if export.get("split") != "val" or export.get("lc_cap") != 0:
        raise ValueError("Expected an uncapped validation export")
    if (
        len(export["files"]) != expected
        or len(list(route_dir.glob("event_*.npz"))) != expected
    ):
        raise ValueError(f"Expected exactly {expected} archived validation events")
    identity = p1.route_identity(ROUTE, run_dir, expected, False)
    if identity["status"] != "ok":
        raise ValueError(
            "Archived identity failed: "
            + str([c for c in identity["checks"] if not c["ok"]][:10])
        )
    events = [p1.load_event(route_dir, i) for i in range(expected)]
    mult, size, half, ids = p1.assign_strata(events)
    cal = [i for i, label in enumerate(half) if label == "val_calibration"]
    if len(cal) != plan["calibration_events"] or len(set(ids)) != expected:
        raise ValueError("Calibration size or validation identity mismatch")
    digest = hashlib.sha256(json.dumps([ids[i] for i in cal]).encode()).hexdigest()
    return identity, events, cal, (mult, size, ids), digest


def flat_limit(points, weights, params, kernel, attenuation):
    native_flat, _ = native_labels(
        points, weights, **params, kernel=FLAT, method="direct"
    )
    native_smooth, _ = native_labels(
        points, weights, **params, kernel=kernel, method="direct"
    )
    flat = reference_clue(points, weights, **params, kernel=FLAT)
    smooth = reference_clue(points, weights, **params, kernel=kernel)
    bound = (1.0 - attenuation + 2e-7) * max(float(np.max(flat["rho"], initial=0)), 1.0)
    delta = float(np.max(np.abs(flat["rho"] - smooth["rho"]), initial=0))
    if delta > bound:
        raise AssertionError(f"Flat-limit density difference {delta} exceeds {bound}")
    return dict(
        native_flat_vs_limit=partitions_equal(native_flat, native_smooth)["equal"],
        reference_flat_vs_limit=partitions_equal(flat, smooth)["equal"],
        flat_native_reference=partitions_equal(flat, native_flat)["equal"],
        limit_native_reference=partitions_equal(smooth, native_smooth)["equal"],
        max_abs_rho_delta=delta,
        rho_bound=bound,
        flat_rho_pairs=flat["near_tie"]["rho_pairs"],
        flat_rhoc_near_ties=flat["near_tie"]["rhoc"],
    )


def run(args):
    started = perf_counter()
    plan = json.loads(args.plan.read_text())
    if args.workers < 1:
        raise ValueError("Workers must be positive")
    job = job_config(plan, args.job)
    space, weight, kind = (job[key] for key in ("space", "weight", "kernel"))
    stage_a = args.history / "stageA" / f"config_{job['config_index']}"
    selected_path = stage_a / "selected.json"
    stage_a_selected = json.loads(selected_path.read_text())
    stage_a_summary = json.loads((stage_a / "SUMMARY.json").read_text())
    if (
        stage_a_summary.get("status") != "ok"
        or stage_a_summary.get("calibration_events") != plan["calibration_events"]
        or stage_a_summary.get("reporting_events_scored") is not False
        or stage_a_summary.get("test_records_opened") is not False
        or any(
            stage_a_selected["job"][key] != job[key]
            for key in ("space", "weight", "route")
        )
        or stage_a_selected["job"]["kernel"] != "flat"
    ):
        raise ValueError(f"Invalid Stage A reference {stage_a}")
    anchors = {k: stage_a_selected[k] for k in OBJECTIVES}
    identity, events, cal, (mult, size, ids), digest = validate_split(
        args.run_dir, plan
    )
    p1._WORKER_METHOD = "direct"
    e0 = p1.pooled_e0(events, cal)
    sample = [events[i] for i in cal]
    points = [p1.event_points(e, space) for e in sample]
    weights = [p1.event_weights(e, weight, e0) for e in sample]
    median_w = float(np.median(np.concatenate(weights)))
    candidates, bounds = candidate_plan(plan, job, anchors, median_w)
    args.output.mkdir(parents=True, exist_ok=False)
    write_json(args.output / "identity.json", clean_json(identity))
    write_json(args.output / "candidates.json", candidates)

    sanity = []
    pilot_specs = []
    if args.pilot:
        pilot_specs = [
            entry
            for entry in candidates
            if entry["kind"] == "anchor"
            or entry.get("sobol_index") in plan["pilot_sobol_indices"]
        ]
        dc = bounds["dc"][1]
        dm = bounds["dm_over_dc"][1] * dc
        stress = dict(
            dc=dc, rhoc=bounds["rhoc"][0], dm=dm, do=bounds["do_over_dm"][1] * dm
        )
        pilot_specs.append(
            dict(
                kind="stress",
                params=stress,
                kernel=shape_at_edge(kind, 0.95, dc, plan["amplitude"]),
            )
        )
        for smooth in [kind] if kind != "flat" else ["gaus", "exp"]:
            toy = np.array([[0, 0], [0.04, 0], [0.1, 0], [1, 0], [1.04, 0], [1.1, 0]])
            toy_weights = np.array([1.0, 1.7, 0.9, 1.1, 1.8, 0.8])
            toy_params = dict(dc=0.15, rhoc=0.5, do=0.25, dm=0.2)
            edge = plan["flat_limit_edge_attenuation"]
            kernel = shape_at_edge(smooth, edge, toy_params["dc"], plan["amplitude"])
            result = flat_limit(toy, toy_weights, toy_params, kernel, edge)
            if not all(
                result[k]
                for k in (
                    "native_flat_vs_limit",
                    "reference_flat_vs_limit",
                    "flat_native_reference",
                    "limit_native_reference",
                )
            ):
                raise AssertionError(f"Synthetic flat limit failed: {result}")
            sanity.append(
                dict(
                    scope="synthetic",
                    objective="",
                    event_id="",
                    kernel=smooth,
                    **result,
                )
            )

        if kind != "flat":
            mask = pilot_selection(
                sample,
                [ids[i] for i in cal],
                [mult[i] for i in cal],
                [size[i] for i in cal],
                plan["pilot_parity_events_per_stratum"],
                plan["sobol_seed"],
            )
            for objective, anchor in anchors.items():
                params = {k: anchor[k] for k in PARAMS}
                kernel = shape_at_edge(kind, edge, params["dc"], plan["amplitude"])
                for i in np.flatnonzero(mask):
                    result = flat_limit(points[i], weights[i], params, kernel, edge)
                    sanity.append(
                        dict(
                            scope="calibration",
                            objective=objective,
                            event_id="/".join(map(str, ids[cal[i]])),
                            kernel=kind,
                            **result,
                        )
                    )
        write_csv(args.output / "flat_limit.csv", sanity)

    p1.reset_worker_events()
    scope = space, weight
    p1.register_worker_events(scope, points, weights)
    frozen = p1.FROZEN_READOUT[ROUTE]
    frozen_scope = frozen["space"], frozen["weight"]
    p1.register_worker_events(
        frozen_scope,
        [p1.event_points(e, frozen_scope[0]) for e in sample],
        [p1.event_weights(e, frozen_scope[1], e0) for e in sample],
    )
    frozen_params, source = p1.frozen_parameters(ROUTE, identity, False)
    pool = (
        multiprocessing.get_context("fork").Pool(args.workers)
        if args.workers > 1
        else None
    )
    rows, cache, methods = [], {}, set()

    def score(entry, active_scope):
        params, kernel = entry["params"], entry["kernel"]
        key = (active_scope, tuple(params[k] for k in PARAMS), kernel)
        if key in cache:
            return cache[key], 0.0
        t0 = perf_counter()
        labels, used = p1.evaluate_labels(
            range(len(cal)), active_scope, params, kernel, pool
        )
        methods.update(used)
        metrics = p1.pooled_metrics(
            [p1.event_stat(lab, e) for lab, e in zip(labels, sample)]
        )
        cache[key] = metrics
        return metrics, perf_counter() - t0

    try:
        for entry in pilot_specs if args.pilot else candidates:
            metrics, seconds = score(entry, scope)
            extra = {k: entry.get(k) for k in ("anchor", "edge", "sobol_index")}
            rows.append(
                p1.trial_row(
                    len(rows),
                    entry["kind"],
                    space,
                    weight,
                    entry["kernel"],
                    entry["params"],
                    metrics,
                    seconds,
                    extra,
                )
            )
        if args.pilot and kind == "flat":
            for row in rows:
                if row["kind"] != "anchor":
                    continue
                expected = anchors[row["anchor"]]
                for metric in (
                    "mean_event_ari",
                    "matching_efficiency",
                    "matching_purity",
                    "f1",
                ):
                    if not np.isclose(
                        row[metric], expected[metric], rtol=0.0, atol=1e-9
                    ):
                        raise AssertionError(
                            f"Historical Stage A anchor replay mismatch: {row} vs {expected}"
                        )
        if not args.pilot:
            entry = dict(params=frozen_params, kernel=FLAT)
            metrics, seconds = score(entry, frozen_scope)
            frozen_row = p1.trial_row(
                len(rows),
                "frozen",
                *frozen_scope,
                FLAT,
                frozen_params,
                metrics,
                seconds,
            )
            selected = {
                name: max(
                    (r for r in rows if r[metric] is not None), key=lambda r: r[metric]
                )
                for name, metric in OBJECTIVES.items()
            }
            write_json(
                args.output / "selected.json",
                clean_json(
                    dict(job=job, frozen=frozen_row, candidates=len(rows), **selected)
                ),
            )
            rows.append(dict(frozen_row, anchor=None, edge=None, sobol_index=None))
    finally:
        if pool is not None:
            pool.close()
            pool.join()

    if methods != {"direct-serial"}:
        raise RuntimeError(f"Unexpected native methods {methods}")
    write_csv(args.output / "trials.csv", rows)
    usage = resource.getrusage(resource.RUSAGE_SELF)
    child = resource.getrusage(resource.RUSAGE_CHILDREN)
    write_json(
        args.output / "SUMMARY.json",
        clean_json(
            dict(
                status="ok",
                pilot=args.pilot,
                job=job,
                versions=p1.version_block(),
                pbs_job_id=os.environ.get("PBS_JOBID"),
                native_package=importlib.metadata.version("CLUEstering"),
                native_method=sorted(methods),
                workers=args.workers,
                bounds=bounds,
                e0=e0,
                median_weight=median_w,
                plan_sha256=sha256(args.plan),
                stage_a_selected_sha256=sha256(selected_path),
                frozen_parameters_source=source,
                validation_export_sha256=sha256(args.run_dir / ROUTE / "EXPORT.json"),
                calibration_event_ids_sha256=digest,
                calibration_events=len(cal),
                reporting_events_available=len(events) - len(cal),
                reporting_events_scored=False,
                test_records_opened=False,
                candidates=len(candidates),
                evaluated=len(rows),
                trials_sha256=sha256(args.output / "trials.csv"),
                candidate_sha256=sha256(args.output / "candidates.json"),
                flat_limit_sha256=sha256(args.output / "flat_limit.csv")
                if args.pilot
                else None,
                selected_sha256=None
                if args.pilot
                else sha256(args.output / "selected.json"),
                distinct_evaluations=len(cache),
                max_trial_seconds=max(r["seconds"] for r in rows),
                total_seconds=perf_counter() - started,
                ru_maxrss_parent=usage.ru_maxrss,
                ru_maxrss_max_child=child.ru_maxrss,
                ru_maxrss_unit="bytes" if sys.platform == "darwin" else "KiB",
            )
        ),
    )
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("plan", "history", "run-dir", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--job", required=True, type=int)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--pilot", action="store_true")
    raise SystemExit(run(parser.parse_args()))


if __name__ == "__main__":
    main()

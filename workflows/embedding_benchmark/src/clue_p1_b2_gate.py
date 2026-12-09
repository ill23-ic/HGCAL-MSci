"""Validate immutable campaign evidence and size the sweep from its pilot."""

import argparse
import json
import math
from pathlib import Path

from clue_p1_b2 import job_config
from io_utils import sha256


def jobs(root, mode, plan_path, run_dir, history):
    plan = json.loads(plan_path.read_text())
    audit = json.loads((root / "audit" / "SUMMARY.json").read_text())
    if audit["status"] != "ok" or not audit["stage_b_verified"]:
        raise ValueError("Full historical audit required")
    for name, digest in audit["files"].items():
        if sha256(history / name) != digest:
            raise ValueError(f"Historical audit file changed: {name}")
    plan_hash = sha256(plan_path)
    export_hash = sha256(run_dir / "transformer_clue" / "EXPORT.json")
    all_reports = []
    for i in range(len(plan["stage_a_configs"]) * len(plan["kernels"])):
        job = job_config(plan, i)
        job_dir = root / mode / f"job_{i}"
        report = json.loads((job_dir / "SUMMARY.json").read_text())
        historical = audit["files"][
            f"stageA/config_{job['config_index']}/selected.json"
        ]
        if (
            report["status"] != "ok"
            or report["pilot"] != (mode == "pilot")
            or report["job"] != job
            or report["plan_sha256"] != plan_hash
            or report["native_method"] != ["direct-serial"]
            or report["workers"] != 8
            or report["native_package"] != "2.14.0"
            or report["stage_a_selected_sha256"] != historical
            or report["validation_export_sha256"] != export_hash
            or report["calibration_events"] != plan["calibration_events"]
            or report["reporting_events_scored"] is not False
            or report["test_records_opened"] is not False
            or report["trials_sha256"] != sha256(job_dir / "trials.csv")
            or report["candidate_sha256"] != sha256(job_dir / "candidates.json")
        ):
            raise ValueError(f"Invalid {mode} evidence for job {i}")
        if mode == "pilot":
            if (
                report["ru_maxrss_unit"] != "KiB"
                or report["max_trial_seconds"] <= 0
                or report["flat_limit_sha256"] != sha256(job_dir / "flat_limit.csv")
            ):
                raise ValueError(f"Incomplete {mode} evidence for job {i}")
        elif report["evaluated"] != report["candidates"] + 1 or report[
            "selected_sha256"
        ] != sha256(job_dir / "selected.json"):
            raise ValueError(f"Selection evidence changed for job {i}")
        all_reports.append(report)
    if len({r["calibration_event_ids_sha256"] for r in all_reports}) != 1:
        raise ValueError("Calibration identities differ across jobs")
    return all_reports


def estimate(reports):
    # Extrapolate the slowest full-cohort trial including stress. Use a
    # pessimistic sum of process peaks plus margin (shared memory double-counted).
    seconds = max(
        r["total_seconds"] + 1.25 * (r["candidates"] + 1) * r["max_trial_seconds"]
        for r in reports
    )
    gib = max(
        (r["ru_maxrss_parent"] + r["workers"] * r["ru_maxrss_max_child"])
        for r in reports
    ) / (1024**2)
    minutes = max(60, 30 * math.ceil(seconds / 1800))
    walltime = f"{minutes // 60:02d}:{minutes % 60:02d}:00"
    return walltime, f"{max(4, math.ceil(1.25 * gib))}gb"


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["pilot", "sweep"])
    for arg in ("root", "plan", "run_dir"):
        p.add_argument(arg, type=Path)
    p.add_argument("--history", type=Path, required=True)
    args = p.parse_args()
    pilots = jobs(args.root, "pilot", args.plan, args.run_dir, args.history)
    if args.mode == "pilot":
        print(*estimate(pilots))
    else:
        sweep = jobs(args.root, "sweep", args.plan, args.run_dir, args.history)
        for a, b in zip(pilots, sweep):
            for key in ("calibration_event_ids_sha256", "candidate_sha256"):
                if a[key] != b[key]:
                    raise ValueError(f"Pilot and sweep disagree on {key}")

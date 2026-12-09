"""Read every archived P1 trial and verify both stored selections."""

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
from statistics import median

OBJECTIVES = {"best_ari": "mean_event_ari", "best_f1": "f1"}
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


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_job(path, stage):
    summary = json.loads((path / "SUMMARY.json").read_text())
    selected = json.loads((path / "selected.json").read_text())
    if (
        summary["status"] != "ok"
        or summary["calibration_events"] != 600
        or summary["reporting_events_scored"] is not False
        or summary["test_records_opened"] is not False
        or selected["job"]["stage"] != stage
    ):
        raise ValueError(f"Invalid provenance in {path}")
    with (path / "trials.csv").open(newline="") as file:
        rows = list(csv.DictReader(file))
    kinds = Counter(row["kind"] for row in rows)
    if len(rows) != summary["trials"] or kinds["sobol"] != summary["sobol_trials"]:
        raise ValueError(f"Row count mismatch in {path}")
    if len({row["trial"] for row in rows}) != len(rows):
        raise ValueError(f"Duplicate trial IDs in {path}")
    job = selected["job"]
    candidates = [
        row
        for row in rows
        if row["kind"] in ("sobol", "grid")
        or (
            row["kind"] == "frozen"
            and all(row[k] == job[k] for k in ("space", "weight", "kernel"))
        )
    ]
    if len(candidates) != selected["candidates"]:
        raise ValueError(f"Candidate count mismatch in {path}")
    for objective, metric in OBJECTIVES.items():
        best = max((r for r in candidates if r[metric]), key=lambda r: float(r[metric]))
        choice = selected[objective]
        for key in (
            "trial",
            "kind",
            "space",
            "weight",
            "kernel",
            "kernel_params",
            "dc",
            "rhoc",
            "do",
            "dm",
            "mean_event_ari",
            "f1",
        ):
            same = (
                (not best[key] and choice[key] is None)
                or (str(choice[key]) == best[key])
                or (
                    key in {"dc", "rhoc", "do", "dm", "mean_event_ari", "f1"}
                    and choice[key] is not None
                    and float(best[key]) == choice[key]
                )
            )
            if not same:
                raise ValueError(
                    f"{objective} differs in {key} from the trial-table optimum in {path}"
                )
    return summary, selected, rows, candidates


def audit(history, output, stage_a_only):
    result, coverage = [], []
    files, stage_a = {}, {}

    def inspect(path, stage):
        for name in ("SUMMARY.json", "selected.json", "trials.csv"):
            files[str((path / name).relative_to(history))] = digest(path / name)
        summary, selected, rows, candidates = load_job(path, stage)
        for objective in OBJECTIVES:
            row = selected[objective]
            result.append(
                dict(
                    stage=stage,
                    job=path.name,
                    objective=objective,
                    **{
                        key: row[key]
                        for key in (
                            "trial",
                            "kind",
                            "space",
                            "weight",
                            "kernel",
                            "kernel_params",
                            "dc",
                            "rhoc",
                            "do",
                            "dm",
                            "mean_event_ari",
                            "f1",
                            "matching_efficiency",
                            "matching_purity",
                            "reco_truth_ratio",
                            "rejected_lcs",
                            "rejected_energy_fraction",
                        )
                    },
                )
            )
        groups = {}
        for row in rows:
            groups.setdefault(
                (row["kind"], row["space"], row["weight"], row["kernel"]), []
            ).append(row)
        for (kind, space, weight, kernel), group in groups.items():
            radii = [float(row["dc"]) for row in group]
            anchor = stage_a.get((space, weight), {}).get("anchors", [])
            overlaps = [
                entry
                for entry in group
                if any(float(entry["dc"]) == ref["dc"] for ref in anchor)
            ]
            equivalent = sum(
                any(
                    all(
                        float(entry[key]) == ref[key]
                        for key in ("dc", "rhoc", "do", "dm")
                    )
                    for ref in anchor
                )
                for entry in group
            )
            record = dict(
                stage=stage,
                job=path.name,
                kind=kind,
                space=space,
                weight=weight,
                kernel=kernel,
                rows=len(group),
                eligible=sum(row in candidates for row in group),
                sobol_dc_lo=summary["bounds"]["dc_lo"],
                sobol_dc_hi=summary["bounds"]["dc_hi"],
                outside_sobol_dc=sum(
                    d < summary["bounds"]["dc_lo"] or d > summary["bounds"]["dc_hi"]
                    for d in radii
                ),
                at_stage_a_anchor_radius=len(overlaps),
                exact_four_param_anchor=equivalent,
            )
            for key in (
                "dc",
                "rhoc",
                "do",
                "dm",
                "mean_event_ari",
                "f1",
                "reco_truth_ratio",
                "rejected_lcs",
                "rejected_energy_fraction",
                "seconds",
            ):
                values = sorted(float(row[key]) for row in group if row.get(key))
                record[f"{key}_min"] = values[0] if values else None
                record[f"{key}_median"] = median(values) if values else None
                record[f"{key}_max"] = values[-1] if values else None
            for key, bounds in (
                ("dm_over_dc", [float(r["dm"]) / float(r["dc"]) for r in group]),
                ("do_over_dc", [float(r["do"]) / float(r["dc"]) for r in group]),
                ("edge_retention", [edge_retention(r) for r in group]),
            ):
                record[f"{key}_min"], record[f"{key}_max"] = min(bounds), max(bounds)
            coverage.append(record)
        return summary, selected

    for i in range(8):
        _, selected = inspect(history / "stageA" / f"config_{i}", "A")
        job = selected["job"]
        stage_a[job["space"], job["weight"]] = {
            "index": i,
            "anchors": [selected[key] for key in OBJECTIVES],
        }
    if not stage_a_only:
        for i, (config, kernel) in enumerate(STAGE_B):
            summary, selected = inspect(history / "stageB" / f"job_{i}", "B")
            job = selected["job"]
            ref = stage_a[job["space"], job["weight"]]
            if (
                ref["index"] != config
                or job["kernel"] != kernel
                or summary["trials"] != 347
                or summary["sobol_trials"] != 256
                or job["route"] != "transformer_clue"
            ):
                raise ValueError(f"Stage B job {i} differs from the expanded plan")
    output.mkdir(parents=True, exist_ok=False)
    for name, rows in [
        ("selected_scores.csv", result),
        ("trial_coverage.csv", coverage),
    ]:
        with (output / name).open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    historical_dirs = {
        name: sorted(x.name for x in (history / name).iterdir())
        for name in ("stageA_merge", "final")
        if (history / name).is_dir()
    }
    (output / "SUMMARY.json").write_text(
        json.dumps(
            dict(
                status="ok",
                stage_b_verified=not stage_a_only,
                files=files,
                historical_directories=historical_dirs,
            ),
            indent=2,
        )
        + "\n"
    )


def edge_retention(row):
    import math

    params, dc = json.loads(row["kernel_params"]), float(row["dc"])
    if row["kernel"] == "flat":
        return 1.0
    if row["kernel"] == "gaus":
        return math.exp(-0.5 * (dc / params[0]) ** 2)
    return math.exp(-dc * params[0])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("history", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--stage-a-only", action="store_true")
    args = parser.parse_args()
    audit(args.history, args.output, args.stage_a_only)

"""Compare completed schedule branches on identical validation events; never submit jobs."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from io_utils import sha256, write_json


def read_json(path):
    return json.loads(path.read_text())


def event_rows(summary):
    with (summary / "val_transformer_events.csv").open(newline="") as stream:
        return list(csv.DictReader(stream))


def paired_intervals(left, right, reps=2000):
    keys = (
        "run",
        "luminosityBlock",
        "event",
        "file",
        "line_index",
        "original_lcs",
        "selected_lcs",
        "labelled_lcs",
        "truth_showers",
    )

    def identity(row):
        return tuple(row[k] for k in keys)

    left, right = sorted(left, key=identity), sorted(right, key=identity)
    if [identity(r) for r in left] != [identity(r) for r in right] or len(
        {identity(r) for r in left}
    ) != len(left):
        raise ValueError(
            "Paired validation event identities or retained LC populations differ"
        )
    if not left:
        raise ValueError("No paired validation events")
    fields = {
        "mean_event_ari": ("ari", None),
        "matching_efficiency": ("matched_showers", "truth_showers"),
        "matching_purity": ("matched_showers", "reco_labelled"),
    }
    result = {}
    for metric, (numerator, denominator) in fields.items():

        def arrays(rows):
            n = np.array(
                [float(r[numerator]) if r[numerator] else np.nan for r in rows]
            )
            d = (
                np.isfinite(n).astype(float)
                if denominator is None
                else np.array([float(r[denominator]) for r in rows])
            )
            return np.nan_to_num(n), d

        a, ad = arrays(left)
        b, bd = arrays(right)
        rng = np.random.default_rng(42)
        deltas = []
        for start in range(0, reps, 100):
            draw = rng.integers(len(left), size=(min(100, reps - start), len(left)))
            da, db = ad[draw].sum(axis=1), bd[draw].sum(axis=1)
            valid = (da > 0) & (db > 0)
            deltas.extend(
                (
                    b[draw].sum(axis=1)[valid] / db[valid]
                    - a[draw].sum(axis=1)[valid] / da[valid]
                ).tolist()
            )
        if not deltas:
            raise ValueError(f"Undefined bootstrap denominators for {metric}")
        result[metric] = np.quantile(deltas, [0.025, 0.975]).tolist()
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cohort", type=Path)
    parser.add_argument(
        "--plan",
        type=Path,
        default=Path(__file__).resolve().parents[1]
        / "configs/transformer_study_plan.json",
    )
    args = parser.parse_args(argv)
    plan = read_json(args.plan)
    control = read_json(args.cohort / "control/PASS.json")
    if not control["replay_passed"] or control["plan_sha256"] != sha256(args.plan):
        raise ValueError("Control is not valid for this study plan")
    baseline_dir = args.cohort / "audit/best"
    baseline = read_json(baseline_dir / "summary.json")
    comparisons = []
    for label in ("hold1e4", "hold3e5"):
        receipt = read_json(args.cohort / label / "PASS.json")
        for key in ("source_run", "manifest_sha256", "plan_sha256", "runner_sha256"):
            if receipt[key] != control[key]:
                raise ValueError(f"Branch provenance differs: {label}: {key}")
        candidate_dir = args.cohort / label / "evaluation/best"
        candidate = read_json(candidate_dir / "summary.json")
        if (
            candidate["manifest_sha256"] != baseline["manifest_sha256"]
            or candidate["pair_seed"] != baseline["pair_seed"]
        ):
            raise ValueError("Evaluation provenance differs")
        delta = {
            k: candidate["metrics"][k] - baseline["metrics"][k]
            for k in (
                "mean_event_ari",
                "matching_efficiency",
                "matching_purity",
                "cosine_roc_auc",
            )
        }
        worthwhile = (
            delta["mean_event_ari"] >= plan["minimum_ari_gain"]
            and delta["matching_efficiency"] >= 0
        ) or (
            delta["matching_efficiency"] >= plan["minimum_efficiency_gain"]
            and delta["mean_event_ari"] >= 0
        )
        worthwhile = (
            worthwhile and delta["matching_purity"] >= -plan["maximum_purity_loss"]
        )
        comparisons.append(
            {
                "run": label,
                "metrics": candidate["metrics"],
                "delta": delta,
                "paired_event_95_intervals": paired_intervals(
                    event_rows(baseline_dir), event_rows(candidate_dir)
                ),
                "passes_practical_screen": worthwhile,
                "extension_parent": str(
                    (args.cohort / label / "transformer/epoch_090.pt").resolve()
                ),
            }
        )
    passing = [r for r in comparisons if r["passes_practical_screen"]]
    chosen = (
        max(
            passing,
            key=lambda r: (
                r["delta"]["mean_event_ari"],
                r["delta"]["matching_efficiency"],
            ),
        )
        if passing
        else None
    )
    report = {
        "baseline": baseline,
        "comparisons": comparisons,
        "suggested_extension_parent": chosen["extension_parent"] if chosen else None,
        "test_records_opened": False,
        "interpretation": "Exploratory validation screening of fixed checkpoints. Event intervals exclude training-seed and selection uncertainty; seed confirmation is required. No job is submitted.",
    }
    write_json(args.cohort / "comparison.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

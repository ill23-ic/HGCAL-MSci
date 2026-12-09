"""Validate complete exports and index four model families for a future V3 notebook."""

import argparse
import json
from pathlib import Path

from clue_comparison_runs import reference
from io_utils import sha256, write_csv, write_json


def inspect_run(path, digest, entries):
    run = json.loads((path / "RUN.json").read_text())
    if run["status"] != "complete" or run["reference_manifest_sha256"] != digest:
        raise ValueError("Run incomplete, pilot-only, or different cohort")
    for name, digest_expected in run.get("artifacts", {}).items():
        if sha256(path / name) != digest_expected:
            raise ValueError("Companion artifact changed")
    exports = {}
    for name in run["routes"]:
        export_path = path / name / "EXPORT.json"
        value = json.loads(export_path.read_text())
        if [f["entry"] for f in value["files"]] != entries:
            raise ValueError(
                "Export populations, original LC selections, or order differ"
            )
        for item in value["files"]:
            if sha256(path / name / item["file"]) != item["sha256"]:
                raise ValueError("Export shard changed")
        exports[name] = dict(
            path=str(export_path.resolve()),
            sha256=sha256(export_path),
            metrics=value["metrics"],
        )
    return dict(
        path=str((path / "RUN.json").resolve()),
        sha256=sha256(path / "RUN.json"),
        exports=exports,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source-run", "pure-run", "matched-run", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--recipe-run", type=Path)
    args = parser.parse_args()
    source, config, manifest, digest = reference(args.source_run, check_runtime=False)
    pure = inspect_run(args.pure_run, digest, manifest["events"]["val"])
    matched = inspect_run(args.matched_run, digest, manifest["events"]["val"])
    if (
        "pure_clue" not in pure["exports"]
        or "max_geo_matched" not in matched["exports"]
    ):
        raise ValueError("Missing required primary routes")
    archived = json.loads((source / "evaluation/summary.json").read_text())
    if archived["manifest_sha256"] != digest:
        raise ValueError("Archived evaluation cohort differs")
    original = {r["model"]: r for r in archived["metrics"] if r["split"] == "val"}
    for name in ("transformer", "edgeconv"):
        if original[name]["events"] != len(manifest["events"]["val"]):
            raise ValueError("Original result population differs")
    primary = [
        dict(model=k, readout="cosine_average_linkage", metrics=original[k])
        for k in ("transformer", "edgeconv")
    ]
    primary.extend(
        [
            dict(
                model="pure_clue",
                readout="CLUEstering",
                metrics=pure["exports"]["pure_clue"]["metrics"],
            ),
            dict(
                model="max_geo_matched",
                readout="CLUEstering_unit_sphere",
                metrics=matched["exports"]["max_geo_matched"]["metrics"],
            ),
        ]
    )
    recipe = (
        inspect_run(args.recipe_run, digest, manifest["events"]["val"])
        if args.recipe_run
        else None
    )
    if recipe is not None and "max_geo_recipe" not in recipe["exports"]:
        raise ValueError("Missing recipe route")
    args.output.mkdir(parents=True, exist_ok=False)
    metrics = [
        "events",
        "mean_event_ari",
        "pair_precision",
        "pair_recall",
        "matching_efficiency",
        "matching_purity",
        "reco_truth_ratio",
        "cosine_roc_auc",
    ]
    write_csv(
        args.output / "four_families.csv",
        [
            dict(
                model=r["model"],
                readout=r["readout"],
                **{k: r["metrics"].get(k) for k in metrics},
            )
            for r in primary
        ],
    )
    write_json(
        args.output / "V3_INDEX.json",
        dict(
            schema=1,
            reference_manifest_sha256=digest,
            reference_summary=dict(
                path=str((source / "evaluation/summary.json").resolve()),
                sha256=sha256(source / "evaluation/summary.json"),
            ),
            primary=primary,
            pure=pure,
            matched=matched,
            recipe_supplement=recipe,
            scope="development validation; four model families, mixed main readouts; common-CLUE controls separate",
            notebook="Index/payload only; original V2 unchanged; no scientific V3 notebook executed",
        ),
    )


if __name__ == "__main__":
    main()

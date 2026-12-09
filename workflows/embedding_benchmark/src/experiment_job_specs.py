"""Write explicit job specifications, or execute one inside a GPU allocation.

Planning never submits jobs. All paths in job specifications are absolute.
"""

import argparse
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from io_utils import sha256, write_json


def recipes(group):
    baseline = [
        "--epochs",
        "100",
        "--lc-cap",
        "1028",
        "--train-seed",
        "42",
        "--selection-seed",
        "42",
        "--evaluation-seed",
        "42",
    ]
    if group == "dimensions":
        return [
            (f"dim{d}", baseline + ["--embedding-dim", str(d)])
            for d in (2, 3, 4, 8, 16, 32)
        ]
    if group == "depth":
        return [(f"depth{d}", baseline + ["--layers", str(d)]) for d in (2, 3, 4, 6)]
    if group == "seeds":
        return [
            (
                f"uncapped_seed{s}",
                [
                    "--epochs",
                    "100",
                    "--lc-cap",
                    "0",
                    "--train-seed",
                    str(s),
                    "--selection-seed",
                    "42",
                    "--evaluation-seed",
                    "42",
                ],
            )
            for s in (42, 43, 44)
        ]
    if group == "factorial":
        return [
            ("cap1028_epoch100", baseline + ["--models", "transformer", "edgeconv"]),
            (
                "uncapped_epoch60",
                [
                    "--epochs",
                    "60",
                    "--lc-cap",
                    "0",
                    "--models",
                    "transformer",
                    "edgeconv",
                ],
            ),
        ]
    if group == "factorial-controlled":
        return [
            (
                f"cap{cap}_epoch{epochs}",
                [
                    "--epochs",
                    str(epochs),
                    "--lc-cap",
                    str(cap),
                    "--models",
                    "transformer",
                    "edgeconv",
                ],
            )
            for cap in (1028, 0)
            for epochs in (60, 100)
        ]
    if group in ("loss-pilot", "loss-final"):
        common = baseline + (["--lc-cap", "0"] if group == "loss-final" else [])
        variants = [
            ("supcon", ["--loss", "supcon"]),
            ("native_unweighted", ["--loss", "discriminative"]),
            (
                "sphere_unweighted",
                [
                    "--loss",
                    "sphere_discriminative",
                    "--delta-v",
                    ".1",
                    "--delta-d",
                    ".4",
                    "--reg-weight",
                    "0",
                ],
            ),
            (
                "native_energy_ablation",
                ["--loss", "discriminative", "--energy-weighted"],
            ),
        ]
        seeds = (42, 43, 44) if group == "loss-final" else (42,)
        return [
            (f"{name}_seed{seed}", common + options + ["--train-seed", str(seed)])
            for name, options in variants
            for seed in seeds
        ]
    if group == "loss-tuning":
        return [
            (f"supcon_tau{t}", baseline + ["--temperature", str(t)])
            for t in (0.05, 0.1, 0.2)
        ] + [
            ("native_default", baseline + ["--loss", "discriminative"]),
            (
                "native_tighter",
                baseline
                + ["--loss", "discriminative", "--delta-v", ".25", "--delta-d", "1."],
            ),
            (
                "native_reglow",
                baseline + ["--loss", "discriminative", "--reg-weight", ".0001"],
            ),
        ]
    if group == "depth-lr":
        return [
            (f"depth6_lr{lr}", baseline + ["--layers", "6", "--lr", str(lr)])
            for lr in (1e-4, 3e-4, 1e-3)
        ]
    if group == "optional-cap2048":
        return [
            (
                "cap2048",
                baseline + ["--lc-cap", "2048", "--models", "transformer", "edgeconv"],
            )
        ]
    if group == "geometry":
        return [
            ("geometry_control", baseline),
            ("geometry_xyz", baseline + ["--geometry-bias"]),
        ]
    if group == "geometry-simple":
        return [
            (f"geometry_{kind}", baseline + ["--geometry-kind", kind])
            for kind in ("none", "angular", "angular_z", "xyz")
        ]
    if group == "convergence":
        common = [
            "--epochs",
            "150",
            "--lc-cap",
            "0",
            "--train-seed",
            "42",
            "--selection-seed",
            "42",
            "--evaluation-seed",
            "42",
            "--warmup",
            ".05",
        ]
        return [
            (f"uncapped_{schedule}150", common + ["--schedule", schedule])
            for schedule in ("cosine", "plateau")
        ]
    raise ValueError(group)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    plan = sub.add_parser("plan")
    plan.add_argument(
        "--group",
        choices=[
            "dimensions",
            "depth",
            "seeds",
            "factorial",
            "geometry",
            "readout",
            "convergence",
            "geometry-simple",
            "factorial-controlled",
            "loss-pilot",
            "loss-tuning",
            "loss-final",
            "depth-lr",
            "optional-cap2048",
        ],
        required=True,
    )
    plan.add_argument("--source-run", type=Path, required=True)
    plan.add_argument("--data-dir", type=Path, required=True)
    plan.add_argument("--output-root", type=Path, required=True)
    plan.add_argument("--spec-dir", type=Path, required=True)
    run = sub.add_parser("execute")
    run.add_argument("spec", type=Path)
    args = p.parse_args(argv)
    if args.action == "execute":
        spec = json.loads(args.spec.read_text())
        if spec.get("schema") != 1 or not all(
            isinstance(v, str) for v in spec.get("argv", [])
        ):
            p.error("Invalid job specification")
        # argv list, never shell code. next_experiments refuses existing output paths.
        record = {
            "spec": str(args.spec.resolve()),
            "spec_sha256": sha256(args.spec),
            "pbs_id": os.environ.get("PBS_JOBID"),
            "status": "running",
            "started_utc": datetime.now(timezone.utc).isoformat(),
        }
        record_path = Path(
            str(args.spec) + f".execution-{os.environ.get('PBS_JOBID', 'local')}.json"
        )
        write_json(record_path, record)
        try:
            process = subprocess.run(
                [
                    sys.executable,
                    "-u",
                    str(Path(__file__).with_name("next_experiments.py")),
                    *spec["argv"],
                ]
            )
            record.update(
                status="completed" if process.returncode == 0 else "failed",
                exit_code=process.returncode,
            )
        finally:
            record["ended_utc"] = datetime.now(timezone.utc).isoformat()
            if record["status"] == "running":
                record["status"] = "launcher_error"
            write_json(record_path, record)
        if process.returncode:
            raise SystemExit(process.returncode)
        return
    source, data, output = (
        v.resolve() for v in (args.source_run, args.data_dir, args.output_root)
    )
    if not (source / "manifest.json.gz").is_file() or not data.is_dir():
        p.error("Source manifest and data directory must exist")
    args.spec_dir.mkdir(parents=True, exist_ok=False)
    if args.group == "readout":
        source_config = json.loads((source / "config.json").read_text())
        kinds = [
            kind
            for kind in ("transformer", "edgeconv")
            if kind in source_config["models"]
        ]
        if not kinds:
            p.error("Source configuration has no supported model")
        jobs = [
            (
                "readout_pilot",
                [
                    "readout",
                    "--source-run",
                    str(source),
                    "--events",
                    "128",
                    "--models",
                    *kinds,
                ],
            )
        ]
    else:
        jobs = [
            (name, ["train", "--reference-run", str(source), *options])
            for name, options in recipes(args.group)
        ]
    for name, options in jobs:
        path = args.spec_dir / f"{name}.json"
        write_json(
            path,
            {
                "schema": 1,
                "name": name,
                "argv": options
                + ["--data-dir", str(data), "--output", str(output / name)],
            },
        )
        print(path.resolve())
    print("Review each JSON; submit individual jobs with submit_experiment_spec.sh.")


if __name__ == "__main__":
    main()

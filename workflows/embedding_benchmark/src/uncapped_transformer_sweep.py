"""Prepare the 27 November uncapped Transformer study and submit bounded lanes.

Default actions plan/preview only. --submit is the user's explicit terminal
action. A GPU pilot gates training; one run per GPU, with at most --lanes jobs
from this invocation running concurrently (other account jobs are separate).
"""

import argparse
import json
import os
import re
import subprocess
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path

from io_utils import read_manifest, sha256, write_csv, write_json

ROOT = Path(__file__).resolve().parents[1]
REFERENCE_DIGEST = "bfa7a8e3554d45ef24fe7f7b5570c5e9a462aa89b2d7098e06f2755933a0b29b"
# name, epochs, dimension, blocks, walltime, scientific reason
RUNS = [
    (
        "u100_d3_b3",
        100,
        3,
        3,
        "06:00:00",
        "Fresh shared control and enriched latent-space reference",
    ),
    (
        "u60_d3_b3",
        60,
        3,
        3,
        "04:00:00",
        "Short-horizon cosine recipe; independent fresh training",
    ),
    (
        "u150_d3_b3",
        150,
        3,
        3,
        "08:00:00",
        "Long-horizon cosine recipe; tests benefit of larger budget",
    ),
    (
        "u100_d4_b3",
        100,
        4,
        3,
        "06:00:00",
        "Small increase in angular embedding capacity",
    ),
    (
        "u100_d8_b3",
        100,
        8,
        3,
        "06:00:00",
        "Moderate capacity screen against shared 3D control",
    ),
    (
        "u100_d3_b2",
        100,
        3,
        2,
        "05:00:00",
        "Cheaper shallower model and speed/quality comparison",
    ),
    (
        "u100_d3_b4",
        100,
        3,
        4,
        "08:00:00",
        "First depth increase; inspect optimization diagnostics",
    ),
    (
        "u100_d2_b3",
        100,
        2,
        3,
        "06:00:00",
        "Strong angular bottleneck and compact display",
    ),
    (
        "u100_d16_b3",
        100,
        16,
        3,
        "06:00:00",
        "Higher-dimensional capacity; follow 4D/8D evidence",
    ),
    (
        "u100_d3_b5",
        100,
        3,
        5,
        "10:00:00",
        "New requested depth; higher cost and optimization risk",
    ),
    (
        "u100_d32_b3",
        100,
        32,
        3,
        "06:00:00",
        "Upper dimension endpoint; lower immediate information value",
    ),
    (
        "u100_d3_b6",
        100,
        3,
        6,
        "12:00:00",
        "Largest depth; profile before allocating full run",
    ),
]
PRESETS = {
    "core": [v[0] for v in RUNS[:3]],
    "recommended": [v[0] for v in RUNS[:7]],
    "all": [v[0] for v in RUNS],
}


def plan(args):
    source, data, output = (
        args.source_run.resolve(),
        args.data_dir.resolve(),
        args.output_root.resolve(),
    )
    if not data.is_dir():
        raise ValueError("Missing data directory")
    manifest_path = source / "manifest.json.gz"
    if sha256(manifest_path) != REFERENCE_DIGEST:
        raise ValueError("Reference manifest differs from the archived hgu100 cohort")
    manifest = read_manifest(manifest_path)
    if any(
        manifest.get("scan_limits", {}).get(s) is not None for s in ("train", "val")
    ):
        raise ValueError("Reference must use the complete train/validation cohort")
    config = json.loads((source / "config.json").read_text())
    if config["lc_cap"] != 0:
        raise ValueError("Use the archived uncapped reference run")
    if output.exists():
        raise FileExistsError("Choose a NEW output root")
    output.mkdir(parents=True)
    specs = output / "specs"
    specs.mkdir()
    records = []
    for rank, (name, epochs, dim, blocks, walltime, reason) in enumerate(RUNS, 1):
        argv = [
            "train",
            "--data-dir",
            str(data),
            "--output",
            str(output / name),
            "--reference-run",
            str(source),
            "--models",
            "transformer",
            "--epochs",
            str(epochs),
            "--lc-cap",
            "0",
            "--embedding-dim",
            str(dim),
            "--layers",
            str(blocks),
            "--loss",
            "supcon",
            "--temperature",
            "0.1",
            "--schedule",
            "cosine",
            "--warmup",
            "0.05",
            "--batch-size",
            "8",
            "--microbatch-size",
            str(args.microbatch_size),
            "--lr",
            "0.0003",
            "--train-seed",
            "42",
            "--selection-seed",
            "42",
            "--evaluation-seed",
            "42",
            "--export-val-embeddings",
            "--diagnostic-events",
            str(args.diagnostic_events),
            "--diagnostic-epochs",
            "20",
            "60",
            "100",
            "150",
        ]
        spec = specs / f"{name}.json"
        write_json(spec, dict(schema=1, name=name, argv=argv))
        records.append(
            dict(
                rank=rank,
                name=name,
                epochs=epochs,
                dimension=dim,
                blocks=blocks,
                lc_cap=0,
                dropout=0,
                loss="supcon",
                microbatch=args.microbatch_size,
                forecast_hours=round((166.19 / 60) * (epochs / 100) * (blocks / 3), 2),
                walltime=walltime,
                spec=str(spec),
                spec_sha256=sha256(spec),
                reason=reason,
            )
        )
    result = dict(
        schema=1,
        created_utc=datetime.now(timezone.utc).isoformat(),
        code=str(ROOT),
        source_run=str(source),
        reference_manifest_sha256=REFERENCE_DIGEST,
        data_dir=str(data),
        output_root=str(output),
        microbatch=args.microbatch_size,
        release_checksums_sha256=sha256(ROOT / "SHA256SUMS")
        if (ROOT / "SHA256SUMS").exists()
        else None,
        pilot_output=str(output / "resource_pilot"),
        runs=records,
        presets=PRESETS,
        note="Prepared only; no scheduler check, data payload validation or submission yet",
    )
    write_json(output / "PLAN.json", result)
    write_csv(output / "RUNS.csv", records)
    print(output / "PLAN.json")
    for row in records:
        print(f"{row['rank']:2d} {row['name']:16} {row['walltime']}  {row['reason']}")


def load_plan(path):
    result = json.loads(path.read_text())
    if result["code"] != str(ROOT):
        raise ValueError("Plan belongs to a different code directory")
    if result["release_checksums_sha256"] is not None:
        if sha256(ROOT / "SHA256SUMS") != result["release_checksums_sha256"]:
            raise ValueError("Release checksum index changed after planning")
        subprocess.run(
            ["sha256sum", "--quiet", "-c", "SHA256SUMS"], cwd=ROOT, check=True
        )
    for row in result["runs"]:
        if sha256(Path(row["spec"])) != row["spec_sha256"]:
            raise ValueError("Job specification changed; create a new plan")
    return result


def pilot(args):
    from profile_training_resources import main as profile

    result = load_plan(args.plan.resolve())
    output = args.output.resolve() if args.output else Path(result["pilot_output"])
    output.mkdir(exist_ok=False)
    profiles = []
    # Largest depth and largest dimension; exact requested microbatch for all runs.
    for name in ("u100_d3_b6", "u100_d32_b3"):
        row = next(v for v in result["runs"] if v["name"] == name)
        target = output / name
        profile(
            [
                "--spec",
                row["spec"],
                "--output",
                str(target),
                "--microbatches",
                str(result["microbatch"]),
            ]
        )
        report = json.loads((target / "PROFILE.json").read_text())
        for measurement in report["results"]:
            if measurement["status"] != "fit_one_update":
                raise RuntimeError(
                    "Requested common microbatch did not fit; create a new plan with a smaller value"
                )
            # Leave room for allocator variation. This is a pilot, not a guarantee.
            import torch

            capacity = torch.cuda.get_device_properties(0).total_memory
            if measurement["peak_reserved_bytes"] > 0.90 * capacity:
                raise RuntimeError(
                    "Pilot has less than 10% reserved-VRAM headroom; use a smaller common microbatch"
                )
        profiles.append(
            {"name": name, "profile_sha256": sha256(target / "PROFILE.json")}
        )
    write_json(
        output / "PASS.json",
        dict(
            plan_sha256=sha256(args.plan),
            profiles=profiles,
            scope="Two largest architecture endpoints, one update each; runtime and whole-run fit remain estimates",
        ),
    )


def submit(args):
    result = load_plan(args.plan.resolve())
    names = result["presets"][args.preset] if args.preset else args.names
    lookup = {v["name"]: v for v in result["runs"]}
    if (
        not names
        or len(set(names)) != len(names)
        or any(n not in lookup for n in names)
    ):
        raise ValueError("Select unique existing run names")
    if not args.submit:
        print(
            f"PREVIEW: GPU pilot (00:30:00), then {len(names)} one-GPU runs in {args.lanes} bounded lanes"
        )
        for name in names:
            print(
                f"{name:16} {lookup[name]['walltime']} 1 L40S / 4 CPUs / 32 GB host RAM"
            )
        print(
            "Add --submit to submit exactly this selection. Queue waiting is additional."
        )
        return
    # Check everything before reserving or submitting anything.
    interpreter = os.environ.get(
        "HGCAL_PYTHON",
        "/rds/general/user/ill23/home/HGCAL/HGCAL-MSci/local/venv/bin/python",
    )
    if not Path(interpreter).is_file() or not os.access(interpreter, os.X_OK):
        raise ValueError("HGCAL_PYTHON is not an executable file")
    variables = "HGCAL_TONIGHT_PLAN,HGCAL_PYTHON,HGCAL_PILOT_OUTPUT"
    env = dict(
        os.environ,
        HGCAL_TONIGHT_PLAN=str(args.plan.resolve()),
        HGCAL_PYTHON=interpreter,
    )
    if env.get("HGCAL_MODULE"):
        variables += ",HGCAL_MODULE"
    if "," in str(args.plan.resolve()) or "\n" in str(args.plan):
        raise ValueError("Plan path cannot contain a comma or newline")
    for name in names:
        if (
            Path(lookup[name]["spec"] + ".submitted").exists()
            or (Path(result["output_root"]) / name).exists()
        ):
            raise ValueError(
                f"{name} already reserved or started; choose only unsubmitted names"
            )
    qsub = env.get("HGCAL_QSUB", "/opt/pbs/bin/qsub")
    # Fresh invocation gets a new pilot and reservation. Dependencies are never
    # satisfied by an old pilot from another plan/microbatch.
    identity = (
        datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        + "-"
        + uuid.uuid4().hex[:6]
    )
    reservation = Path(result["output_root"]) / f"submission-{identity}"
    reservation.mkdir(exist_ok=False)
    env["HGCAL_PILOT_OUTPUT"] = str(
        Path(result["output_root"]) / f"resource_pilot-{identity}"
    )
    write_json(
        reservation / "REQUEST.json",
        dict(
            plan_sha256=sha256(args.plan),
            names=names,
            lanes=args.lanes,
            pilot_output=env["HGCAL_PILOT_OUTPUT"],
            status="submission_requested",
        ),
    )
    print(f"Submission records: {reservation}", flush=True)

    def record_job(name, jobid, command):
        write_json(
            reservation / f"{name}.json",
            dict(
                name=name,
                pbs_id=jobid,
                command=command,
                plan_sha256=sha256(args.plan),
                utc=datetime.now(timezone.utc).isoformat(),
                status="submitted",
            ),
        )

    command = [
        qsub,
        "-v",
        variables,
        str(ROOT / "scripts/hpc/profile_uncapped_sweep.pbs"),
    ]
    process = subprocess.run(
        command, cwd=ROOT, env=env, text=True, capture_output=True, check=True
    )
    pilot_id = process.stdout.strip()
    if not re.fullmatch(r"[0-9]+\.[A-Za-z0-9_.-]+", pilot_id):
        raise RuntimeError(
            f"Unexpected qsub output; inspect reservation and scheduler: {process.stdout!r}"
        )
    record_job("pilot", pilot_id, command)
    print(f"pilot {pilot_id}", flush=True)
    tails = [None] * args.lanes
    loads = [0.0] * args.lanes
    for index, name in enumerate(names):
        row = lookup[name]
        lane = min(range(args.lanes), key=lambda i: (loads[i], i))
        dependency = f"afterok:{pilot_id}"
        if tails[lane]:
            dependency += f",afterany:{tails[lane]}"
        jobenv = dict(
            env,
            HGCAL_WALLTIME=row["walltime"],
            HGCAL_GPU_TYPE="L40S",
            HGCAL_DEPENDENCY=dependency,
        )
        command = [
            "bash",
            str(ROOT / "scripts/hpc/submit_experiment_spec.sh"),
            row["spec"],
            "--submit",
        ]
        process = subprocess.run(
            command, cwd=ROOT, env=jobenv, text=True, capture_output=True, check=True
        )
        match = re.search(r"^Submitted (\S+)$", process.stdout, re.M)
        if not match:
            raise RuntimeError(
                "Submission receipt missing; inspect reservations before retrying"
            )
        tails[lane] = match[1]
        loads[lane] += row["forecast_hours"]
        record_job(name, match[1], command)
        print(
            f"{name} {match[1]} lane={lane + 1} walltime={row['walltime']}", flush=True
        )
    print(
        f'Receipts: {reservation}; use qstat -u "$USER". If pilot fails, inspect/delete its held dependants before retrying.'
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    p = sub.add_parser("plan")
    p.add_argument("--source-run", type=Path, required=True)
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--output-root", type=Path, required=True)
    p.add_argument("--microbatch-size", type=int, choices=[1, 2, 4, 8], default=8)
    p.add_argument("--diagnostic-events", type=int, default=24)
    p = sub.add_parser("pilot")
    p.add_argument("--plan", type=Path, required=True)
    p.add_argument("--output", type=Path)
    p = sub.add_parser("submit")
    p.add_argument("--plan", type=Path, required=True)
    choice = p.add_mutually_exclusive_group(required=True)
    choice.add_argument("--preset", choices=list(PRESETS))
    choice.add_argument("--names", nargs="+")
    p.add_argument("--lanes", type=int, choices=[1, 2, 3, 4], default=2)
    p.add_argument("--submit", action="store_true")
    args = parser.parse_args(argv)
    if args.action == "plan" and args.diagnostic_events < 1:
        parser.error("Tonight study requires at least one diagnostic event")
    try:
        {"plan": plan, "pilot": pilot, "submit": submit}[args.action](args)
    except subprocess.CalledProcessError as exc:
        if exc.stderr:
            print(exc.stderr, file=sys.stderr)
        raise SystemExit(
            "Command failed; preserve and inspect submission records / qstat before retrying."
        ) from exc


if __name__ == "__main__":
    main()

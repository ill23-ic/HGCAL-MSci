"""Read-only, standard-library inventory of this chat's named HPC runs.

Run via SSH stdin. Reads small status/config/CSV files and filesystem metadata;
never imports Torch, loads checkpoints/NPZ, hashes bulk payloads or mutates PBS.
"""

import csv
import hashlib
import json
import os
import socket
import subprocess
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

BASE = Path.home() / "HGCAL"
RESULTS = BASE / "attention_edgeconv_benchmark/results"
CORE = RESULTS / "core-20261127T071826Z"
FAMILY = RESULTS / "four-family-20261128a"
OLD = RESULTS / "four-family-20261127a"
CORE_JOBS = [
    ("u100_d3_b3", 39537),
    ("u60_d3_b3", 39538),
    ("u150_d3_b3", 39539),
    ("u100_d4_b3", 48525),
    ("u100_d8_b3", 48526),
    ("u100_d3_b2", 48527),
    ("u100_d3_b4", 48528),
    ("u100_d2_b3", 48529),
    ("u100_d16_b3", 48530),
    ("u100_d3_b5", 48531),
    ("u100_d32_b3", 48532),
    ("u100_d3_b6", 48533),
]


def read_small(path):
    if not path.is_file():
        return {"missing": True}
    if path.stat().st_size > 4_000_000:
        return {"too_large_for_status_read": True, "bytes": path.stat().st_size}
    data = path.read_bytes()
    value = {"sha256": hashlib.sha256(data).hexdigest()}
    if path.suffix == ".json":
        value["content"] = json.loads(data)
    else:
        value["text"] = data.decode(errors="replace")
    return value


def inspect(path, job, log=None):
    info = {"path": str(path), "pbs_id": str(job) + ".pbs-8", "exists": path.is_dir()}
    if not path.is_dir():
        return info
    counts = Counter()
    size = 0
    errors = []
    for parent, dirs, names in os.walk(path, followlinks=False):
        dirs[:] = [d for d in dirs if not (Path(parent) / d).is_symlink()]
        for name in names:
            p = Path(parent) / name
            if p.is_symlink():
                counts["symlinks_not_followed"] += 1
                continue
            try:
                size += p.stat().st_size
                counts[p.suffix or "(no suffix)"] += 1
            except OSError as exc:
                errors.append(str(exc))
    info.update(
        files_by_suffix=dict(counts), total_file_bytes=size, metadata_errors=errors
    )
    for name in (
        "PASS.json",
        "RUN.json",
        "PILOT.json",
        "comparison.csv",
        "BUILD_PASS.json",
    ):
        if (path / name).is_file():
            result = read_small(path / name)
            # RUN embeds historical configuration; retain useful status and identity.
            if name == "RUN.json" and "content" in result:
                result["content"] = {
                    k: v
                    for k, v in result["content"].items()
                    if k
                    in (
                        "status",
                        "command",
                        "variant",
                        "validation_events",
                        "routes",
                        "reference_run",
                        "reference_manifest_sha256",
                        "upstream_commit",
                        "checkpoint_sha256",
                        "model_spec",
                        "train",
                        "loss",
                        "features",
                        "sources",
                        "compatibility",
                    )
                }
            info[name] = result
    config = path / "config.json"
    if config.is_file():
        result = read_small(config)
        if "content" in result:
            result["content"] = {
                k: v
                for k, v in result["content"].items()
                if k
                in (
                    "models",
                    "train",
                    "objective",
                    "loss",
                    "lc_cap",
                    "source_sha256",
                    "versions",
                    "reference_manifest_sha256",
                    "evaluation",
                    "diagnostics",
                )
            }
        info["config.json"] = result
    info["curves"] = {}
    for model in ("transformer", "edgeconv", "max_geo_transformer"):
        curve = path / model / "loss_curve.csv"
        if curve.is_file():
            with curve.open(newline="") as f:
                rows = list(csv.DictReader(f))
            info["curves"][model] = {
                "recorded_epochs": len(rows),
                "last_rows": rows[-3:],
            }
    if log and log.is_file():
        # Bounded seek: avoid scanning a long training/compiler log.
        with log.open("rb") as f:
            f.seek(max(0, log.stat().st_size - 16000))
            tail = f.read().decode(errors="replace").splitlines()[-45:]
        info["log"] = {
            "path": str(log),
            "mtime_utc": datetime.fromtimestamp(
                log.stat().st_mtime, timezone.utc
            ).isoformat(),
            "last_lines": tail,
        }
    return info


def main():
    report = {
        "collected_utc": datetime.now(timezone.utc).isoformat(),
        "host": socket.gethostname(),
        "scope": "Named chat runs only; file counts/bytes are metadata, not integrity verification; no raw data/checkpoint/NPZ reads",
        "core_runs": {},
        "four_family_runs": {},
        "pilots": {},
        "root_contents": {},
    }
    build = (
        BASE / "builds/cluestering-2.14.0/build-48448.pbs-8-cpuonly-20261128T030852Z"
    )
    for root in (BASE, BASE / "experiment_code", CORE, FAMILY, OLD, build):
        report["root_contents"][str(root)] = (
            [
                dict(name=p.name, symlink=p.is_symlink(), directory=p.is_dir())
                for p in sorted(root.iterdir())
            ]
            if root.is_dir()
            else {"missing": True}
        )
    for name, job in CORE_JOBS:
        report["core_runs"][name] = inspect(
            CORE / name,
            job,
            CORE / "specs" / (name + ".json.job-" + str(job) + ".pbs-8.log"),
        )
    for name, stage, job in [
        ("pure-and-controls", "pure", 48497),
        ("max-matched", "matched", 48498),
        ("max-recipe", "recipe", 48499),
    ]:
        report["four_family_runs"][name] = inspect(
            FAMILY / name, job, FAMILY / (stage + "-" + str(job) + ".pbs-8.log")
        )
        if (
            not (FAMILY / name).is_dir()
            and (FAMILY / (stage + "-" + str(job) + ".pbs-8.log")).is_file()
        ):
            report["four_family_runs"][name]["missing_output_log_tail"] = (
                FAMILY / (stage + "-" + str(job) + ".pbs-8.log")
            ).read_text(errors="replace")[-5000:]
    for root in (CORE, FAMILY, OLD):
        if not root.is_dir():
            continue
        for p in sorted(root.iterdir()):
            if p.is_dir() and (
                p.name.startswith("resource_pilot") or p.name.startswith("pilot-")
            ):
                report["pilots"][str(p)] = {
                    n: read_small(p / n)
                    for n in ("PASS.json", "RUN.json", "PILOT.json")
                    if (p / n).is_file()
                }
                for profile in p.glob("*/PROFILE.json"):
                    report["pilots"][str(p)][str(profile.relative_to(p))] = read_small(
                        profile
                    )
    report["clue_build"] = {
        name: read_small(build / name)
        for name in (
            "BUILD_PASS.json",
            "BASE_RUNTIME.json",
            "SOURCE_SHA256SUMS",
            "WHEEL_SHA256SUMS",
        )
    }
    jobs = [
        39536,
        39537,
        39538,
        39539,
        44375,
        44376,
        44377,
        44378,
        48496,
        48497,
        48498,
        48499,
        *range(48524, 48534),
    ]
    try:
        history = subprocess.run(
            ["/opt/pbs/bin/qstat", "-xf", *[str(j) + ".pbs-8" for j in jobs]],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            universal_newlines=True,
            timeout=20,
        )
        # Never write Variable_List, which could contain credentials.
        wanted = (
            "Job Id:",
            "job_state =",
            "Exit_status =",
            "stime =",
            "obittime =",
            "resources_used.walltime =",
            "comment =",
        )
        report["pbs_history"] = {
            "returncode": history.returncode,
            "fields": [
                s.strip()
                for s in history.stdout.splitlines()
                if any(s.strip().startswith(k) for k in wanted)
            ],
            "stderr": history.stderr[:6000],
        }
    except (OSError, subprocess.TimeoutExpired) as exc:
        report["pbs_history"] = {
            "unavailable": str(exc),
            "note": "Filesystem evidence collected independently of PBS",
        }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

"""Profile uncapped events, then run the fixed 100-epoch paired reference.

Run in an allocated GPU job using run_uncapped100.pbs. Each candidate is profiled
in a fresh spawned process, so a CUDA OOM cannot contaminate the training process.
Pilot weights are discarded; the real run starts from seed 42 in a fresh process.
"""

import argparse
import gc
import json
import multiprocessing
import os
import shlex
import sys
import traceback
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from data import batch_indices, existing_directory, scan_dataset
from evaluate import EvalConfig, infer_events, tune_threshold
from io_utils import sha256, write_json
from models import ModelConfig
from train import TrainConfig, make_training_runs

EFFECTIVE_BATCH = 8
LONG_ARGS = (
    "--mode",
    "full",
    "--epochs",
    "100",
    "--lc-cap",
    "0",
    "--batch-size",
    "8",
    "--layers",
    "3",
    "--embedding-dim",
    "3",
    "--edgeconv-k",
    "24",
    "--temperature",
    "0.1",
    "--dropout",
    "0.1",
    "--lr",
    "0.0003",
    "--weight-decay",
    "0.01",
    "--warmup",
    "0.05",
    "--grad-clip",
    "1.0",
    "--seed",
    "42",
    "--milestone-every",
    "20",
    "--checkpoint-every",
    "1000",
)


def pilot_config(microbatch):
    return {
        "train": asdict(
            TrainConfig(
                epochs=100,
                batch_size=EFFECTIVE_BATCH,
                microbatch_size=microbatch,
                milestone_every=20,
            )
        ),
        "models": {
            kind: asdict(ModelConfig(kind)) for kind in ("transformer", "edgeconv")
        },
    }


def select_pilot_events(events):
    """Size stress tests plus fixed random samples; never opens the test split."""
    rng = np.random.default_rng(42)
    result = {}
    for split, count in (("train", 64), ("val", 32)):
        part = events[split]
        if not part or not any(event.has_positive for event in part):
            raise ValueError(f"Pilot needs labelled positive pairs in {split}")
        result[f"stress_{split}"] = sorted(
            part, key=lambda e: len(e.labels), reverse=True
        )[:EFFECTIVE_BATCH]
        if not any(event.has_positive for event in result[f"stress_{split}"]):
            result[f"stress_{split}"][-1] = next(e for e in part if e.has_positive)
        ids = rng.choice(len(part), size=min(count, len(part)), replace=False)
        result[f"typical_{split}"] = [part[i] for i in ids]
        # Ensure an unusually small fixture/sample still exercises backward.
        if not any(event.has_positive for event in result[f"typical_{split}"]):
            result[f"typical_{split}"][0] = next(e for e in part if e.has_positive)
    return result


def profile_candidate(samples, config, directory, device_name="cuda"):
    """Use the actual encoders, loss, AdamW update and inference/clustering code."""
    directory.mkdir(parents=True)
    device = torch.device(device_name)
    torch.set_num_threads(4 if device.type == "cuda" else 1)
    synchronize = (
        (lambda: torch.cuda.synchronize(device))
        if device.type == "cuda"
        else (lambda: None)
    )
    runs = make_training_runs(
        directory, config, "pilot-only-discarded", device, planned_steps=100000
    )
    stress = samples["stress_train"]
    # Populate BOTH models' AdamW states before recording peak memory.
    for run in runs.values():
        run.model.train()
        run.update_batch(stress)
    synchronize()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    for run in runs.values():
        run.model.train()
        run.update_batch(stress)
        run.validate(samples["stress_val"], lambda: None)
    synchronize()
    timings = {}
    for kind, run in runs.items():
        run.model.train()
        synchronize()
        start = perf_counter()
        for ids in batch_indices(
            np.arange(len(samples["typical_train"])), EFFECTIVE_BATCH
        ):
            run.update_batch([samples["typical_train"][i] for i in ids])
        synchronize()
        train_seconds = perf_counter() - start
        start = perf_counter()
        run.validate(samples["typical_val"], lambda: None)
        synchronize()
        timings[kind] = {
            "training_seconds_per_event": train_seconds / len(samples["typical_train"]),
            "validation_seconds_per_event": (perf_counter() - start)
            / len(samples["typical_val"]),
        }
    models = {kind: run.model.eval() for kind, run in runs.items()}
    # Exercise inference/clustering at the largest validation sizes as well.
    start = perf_counter()
    inferred = infer_events(
        models,
        samples["stress_val"],
        config["train"]["microbatch_size"],
        device,
        False,
        lambda: None,
    )
    for kind in models:
        tune_threshold(
            samples["stress_val"], inferred[kind], EvalConfig(), lambda: None
        )
    synchronize()
    stress_clustering_seconds = perf_counter() - start
    peak_fraction = None
    memory = {}
    if device.type == "cuda":
        free, total = torch.cuda.mem_get_info(device)
        reserved = torch.cuda.memory_reserved(device)
        non_allocator = max(0, total - free - reserved)
        peak_reserved = torch.cuda.max_memory_reserved(device)
        peak_used = peak_reserved + non_allocator
        peak_fraction = peak_used / total
        memory = {
            "gpu": torch.cuda.get_device_name(device),
            "total_bytes": total,
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
            "peak_reserved_bytes": peak_reserved,
            "estimated_non_allocator_bytes": non_allocator,
            "estimated_peak_device_used_bytes": peak_used,
        }
    return {
        "status": "ok",
        "microbatch_size": config["train"]["microbatch_size"],
        "effective_batch_size": EFFECTIVE_BATCH,
        "timings": timings,
        "stress_validation_inference_and_cutoff_seconds": stress_clustering_seconds,
        "peak_device_fraction": peak_fraction,
        "memory": memory,
    }


def profile_worker(samples, config, directory, report_path):
    try:
        result = profile_candidate(samples, config, directory)
    except Exception as error:
        is_oom = isinstance(error, torch.cuda.OutOfMemoryError) or (
            isinstance(error, RuntimeError) and "out of memory" in str(error).lower()
        )
        result = {
            "status": "oom" if is_oom else "error",
            "microbatch_size": config["train"]["microbatch_size"],
            "error": str(error),
            "traceback": traceback.format_exc(),
        }
    write_json(report_path, result)


def candidate_fits(result, fraction):
    return (
        result["status"] == "ok"
        and result.get("peak_device_fraction") is not None
        and result["peak_device_fraction"] <= fraction
    )


def long_command(data_dir, output_root, microbatch, cpu_threads):
    return [
        sys.executable,
        "-u",
        str(Path(__file__).with_name("benchmark.py")),
        "run",
        *LONG_ARGS,
        "--microbatch-size",
        str(microbatch),
        "--data-dir",
        str(data_dir),
        "--output-root",
        str(output_root),
        "--device",
        "cuda",
        "--cpu-threads",
        str(cpu_threads),
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True, type=existing_directory)
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--pilot-only", action="store_true")
    parser.add_argument("--max-memory-fraction", type=float, default=0.8)
    parser.add_argument("--candidate-timeout", type=int, default=600)
    parser.add_argument("--cpu-threads", type=int, default=4)
    args = parser.parse_args()
    if (
        not 0 < args.max_memory_fraction < 1
        or args.candidate_timeout < 1
        or args.cpu_threads < 1
    ):
        parser.error(
            "Memory fraction must be in (0,1); timeout and CPU threads must be positive"
        )
    if not torch.cuda.is_available():
        parser.error("The pilot must run on an allocated CUDA GPU")
    args.output_root = args.output_root.resolve()
    args.output_root.mkdir(parents=True, exist_ok=True)
    pilot_dir = args.output_root / "pilot"
    pilot_dir.mkdir(exist_ok=False)
    print(
        "PILOT: uncapped train/validation scan; test records are not opened", flush=True
    )
    events, manifest = scan_dataset(args.data_dir, 0, 42, {"train": None, "val": None})
    manifest_path = pilot_dir / "manifest.json.gz"
    write_json(manifest_path, manifest, compressed=True)
    counts = {split: len(part) for split, part in events.items()}
    largest = {
        split: max(len(event.labels) for event in part)
        for split, part in events.items()
    }
    samples = select_pilot_events(events)
    print(
        f"PILOT: events={counts}, largest LCs={largest}, effective batch=8", flush=True
    )
    del events, manifest
    gc.collect()
    attempts = []
    selected = None
    context = multiprocessing.get_context("spawn")
    for microbatch in (8, 4, 2, 1):
        print(f"PILOT: testing microbatch {microbatch} in a fresh process", flush=True)
        report_path = pilot_dir / f"microbatch_{microbatch}.json"
        process = context.Process(
            target=profile_worker,
            args=(
                samples,
                pilot_config(microbatch),
                pilot_dir / f"work_{microbatch}",
                report_path,
            ),
        )
        process.start()
        process.join(args.candidate_timeout)
        if process.is_alive():
            process.terminate()
            process.join(10)
            if process.is_alive():
                process.kill()
                process.join()
            raise RuntimeError(
                f"Pilot candidate {microbatch} exceeded {args.candidate_timeout}s; "
                "no long run launched. Inspect job.log or increase --candidate-timeout."
            )
        if process.exitcode != 0 or not report_path.is_file():
            raise RuntimeError(
                f"Pilot worker exited {process.exitcode}; no long run launched"
            )
        result = json.loads(report_path.read_text())
        attempts.append(result)
        if result["status"] == "error":
            raise RuntimeError(f"Pilot error (not an OOM): {result['traceback']}")
        if candidate_fits(result, args.max_memory_fraction):
            selected = result
            break
        print(
            f"PILOT: rejected microbatch {microbatch}: {result['status']}, "
            f"peak fraction={result.get('peak_device_fraction')}",
            flush=True,
        )
    report = {
        "status": "passed" if selected else "no_safe_batch",
        "lc_cap": 0,
        "effective_batch_size": EFFECTIVE_BATCH,
        "selected_microbatch_size": (selected["microbatch_size"] if selected else None),
        "max_memory_fraction": args.max_memory_fraction,
        "precision": "float32",
        "events": counts,
        "largest_lcs": largest,
        "manifest_sha256": sha256(manifest_path),
        "attempts": attempts,
        "pilot_weights_discarded": True,
        "test_records_opened": False,
        "sample_event_ids": {
            key: [list(e.event_id) for e in part] for key, part in samples.items()
        },
        "source_sha256": {
            name: sha256(Path(__file__).with_name(name))
            for name in (
                "uncapped100.py",
                "benchmark.py",
                "train.py",
                "models.py",
                "evaluate.py",
                "data.py",
                "metrics.py",
            )
        },
    }
    if selected:
        paired_epoch_seconds = sum(
            timing["training_seconds_per_event"] * counts["train"]
            + timing["validation_seconds_per_event"] * counts["val"]
            for timing in selected["timings"].values()
        )
        report["estimated_100_epoch_train_validation_hours"] = (
            paired_epoch_seconds * 100 / 3600
        )
        report["runtime_estimate_excludes"] = (
            "Final full validation/test clustering, checkpoint I/O, scan and pilot"
        )
    write_json(pilot_dir / "summary.json", report)
    if not selected:
        raise RuntimeError(
            "Even microbatch 1 did not fit the memory headroom criterion; no long run launched. "
            "Inspect pilot/summary.json; changing precision/implementation is a separate experiment."
        )
    write_json(
        pilot_dir / "PASS.json",
        {"pilot_only": True, "summary_sha256": sha256(pilot_dir / "summary.json")},
    )
    print(
        f"PILOT PASS: microbatch={selected['microbatch_size']}, effective batch=8, "
        f"estimated train+validation={report['estimated_100_epoch_train_validation_hours']:.2f} hours "
        "(excludes final clustering and I/O)",
        flush=True,
    )
    if args.pilot_only:
        return
    command = long_command(
        args.data_dir.resolve(),
        args.output_root,
        selected["microbatch_size"],
        args.cpu_threads,
    )
    write_json(
        args.output_root / "launch.json",
        {"argv": command, "pilot_summary_sha256": sha256(pilot_dir / "summary.json")},
    )
    print("Starting fresh 100-epoch paired run: " + shlex.join(command), flush=True)
    # Same allocation/GPU, fresh interpreter: no pilot weights, optimizer or CUDA cache retained.
    sys.stdout.flush()
    os.execv(command[0], command)


if __name__ == "__main__":
    main()

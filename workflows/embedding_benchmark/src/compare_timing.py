"""Recover historical training timings or benchmark saved encoders in eval mode."""

import argparse
import csv
import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from data import collate, scan_dataset
from evaluate import MODEL_KINDS, load_model
from io_utils import read_manifest, sha256, write_csv, write_json


def historical_timings(results_dir):
    summary, epochs = [], []
    for marker in sorted(results_dir.glob("*/full-*/PASS.json")):
        run = marker.parent
        config = json.loads((run / "config.json").read_text())
        done = json.loads(marker.read_text())
        for model in MODEL_KINDS:
            with (run / model / "loss_curve.csv").open() as stream:
                curve = list(csv.DictReader(stream))
            steps = sum(int(r["optimizer_steps_this_epoch"]) for r in curve)
            train = sum(float(r["train_seconds"]) for r in curve)
            val = sum(float(r["validation_seconds"]) for r in curve)
            record = {
                "job_id": run.parent.name,
                "run": run.name,
                "model": model,
                "gpu": config.get("gpu", "not recorded"),
                "epochs": len(curve),
                "lc_cap": config["lc_cap"],
                "blocks": config["models"][model]["layers"],
                "output_dim": config["models"][model]["output_dim"],
                "effective_batch": config["train"]["batch_size"],
                "microbatch": config["train"].get("microbatch_size")
                or config["train"]["batch_size"],
                "optimizer_updates": steps,
                "training_seconds": train,
                "validation_seconds": val,
                "mean_training_ms_per_update": 1000 * train / steps if steps else None,
                "mean_validation_ms_per_event": 1000
                * val
                / (len(curve) * done["events"]["val"]),
            }
            summary.append(record)
            for row in curve:
                n = int(row["optimizer_steps_this_epoch"])
                epochs.append(
                    {
                        "job_id": run.parent.name,
                        "run": run.name,
                        "model": model,
                        "epoch": int(row["epoch"]),
                        "optimizer_updates": n,
                        "training_ms_per_update": 1000 * float(row["train_seconds"]) / n
                        if n
                        else None,
                        "validation_seconds": float(row["validation_seconds"]),
                    }
                )
    return summary, epochs


@torch.inference_mode()
def benchmark_inference(
    run_dir, data_dir, device, batch_size=None, n_events=64, repeats=10, warmup=5
):
    """Fixed validation sample, resident inputs, no loss/backward/copies/clustering.

    CUDA events plus synchronization measure completed GPU work. CPU uses wall
    time. Models alternate order on identical batches to reduce ordering effects.
    """
    config = json.loads((run_dir / "config.json").read_text())
    manifest_path = run_dir / "manifest.json.gz"
    manifest = read_manifest(manifest_path)
    events, rebuilt = scan_dataset(
        data_dir,
        manifest["lc_cap"],
        manifest["selection_seed"],
        {"val": manifest["scan_limits"]["val"]},
    )
    if rebuilt["events"]["val"] != manifest["events"]["val"]:
        raise ValueError(
            "Validation data or selected LCs differ from the saved manifest"
        )
    part = events["val"]
    batch_size = (
        batch_size
        or config["train"].get("microbatch_size")
        or config["train"]["batch_size"]
    )
    ids = np.random.default_rng(42).choice(
        len(part), min(n_events, len(part)), replace=False
    )
    sample = [part[i] for i in ids]
    # Collate and transfer outside the timed region. Cache a bounded sample only.
    batches = []
    for start in range(0, len(sample), batch_size):
        batch = sample[start : start + batch_size]
        features, _, padding = collate(batch, device)
        batches.append((features, padding, batch))
    models, checkpoints = {}, {}
    for kind in MODEL_KINDS:
        models[kind], state = load_model(
            run_dir / kind / "best.pt", kind, sha256(manifest_path), config, device
        )
        checkpoints[kind] = state["epoch"]
    bf16 = config["train"].get("bf16", False) and device.type == "cuda"

    def forward(kind, features, padding):
        with torch.autocast(
            device_type=device.type, dtype=torch.bfloat16, enabled=bf16
        ):
            return models[kind](features, padding)

    for i in range(warmup):
        features, padding, _ = batches[i % len(batches)]
        for kind in MODEL_KINDS:
            forward(kind, features, padding)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    rows = []
    for repeat in range(repeats):
        for batch_index, (features, padding, batch) in enumerate(batches):
            order = (
                MODEL_KINDS if (repeat + batch_index) % 2 == 0 else MODEL_KINDS[::-1]
            )
            for kind in order:
                if device.type == "cuda":
                    begin, end = (
                        torch.cuda.Event(enable_timing=True),
                        torch.cuda.Event(enable_timing=True),
                    )
                    begin.record()
                    output = forward(kind, features, padding)
                    end.record()
                    end.synchronize()
                    ms = begin.elapsed_time(end)
                else:
                    start = perf_counter()
                    output = forward(kind, features, padding)
                    ms = (perf_counter() - start) * 1000
                del output
                rows.append(
                    {
                        "model": kind,
                        "repeat": repeat,
                        "batch_index": batch_index,
                        "events": len(batch),
                        "selected_lcs": sum(len(e.labels) for e in batch),
                        "max_event_lcs": max(len(e.labels) for e in batch),
                        "forward_ms": ms,
                    }
                )
    summary = []
    for kind in MODEL_KINDS:
        records = [r for r in rows if r["model"] == kind]
        times = np.array([r["forward_ms"] for r in records])
        summary.append(
            {
                "model": kind,
                "checkpoint_epoch": checkpoints[kind],
                "measured_batches": len(records),
                "mean_batch_ms": float(times.mean()),
                "median_batch_ms": float(np.median(times)),
                "p95_batch_ms": float(np.quantile(times, 0.95)),
                "amortized_ms_per_event": float(
                    times.sum() / sum(r["events"] for r in records)
                ),
            }
        )
    return {
        "kind": "encoder_forward_only_eval_mode",
        "device": str(device),
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "torch_version": str(torch.__version__),
        "precision": "bf16" if bf16 else "float32",
        "lc_cap": config["lc_cap"],
        "batch_size": batch_size,
        "sample_events": len(sample),
        "warmup_batches_per_model": warmup,
        "repeats": repeats,
        "sample_event_ids": [list(e.event_id) for e in sample],
        "excluded": "Loading, host-to-device transfer, loss, backward, optimizer, normalization and clustering",
        "summary": summary,
    }, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    hist = sub.add_parser("history")
    hist.add_argument("--results-dir", type=Path, default=Path("results"))
    hist.add_argument("--output-dir", type=Path, required=True)
    infer = sub.add_parser("inference")
    infer.add_argument("--run-dir", required=True, type=Path)
    infer.add_argument("--data-dir", required=True, type=Path)
    infer.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    infer.add_argument("--batch-size", type=int)
    infer.add_argument("--events", type=int, default=64)
    infer.add_argument("--repeats", type=int, default=10)
    infer.add_argument("--warmup", type=int, default=5)
    args = parser.parse_args()
    if args.command == "history":
        summary, epochs = historical_timings(args.results_dir)
        if not summary:
            parser.error("No completed full runs with timing curves found")
        args.output_dir.mkdir(parents=True, exist_ok=True)
        write_csv(args.output_dir / "training_timing_summary.csv", summary)
        write_csv(args.output_dir / "training_timing_by_epoch.csv", epochs)
        print(json.dumps(summary, indent=2))
    else:
        if (
            min(args.events, args.repeats) < 1
            or args.warmup < 0
            or (args.batch_size is not None and args.batch_size < 1)
        ):
            parser.error(
                "Events, repeats and batch size must be positive; warmup must be nonnegative"
            )
        if args.device == "cuda" and not torch.cuda.is_available():
            parser.error("CUDA inference timing needs an allocated GPU")
        torch.set_num_threads(4)
        report, rows = benchmark_inference(
            args.run_dir,
            args.data_dir,
            torch.device(args.device),
            args.batch_size,
            args.events,
            args.repeats,
            args.warmup,
        )
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        output = args.run_dir / f"inference-timing-{stamp}-{uuid.uuid4().hex[:8]}"
        output.mkdir()
        write_json(output / "summary.json", report)
        write_csv(output / "batches.csv", rows)
        print(json.dumps(report, indent=2))
        print(f"TIMING_DIR={output}")


if __name__ == "__main__":
    main()

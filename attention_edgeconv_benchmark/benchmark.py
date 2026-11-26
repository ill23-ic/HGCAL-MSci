"""Run the matched CLUEEEE benchmark or reload a saved pair of checkpoints."""

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import signal
from time import perf_counter
import uuid

import numpy as np
import scipy
import torch

from data import existing_directory, scan_dataset
from evaluate import EvalConfig, MODEL_KINDS, evaluate_run
from io_utils import read_manifest, sha256, write_json
from models import ModelConfig
from train import TrainConfig, TrainingInterrupted, train_both


def add_runtime_arguments(parser):
    parser.add_argument("--data-dir", required=True, type=existing_directory)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--cpu-threads", type=int, default=4)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run")
    add_runtime_arguments(run)
    run.add_argument("--mode", choices=("smoke", "full"), required=True)
    run.add_argument("--output-root", type=Path, default=Path("results"))
    run.add_argument("--epochs", type=int)
    run.add_argument("--batch-size", type=int, default=8)
    run.add_argument("--microbatch-size", type=int,
                     help="Events per forward pass; batch-size stays the effective optimizer batch")
    run.add_argument("--milestone-every", type=int, default=0,
                     help="Retain epoch_NNN.pt every N epochs; 0 disables milestone retention")
    run.add_argument("--lc-cap", type=int, default=256, help="0 keeps all LayerClusters")
    run.add_argument("--lr", type=float, default=3e-4)
    run.add_argument("--weight-decay", type=float, default=0.01)
    run.add_argument("--warmup", type=float, default=0.05, help="Fraction of planned optimizer steps")
    run.add_argument("--grad-clip", type=float, default=1.0)
    run.add_argument("--seed", type=int, default=42, help="LC selection, model and pair sampling; split seed stays 42")
    run.add_argument("--bf16", action="store_true", help="Use CUDA BF16 for the encoder in both models")
    run.add_argument("--checkpoint-every", type=int, default=100, metavar="BATCHES")
    run.add_argument("--dropout", type=float, default=0.1)
    run.add_argument("--temperature", type=float, default=TrainConfig.temperature, help="Supervised InfoNCE temperature")
    run.add_argument("--embedding-dim", type=int, default=ModelConfig.output_dim)
    run.add_argument("--layers", type=int, default=ModelConfig.layers, help="Encoder blocks in both models")
    run.add_argument("--edgeconv-k", type=int, default=ModelConfig.k, help="DynamicEdgeConv neighbours")
    run.add_argument("--geometry-bias", action="store_true", help="Learn XYZ pairwise attention bias for the Transformer")
    run.add_argument("--geometry-chunk-size", type=int, default=ModelConfig.geometry_chunk_size,
                     help="Query chunk size for checkpointed geometry bias")
    run.add_argument("--min-cluster-size", type=int, default=1)
    run.add_argument("--truth-overlap-cut", type=float, default=0.7)
    run.add_argument("--reco-overlap-cut", type=float, default=0.5)
    run.add_argument("--pairs-per-class", type=int, default=256)
    run.add_argument("--smoke-train-events", type=int, default=64)
    run.add_argument("--smoke-val-events", type=int, default=32)
    evaluate = sub.add_parser("evaluate")
    add_runtime_arguments(evaluate)
    evaluate.add_argument("--run-dir", required=True, type=existing_directory)
    args = parser.parse_args()
    if args.cpu_threads < 1:
        parser.error("--cpu-threads must be positive")
    if args.command == "run":
        for name in ("batch_size", "checkpoint_every", "min_cluster_size", "pairs_per_class",
                     "smoke_train_events", "smoke_val_events", "embedding_dim", "layers", "edgeconv_k",
                     "geometry_chunk_size"):
            if getattr(args, name) < 1:
                parser.error(f"--{name.replace('_', '-')} must be positive")
        if (args.epochs is not None and args.epochs < 1) or args.lc_cap < 0 or args.seed < 0:
            parser.error("Epochs must be positive, and LC cap and seed must be nonnegative")
        if args.microbatch_size is not None and not 1 <= args.microbatch_size <= args.batch_size:
            parser.error("--microbatch-size must be between 1 and --batch-size")
        if args.milestone_every < 0:
            parser.error("--milestone-every must be nonnegative")
        if (not math.isfinite(args.lr) or args.lr <= 0 or not math.isfinite(args.grad_clip)
                or args.grad_clip <= 0 or not math.isfinite(args.weight_decay) or args.weight_decay < 0):
            parser.error("LR and grad clip must be positive; weight decay must be nonnegative")
        if not all(0 <= x <= 1 for x in (args.warmup, args.dropout, args.truth_overlap_cut, args.reco_overlap_cut)):
            parser.error("Warmup, dropout and both overlap cuts must be in [0, 1]")
        if not math.isfinite(args.temperature) or args.temperature <= 0:
            parser.error("Temperature must be finite and positive")
    return args


def configure_device(name, cpu_threads):
    torch.set_num_threads(cpu_threads)
    device = torch.device(name)
    if name == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but PyTorch cannot see an allocated GPU")
        print(f"CUDA GPU: {torch.cuda.get_device_name(device)} | torch CUDA {torch.version.cuda}", flush=True)
    return device


def run(args, device, check_stop):
    if args.bf16 and (device.type != "cuda" or not torch.cuda.is_bf16_supported()):
        raise RuntimeError("BF16 requires a compatible allocated CUDA GPU")
    start = perf_counter()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    directory = args.output_root.resolve() / f"{args.mode}-{stamp}-{uuid.uuid4().hex[:8]}"
    directory.mkdir(parents=True, exist_ok=False)
    print(f"RUN_DIR={directory}", flush=True)
    limits = {"train": None, "val": None, "test": None} if args.mode == "full" else {
        "train": args.smoke_train_events, "val": args.smoke_val_events,
    }
    config = {
        "mode": args.mode, "data_dir": str(args.data_dir), "lc_cap": args.lc_cap,
        "device": str(device), "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "versions": {"torch": str(torch.__version__), "numpy": np.__version__, "scipy": scipy.__version__},
        "features": ["x/300", "y/300", "z/300", "log1p(E)"],
        "loss": {"name": "supervised_infonce", "temperature": args.temperature, "precision": "float32"},
        "train": asdict(TrainConfig(
            epochs=args.epochs if args.epochs is not None else (1 if args.mode == "smoke" else 20),
            batch_size=args.batch_size, lr=args.lr, weight_decay=args.weight_decay,
            warmup=args.warmup, grad_clip=args.grad_clip, seed=args.seed, bf16=args.bf16,
            checkpoint_every=args.checkpoint_every, temperature=args.temperature,
            microbatch_size=args.microbatch_size, milestone_every=args.milestone_every,
        )),
        "models": {
            kind: asdict(ModelConfig(
                kind, layers=args.layers, output_dim=args.embedding_dim, dropout=args.dropout,
                k=args.edgeconv_k if kind == "edgeconv" else ModelConfig.k,
                geometry_bias=args.geometry_bias and kind == "transformer",
                geometry_chunk_size=args.geometry_chunk_size,
            ))
            for kind in MODEL_KINDS
        },
        "evaluation": asdict(EvalConfig(min_cluster_size=args.min_cluster_size,
                                       truth_overlap_cut=args.truth_overlap_cut,
                                       reco_overlap_cut=args.reco_overlap_cut,
                                       pairs_per_class=args.pairs_per_class)),
    }
    config_path = directory / "config.json"
    write_json(config_path, config)
    events, manifest = scan_dataset(args.data_dir, args.lc_cap, args.seed, limits, check_stop)
    manifest_path = directory / "manifest.json.gz"
    write_json(manifest_path, manifest, compressed=True)
    manifest_digest = sha256(manifest_path)
    scan_seconds = perf_counter() - start
    training = train_both(directory, events, config, manifest_digest, device, check_stop)
    check_stop()
    summary = evaluate_run(directory, directory / "evaluation", events,
                           json.loads(config_path.read_text()), device, check_stop, manifest)
    check_stop()
    write_json(directory / "PASS.json", {
        "mode": args.mode, "device": str(device), "gpu": config["gpu"], "manifest_sha256": manifest_digest,
        "events": {split: len(partition) for split, partition in events.items()},
        "train": training, "validation_thresholds": summary["selected_thresholds"],
        "scan_seconds": scan_seconds, "evaluation_seconds": summary["evaluation_seconds"],
        "wall_seconds": perf_counter() - start,
    })
    print(f"PASS {args.mode} {device} {directory / 'PASS.json'}", flush=True)


def reevaluate(args, device, check_stop):
    config = json.loads((args.run_dir / "config.json").read_text())
    manifest = read_manifest(args.run_dir / "manifest.json.gz")
    events, reconstructed = scan_dataset(
        args.data_dir, manifest["lc_cap"], manifest["selection_seed"], manifest["scan_limits"], check_stop,
    )
    output = args.run_dir / f"reevaluation-{uuid.uuid4().hex[:8]}"
    evaluate_run(args.run_dir, output, events, config, device, check_stop, reconstructed)
    print(f"REEVALUATION_DIR={output}", flush=True)


def main():
    args = parse_args()
    interrupted = False

    def stop_handler(_signum, _frame):
        nonlocal interrupted
        interrupted = True

    def check_stop():
        if interrupted:
            raise TrainingInterrupted

    signal.signal(signal.SIGTERM, stop_handler)
    signal.signal(signal.SIGINT, stop_handler)
    device = configure_device(args.device, args.cpu_threads)
    try:
        (run if args.command == "run" else reevaluate)(args, device, check_stop)
    except TrainingInterrupted:
        print("Stopped on signal. Inspect the last completed checkpoint in each model directory.", flush=True)
        raise SystemExit(143) from None


if __name__ == "__main__":
    main()

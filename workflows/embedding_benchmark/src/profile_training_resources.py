"""Bounded, training-only resource pilot for a reviewed next-experiment JSON.

Performs ONE real optimizer update per model/microbatch candidate. Run inside an
authorized GPU allocation. Does not submit jobs, alter the job spec or save a
trained checkpoint. Uses the largest events in the frozen raw training cohort.
"""

import argparse
import gc
import json
from pathlib import Path
from time import perf_counter

import torch
from advanced_experiments import make_encoder
from benchmark import configure_device
from embedding_objectives import ObjectiveRun, objective_events, validate_objective
from io_utils import read_manifest, sha256, write_json
from models import ModelConfig
from next_experiments import parser as experiment_parser
from next_experiments import reload_evaluation_population
from train import TrainConfig


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--spec", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    p.add_argument("--microbatches", type=int, nargs="+", default=[1, 2, 4, 8])
    args = p.parse_args(argv)
    job = json.loads(args.spec.read_text())
    config = experiment_parser().parse_args(job["argv"])
    if config.action != "train" or not config.reference_run:
        p.error("Requires a training spec with --reference-run")
    if any(n < 1 or n > config.batch_size for n in args.microbatches):
        p.error("Microbatch sizes must be positive and no larger than effective batch")
    manifest_path = config.reference_run / "manifest.json.gz"
    manifest = read_manifest(manifest_path)
    entries = sorted(
        manifest["events"]["train"], key=lambda e: (-e["original_nodes"], e["event_id"])
    )[: config.batch_size]
    if len(entries) != config.batch_size:
        p.error("Frozen training cohort is smaller than the requested effective batch")
    events, _, _ = reload_evaluation_population(
        config.data_dir, entries, config.lc_cap, config.selection_seed, lambda: None
    )
    objective = dict(
        name=config.loss,
        temperature=config.temperature,
        delta_v=config.delta_v,
        delta_d=config.delta_d,
        reg_weight=config.reg_weight,
        energy_weighted=config.energy_weighted,
    )
    validate_objective(objective)
    events = objective_events(events, objective)
    if not any(e.has_positive for e in events):
        p.error("Pilot batch has no eligible training objective")
    device = configure_device(args.device, config.cpu_threads)
    args.output.mkdir(parents=True, exist_ok=False)
    results = []
    for kind in config.models:
        geometry = (
            ("xyz" if config.geometry_bias else config.geometry_kind)
            if kind == "transformer"
            else "none"
        )
        extension = dict(geometry=geometry, objective=objective)
        mc = ModelConfig(
            kind,
            layers=config.layers,
            output_dim=config.embedding_dim,
            dropout=0.0,
            geometry_bias=geometry == "xyz",
            geometry_chunk_size=config.geometry_chunk_size,
        )
        for micro in sorted(set(args.microbatches)):
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(device)
            torch.manual_seed(config.train_seed)
            runner = None
            row = dict(model=kind, microbatch=micro, effective_batch=config.batch_size)
            try:
                tc = TrainConfig(
                    epochs=config.epochs,
                    batch_size=config.batch_size,
                    microbatch_size=micro,
                    lr=config.lr,
                    temperature=config.temperature,
                    seed=config.train_seed,
                    warmup=0.0,
                )
                # Resource measurement needs exact update math, not a full-horizon
                # schedule. No pilot state is promoted to a scientific run.
                runner = ObjectiveRun(
                    make_encoder(mc, extension).to(device),
                    mc,
                    tc,
                    args.output / f"{kind}_micro{micro}",
                    sha256(manifest_path),
                    device,
                    1,
                    extension=extension,
                    policy={"name": "cosine"},
                    objective=objective,
                )
                runner.model.train()
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                start = perf_counter()
                loss = runner.update_batch(events)
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                row.update(
                    status="fit_one_update",
                    loss=loss,
                    seconds=perf_counter() - start,
                    peak_allocated_bytes=torch.cuda.max_memory_allocated(device)
                    if device.type == "cuda"
                    else None,
                    peak_reserved_bytes=torch.cuda.max_memory_reserved(device)
                    if device.type == "cuda"
                    else None,
                )
            except torch.cuda.OutOfMemoryError:
                row.update(status="cuda_oom")
            finally:
                del runner
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.empty_cache()
            results.append(row)
            write_json(
                args.output / "PROFILE.json",
                dict(
                    spec_sha256=sha256(args.spec),
                    manifest_sha256=sha256(manifest_path),
                    event_ids=[list(e.event_id) for e in events],
                    selected_lcs=[len(e.labels) for e in events],
                    device=str(device),
                    gpu=torch.cuda.get_device_name(device)
                    if device.type == "cuda"
                    else None,
                    torch_version=str(torch.__version__),
                    test_records_opened=False,
                    results=results,
                    scope="Largest frozen training events; one warmup-free real update per candidate; no runtime guarantee; do not promote pilot weights",
                ),
            )
    if not all(
        any(r["model"] == kind and r["status"] == "fit_one_update" for r in results)
        for kind in config.models
    ):
        raise SystemExit("At least one model has no fitting microbatch candidate")


if __name__ == "__main__":
    main()

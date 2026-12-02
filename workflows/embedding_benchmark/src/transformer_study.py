"""Validation-only Transformer checkpoint audit and controlled continuation study.

Adds a separate entry point; the archived paired training implementation is intact.
Run inspect on the login node, and audit/run only inside an allocated GPU job.
"""

import argparse
import copy
import csv
import json
import math
from pathlib import Path
import shutil
import signal

import numpy as np
import scipy
import torch

from data import batch_indices, epoch_order, scan_dataset
from evaluate import EvalConfig, infer_events, score_partition, tune_threshold
from io_utils import atomic_path, read_manifest, sha256, write_csv, write_json
from models import Encoder, ModelConfig
from train import TrainConfig, TrainingInterrupted, TrainingRun, learning_rate_factor

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DEFAULT_PLAN = ROOT / "configs/transformer_study_plan.json"


def read_json(path):
    return json.loads(Path(path).read_text())


def read_curve(path):
    with Path(path).open(newline="") as stream:
        return list(csv.DictReader(stream))


def validate_source(source, plan, *, check_runtime=True):
    source = Path(source).resolve()
    config = read_json(source / "config.json")
    for dotted, expected in plan["baseline"].items():
        actual = config
        for key in dotted.split("."):
            actual = actual[key]
        if actual != expected:
            raise ValueError(f"Baseline mismatch: {dotted}={actual!r}, expected {expected!r}")
    digest = sha256(source / "manifest.json.gz")
    if digest != plan["manifest_sha256"]:
        raise ValueError("Source manifest SHA-256 differs from the registered study")
    for name, expected in plan["core_sha256"].items():
        if sha256(HERE / name) != expected:
            raise ValueError(f"Core source differs from the archived implementation: {name}")
    if check_runtime:
        versions = {"torch": str(torch.__version__).split("+")[0],
                    "numpy": np.__version__, "scipy": scipy.__version__}
        if any(versions[k] != config["versions"][k].split("+")[0] for k in versions):
            raise ValueError(f"Runtime differs from source: current={versions}; source={config['versions']}")
    return source, config, read_manifest(source / "manifest.json.gz"), digest


def load_checkpoint(path, config, digest):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state["manifest_sha256"] != digest:
        raise ValueError("Checkpoint manifest differs")
    if state["model_config"] != config["models"]["transformer"]:
        raise ValueError("Checkpoint Transformer configuration differs")
    if state["train_config"] != config["train"]:
        raise ValueError("Checkpoint training configuration differs")
    if not state.get("epoch_complete") or state["epoch_batches"] < 1:
        raise ValueError("Only completed epoch checkpoints can be continued")
    if state["steps"] < 1 or not math.isfinite(state["validation_loss"]):
        raise ValueError("Invalid checkpoint steps or validation loss")
    if state["scheduler"]["last_epoch"] != state["steps"]:
        raise ValueError("Scheduler/update counter mismatch")
    return state


def scan_frozen(source, config, manifest, data_dir, partitions, check_stop):
    limits = {split: manifest["scan_limits"][split] for split in partitions}
    events, observed = scan_dataset(Path(data_dir), config["lc_cap"],
                                    manifest["selection_seed"], limits, check_stop)
    for key in ("schema_version", "split_seed", "selection_seed", "lc_cap", "file_splits",
                "duplicate_run_lumi_event"):
        if observed[key] != manifest[key]:
            raise ValueError(f"Frozen manifest differs: {key}")
    for split in partitions:
        if observed["events"][split] != manifest["events"][split]:
            raise ValueError(f"Frozen {split} raw records, ordering or LC selections differ")
    return events


def update_boundaries(training, config, end_epoch):
    positive = np.array([e.has_positive for e in training])
    totals = [0]
    for epoch in range(1, end_epoch + 1):
        order = epoch_order(len(training), config.seed, epoch)
        count = sum(bool(positive[ids].any()) for ids in batch_indices(order, config.batch_size))
        if not count:
            raise ValueError("An epoch has no valid optimizer updates")
        totals.append(totals[-1] + count)
    return totals


def absolute_lr(index, spec, config, boundaries):
    if spec["schedule"] == "original_cosine":
        total = boundaries[config.epochs]
        warmup = min(max(0, total - 1), math.ceil(config.warmup * total))
        return config.lr * learning_rate_factor(index, total, warmup)
    start, end = boundaries[spec["cooldown_epoch"]], boundaries[spec["end_epoch"]]
    progress = min(1.0, max(0.0, (index - start) / (end - start)))
    return spec["hold_lr"] * (1.0 - progress)


def monitor_indices(events, count, seed):
    # Round-robin shuffled truth multiplicities; deterministic event identity list.
    groups = {}
    for i, event in enumerate(events):
        groups.setdefault(event.original_truth_showers, []).append(i)
    rng = np.random.default_rng(seed)
    groups = [list(rng.permutation(groups[key])) for key in sorted(groups)]
    selected = []
    while len(selected) < min(count, len(events)):
        for group in groups:
            if group and len(selected) < count:
                selected.append(group.pop())
    return sorted(selected)


def score_checkpoint(path, source, config, manifest, digest, events, output, device,
                     pair_seed, check_stop):
    state = load_checkpoint(path, config, digest)
    model = Encoder(ModelConfig(**state["model_config"]))
    model.load_state_dict(state["model"])
    if sum(p.numel() for p in model.parameters()) != state["parameters"]:
        raise ValueError("Checkpoint parameter count differs")
    model = model.to(device).eval()
    evaluation = EvalConfig(**config["evaluation"])
    output.mkdir(parents=True, exist_ok=False)
    batch = config["train"].get("microbatch_size") or config["train"]["batch_size"]
    inferred = infer_events({"transformer": model}, events["val"], batch, device,
                            config["train"]["bf16"], check_stop)
    cutoff, sweep = tune_threshold(events["val"], inferred["transformer"], evaluation, check_stop)
    write_csv(output / "validation_sweep.csv", sweep)
    overall, groups = score_partition("val", manifest["events"]["val"], events["val"],
                                     inferred, {"transformer": cutoff}, evaluation,
                                     pair_seed, output, check_stop)
    # Also monitor a fixed cutoff to distinguish changing calibration from embeddings.
    fixed, _ = score_partition("val_fixed_cutoff", manifest["events"]["val"], events["val"],
                              inferred, {"transformer": 0.05}, evaluation,
                              pair_seed, output, check_stop)
    summary = {"checkpoint": str(Path(path).resolve()), "checkpoint_sha256": sha256(Path(path)),
               "checkpoint_epoch": state["epoch"], "checkpoint_steps": state["steps"],
               "validation_loss": state["validation_loss"], "manifest_sha256": digest,
               "pair_seed": pair_seed, "test_records_opened": False, "metrics": overall[0],
               "fixed_cutoff_metrics": fixed[0], "by_multiplicity": groups}
    write_json(output / "summary.json", summary)
    del model, inferred, state
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return summary


class ContinuationRun(TrainingRun):
    """The archived update math, with explicit scheduling and sampled diagnostics."""

    def __init__(self, *args, study, sample_every, **kwargs):
        self.study = study
        self.sample_every = sample_every
        self.diagnostics = []
        super().__init__(*args, **kwargs)

    def save(self, name, *, val_loss=None, epoch_complete=False):
        state = {"model": self.model.state_dict(), "optimizer": self.optimizer.state_dict(),
                 "scheduler": self.scheduler.state_dict(), "manifest_sha256": self.digest,
                 "model_config": self.study["model_config"],
                 "train_config": self.study["train_config"], "epoch": self.epoch,
                 "epoch_batches": self.epoch_batches, "epoch_complete": epoch_complete,
                 "steps": self.steps, "batches_seen": self.batches, "parameters": self.parameters,
                 "validation_loss": val_loss, "planned_steps": self.planned_steps,
                 "study": self.study}
        with atomic_path(self.output / name) as temporary:
            torch.save(state, temporary)

    def update_batch(self, batch):
        # Keep operation order and event weighting identical to TrainingRun.
        if not batch or not any(event.has_positive for event in batch):
            return 0.0
        sample = self.steps % self.sample_every == 0
        before = [p.detach().clone() for p in self.model.parameters()] if sample else None
        used_lr = self.optimizer.param_groups[0]["lr"]
        self.optimizer.zero_grad(set_to_none=True)
        value = 0.0
        for start in range(0, len(batch), self.config.microbatch):
            microbatch = batch[start:start + self.config.microbatch]
            if not any(event.has_positive for event in microbatch):
                continue
            loss = self.batch_loss(microbatch)
            weight = len(microbatch) / len(batch)
            detached = float(loss.detach().item())
            if not math.isfinite(detached):
                raise ValueError("Non-finite training loss")
            (loss * weight).backward()
            value += detached * weight
        norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.grad_clip,
                                             error_if_nonfinite=True)
        self.optimizer.step()
        self.scheduler.step()
        self.steps += 1
        if sample:
            delta = sum((p.detach() - old).square().sum() for p, old in zip(self.model.parameters(), before))
            magnitude = sum(old.square().sum() for old in before)
            self.diagnostics.append({"step": self.steps, "epoch": self.epoch, "lr": used_lr,
                                     "gradient_norm_before_clip": float(norm),
                                     "clipped": int(float(norm) > self.config.grad_clip),
                                     "relative_weight_update": float((delta / magnitude.clamp_min(1e-30)).sqrt())})
        return value


def restore_run(state, checkpoint, config, digest, output, spec, boundaries, plan, label):
    train_config = TrainConfig(**config["train"])
    model_config = ModelConfig(**state["model_config"])
    model = Encoder(model_config).to(torch.device(plan["device"]))
    model.load_state_dict(state["model"])
    study = {"label": label, "schedule": spec, "parent_checkpoint": str(checkpoint.resolve()),
             "parent_sha256": sha256(checkpoint), "plan": plan["study"],
             "model_config": state["model_config"], "train_config": state["train_config"]}
    run = ContinuationRun(model, model_config, train_config, output, digest, model.stem[0].weight.device,
                          boundaries[train_config.epochs], study=study,
                          sample_every=plan["diagnostic_every_updates"])
    run.optimizer.load_state_dict(state["optimizer"])
    run.scheduler.load_state_dict(state["scheduler"])
    run.steps, run.batches, run.epoch = state["steps"], state["batches_seen"], state["epoch"]
    run.epoch_batches = state["epoch_batches"]
    if run.steps != boundaries[run.epoch]:
        raise ValueError("Frozen event order does not reproduce parent update count")
    if spec["schedule"] != "original_cosine":
        factor = lambda index: absolute_lr(index, spec, train_config, boundaries) / train_config.lr
        run.scheduler.lr_lambdas = [factor for _ in run.optimizer.param_groups]
        rates = [absolute_lr(run.steps, spec, train_config, boundaries)] * len(run.optimizer.param_groups)
        for group, rate in zip(run.optimizer.param_groups, rates):
            group["lr"] = rate
        run.scheduler._last_lr = rates
        run.planned_steps = boundaries[spec["end_epoch"]]
    else:
        expected_lr = absolute_lr(run.steps, spec, train_config, boundaries)
        if any(not math.isclose(g["lr"], expected_lr, rel_tol=1e-12, abs_tol=1e-15)
               for g in run.optimizer.param_groups):
            raise ValueError("Restored control learning rate differs from the original schedule")
    run.best_val = state["validation_loss"]
    run.save("best.pt", val_loss=run.best_val, epoch_complete=True)
    # A long branch inherits only a best checkpoint saved BEFORE the fork/cooldown.
    prefix_best = checkpoint.with_name(f"best_through_epoch_{state['epoch']:03d}.pt")
    if prefix_best.exists():
        best = load_checkpoint(prefix_best, config, digest)
        if best["epoch"] > state["epoch"] or best["steps"] > state["steps"]:
            raise ValueError("Prefix best checkpoint comes from after the fork")
        if best["validation_loss"] <= run.best_val:
            run.best_val = best["validation_loss"]
            shutil.copy2(prefix_best, run.output / "best.pt")
    return run


def inspect_source(source, config, manifest, digest, plan):
    checkpoints = {}
    for name in ("epoch_060.pt", "epoch_080.pt", "epoch_100.pt", "best.pt"):
        path = source / "transformer" / name
        if path.exists():
            state = load_checkpoint(path, config, digest)
            checkpoints[name] = {"epoch": state["epoch"], "steps": state["steps"],
                                 "validation_loss": state["validation_loss"],
                                 "planned_steps": state["planned_steps"], "sha256": sha256(path)}
        else:
            checkpoints[name] = "MISSING"
    if checkpoints["epoch_060.pt"] == "MISSING":
        raise FileNotFoundError("epoch_060.pt is missing: do not submit continuation jobs")
    return {"study": plan["study"], "source_run": str(source), "manifest_sha256": digest,
            "event_counts": {k: len(v) for k, v in manifest["events"].items()},
            "source_versions": config["versions"], "current_torch": str(torch.__version__),
            "checkpoints": checkpoints, "test_records_opened": False,
            "qsub_available": shutil.which("qsub") is not None}


def audit(args, source, config, manifest, digest, plan, device, check_stop):
    events = scan_frozen(source, config, manifest, args.data_dir, ("val",), check_stop)
    args.output.mkdir(parents=True, exist_ok=False)
    summaries = []
    seen = set()
    for name in ("epoch_020.pt", "epoch_040.pt", "epoch_060.pt", "epoch_080.pt", "epoch_100.pt", "best.pt"):
        path = source / "transformer" / name
        if not path.exists():
            continue
        fingerprint = sha256(path)
        if fingerprint in seen:
            continue
        seen.add(fingerprint)
        summaries.append(score_checkpoint(path, source, config, manifest, digest, events,
                                         args.output / path.stem, device, plan["pair_seed"], check_stop))
    if not summaries:
        raise ValueError("No audit checkpoints found")
    write_json(args.output / "audit.json", {"results": summaries, "test_records_opened": False,
                                           "interpretation": "Exploratory checkpoint audit; not an independent test"})


def replay_check(source, rows, plan):
    historical = {int(r["epoch"]): r for r in read_curve(source / "transformer/loss_curve.csv")}
    differences = []
    for row in rows:
        ref = historical[row["epoch"]]
        exact = ("optimizer_steps_this_epoch", "optimizer_steps_total", "epoch_train_batches",
                 "batches_seen_total", "batch_order_sha256")
        if any(str(row[k]) != str(ref[k]) for k in exact):
            raise ValueError(f"Control replay order/update mismatch at epoch {row['epoch']}")
        for key in ("train_loss", "validation_loss", "last_update_lr"):
            atol = plan["replay_lr_atol"] if key == "last_update_lr" else plan["replay_loss_atol"]
            rtol = 1e-10 if key == "last_update_lr" else plan["replay_loss_rtol"]
            if not math.isclose(row[key], float(ref[key]), rel_tol=rtol, abs_tol=atol):
                raise ValueError(f"Control replay {key} mismatch at epoch {row['epoch']}: {row[key]} vs {ref[key]}")
        differences.append({"epoch": row["epoch"],
                            "validation_loss_delta": row["validation_loss"] - float(ref["validation_loss"])})
    return differences


def continue_training(args, source, config, manifest, digest, plan, device, check_stop):
    spec = copy.deepcopy(plan["runs"][args.run])
    checkpoint = (args.parent_checkpoint or source / "transformer" / f"epoch_{spec['start_epoch']:03d}.pt").resolve()
    if args.run != "extend150" and args.parent_checkpoint is not None:
        raise ValueError("Initial runs must use the registered source checkpoint")
    state = load_checkpoint(checkpoint, config, digest)
    if state["epoch"] != spec["start_epoch"]:
        raise ValueError("Parent checkpoint is not at the registered fork epoch")
    if args.run == "extend150":
        parent = state.get("study", {})
        if parent.get("label") not in ("hold1e4", "hold3e5"):
            raise ValueError("Extension requires a saved epoch-90 held-rate study branch")
        if (parent.get("plan") != plan["study"]
                or parent.get("schedule") != plan["runs"][parent["label"]]):
            raise ValueError("Extension parent belongs to a different study schedule")
        if not checkpoint.with_name(f"best_through_epoch_{state['epoch']:03d}.pt").is_file():
            raise ValueError("Extension requires its pre-cooldown prefix-best snapshot")
        spec["hold_lr"] = parent["schedule"]["hold_lr"]
    if args.run != "control":
        if args.control_pass is None:
            raise ValueError("Held-rate runs require --control-pass from a successful replay")
        control = read_json(args.control_pass)
        if (control.get("run") != "control" or not control.get("replay_passed")
                or control.get("manifest_sha256") != digest
                or control.get("plan_sha256") != sha256(args.plan)
                or control.get("runner_sha256") != sha256(Path(__file__))
                or control.get("source_run") != str(source)):
            raise ValueError("Control PASS does not certify this source and study plan")
    events = scan_frozen(source, config, manifest, args.data_dir, ("train", "val"), check_stop)
    cfg = TrainConfig(**config["train"])
    boundaries = update_boundaries(events["train"], cfg, max(cfg.epochs, spec["end_epoch"]))
    original_steps = boundaries[cfg.epochs]
    if args.run != "extend150" and state["planned_steps"] != original_steps:
        raise ValueError("Source original cosine horizon differs from frozen update counts")
    args.output.mkdir(parents=True, exist_ok=False)
    shutil.copy2(source / "manifest.json.gz", args.output / "manifest.json.gz")
    write_json(args.output / "config.json", config)
    write_json(args.output / "study.json", {"plan": plan, "run": args.run, "schedule": spec,
                                           "source_run": str(source), "parent_sha256": sha256(checkpoint),
                                           "plan_sha256": sha256(args.plan), "test_records_opened": False,
                                           "source_sha256": {p.name: sha256(p) for p in
                                               [Path(__file__), args.plan, *[HERE / n for n in plan["core_sha256"]]]}})
    run = restore_run(state, checkpoint, config, digest, args.output / "transformer", spec,
                      boundaries, dict(plan, device=str(device)), args.run)
    del state
    selected = monitor_indices(events["val"], plan["monitor_events"], plan["pair_seed"])
    small = {"val": [events["val"][i] for i in selected]}
    small_manifest = dict(manifest, events={"val": [manifest["events"]["val"][i] for i in selected]})
    write_json(args.output / "monitor_events.json", [small_manifest["events"]["val"][i]["event_id"]
                                                   for i in range(len(selected))])
    rows = []
    for epoch in range(spec["start_epoch"] + 1, spec["end_epoch"] + 1):
        row = run.train_epoch(epoch, epoch_order(len(events["train"]), cfg.seed, epoch),
                              events["train"], events["val"], check_stop)
        rows.append(row)
        if run.diagnostics:
            write_csv(args.output / "update_diagnostics.csv", run.diagnostics)
        if epoch % plan["monitor_every"] == 0 or epoch == spec["end_epoch"]:
            name = f"epoch_{epoch:03d}.pt"
            run.save(name, val_loss=row["validation_loss"], epoch_complete=True)
            shutil.copy2(run.output / "best.pt", run.output / f"best_through_epoch_{epoch:03d}.pt")
            score_checkpoint(run.output / name, source, config, small_manifest, digest, small,
                             args.output / "monitor" / f"epoch_{epoch:03d}", device, plan["pair_seed"], check_stop)
    replay = replay_check(source, rows, plan) if args.run == "control" else None
    # Free the training model/Adam states before full validation reconstruction.
    del run
    if device.type == "cuda":
        torch.cuda.empty_cache()
    if args.run != "control":
        for name in ("best.pt", f"epoch_{spec['end_epoch']:03d}.pt"):
            score_checkpoint(args.output / "transformer" / name, source, config, manifest,
                             digest, {"val": events["val"]}, args.output / "evaluation" / Path(name).stem,
                             device, plan["pair_seed"], check_stop)
    write_json(args.output / "PASS.json", {"run": args.run, "source_run": str(source),
               "manifest_sha256": digest, "plan_sha256": sha256(args.plan),
               "runner_sha256": sha256(Path(__file__)),
               "replay_passed": replay is not None, "replay_differences": replay,
               "start_epoch": spec["start_epoch"], "end_epoch": spec["end_epoch"],
               "additional_updates": boundaries[spec["end_epoch"]] - boundaries[spec["start_epoch"]],
               "test_records_opened": False})


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=DEFAULT_PLAN)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("inspect", "audit", "run"):
        command = sub.add_parser(name)
        command.add_argument("--source-run", type=Path)
        command.add_argument("--data-dir", type=Path)
        command.add_argument("--cpu-threads", type=int, default=4)
        if name != "inspect":
            command.add_argument("--output", type=Path, required=True)
            command.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
        if name == "run":
            command.add_argument("--run", choices=("control", "hold1e4", "hold3e5", "extend150"), required=True)
            command.add_argument("--parent-checkpoint", type=Path)
            command.add_argument("--control-pass", type=Path)
    args = parser.parse_args(argv)
    if args.cpu_threads < 1:
        parser.error("--cpu-threads must be positive")
    plan = read_json(args.plan)
    source_path = args.source_run or ROOT / plan["source_run"]
    torch.set_num_threads(args.cpu_threads)
    source, config, manifest, digest = validate_source(source_path, plan)
    if args.command == "inspect":
        print(json.dumps(inspect_source(source, config, manifest, digest, plan), indent=2))
        return
    args.data_dir = args.data_dir or Path(config["data_dir"])
    device = torch.device(args.device)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("No allocated CUDA GPU; use PBS for training/audit")
        if torch.cuda.get_device_name(device) != config["gpu"]:
            raise ValueError("GPU differs from the source run; inspect before comparing replay tolerances")
    stopped = False
    def stop_handler(*_):
        nonlocal stopped
        stopped = True
    def check_stop():
        if stopped:
            raise TrainingInterrupted
    signal.signal(signal.SIGTERM, stop_handler)
    signal.signal(signal.SIGINT, stop_handler)
    try:
        (audit if args.command == "audit" else continue_training)(
            args, source, config, manifest, digest, plan, device, check_stop)
    except TrainingInterrupted:
        print("Interrupted; source is unchanged. Only completed epoch checkpoints can be continued.", flush=True)
        raise SystemExit(143) from None
    print(f"Completed {args.command}: {args.output}", flush=True)


if __name__ == "__main__":
    main()

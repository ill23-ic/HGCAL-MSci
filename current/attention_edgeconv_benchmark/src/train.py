"""One training loop for both encoders, with atomic periodic checkpoints."""

from dataclasses import asdict, dataclass
import hashlib
import math
from time import perf_counter

import numpy as np
import torch

from data import batch_indices, collate, epoch_order
from evaluate import MODEL_KINDS
from io_utils import atomic_path, write_csv
from models import Encoder, ModelConfig, infonce


@dataclass(frozen=True)
class TrainConfig:
    epochs: int = 20
    batch_size: int = 8
    lr: float = 3e-4
    weight_decay: float = 0.01
    warmup: float = 0.05
    grad_clip: float = 1.0
    seed: int = 42
    bf16: bool = False
    checkpoint_every: int = 100
    temperature: float = 0.1
    microbatch_size: int | None = None
    milestone_every: int = 0

    def __post_init__(self):
        if self.batch_size < 1:
            raise ValueError("batch_size must be positive")
        if self.microbatch_size is not None and not 1 <= self.microbatch_size <= self.batch_size:
            raise ValueError("microbatch_size must be between 1 and batch_size")
        if self.milestone_every < 0:
            raise ValueError("milestone_every must be nonnegative")

    @property
    def microbatch(self):
        return self.microbatch_size or self.batch_size


class TrainingInterrupted(Exception):
    pass


def learning_rate_factor(index, total, warmup):
    if index < warmup:
        return (index + 1) / warmup
    # Use the peak at the first cosine step and decay to zero after the last update.
    progress = min(1.0, (index - warmup) / max(1, total - warmup))
    return 0.5 * (1 + math.cos(math.pi * progress))


def make_optimizer(model, config, planned_steps):
    decay, no_decay = [], []
    for parameter in model.parameters():
        (decay if parameter.ndim >= 2 else no_decay).append(parameter)
    optimizer = torch.optim.AdamW([
        {"params": decay, "weight_decay": config.weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ], lr=config.lr)
    warmup = min(max(0, planned_steps - 1), math.ceil(config.warmup * planned_steps))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda index: learning_rate_factor(index, planned_steps, warmup),
    )
    return optimizer, scheduler


class TrainingRun:
    def __init__(self, model, model_config, config, output, digest, device, planned_steps):
        self.model = model
        self.model_config = model_config
        self.config = config
        self.output = output
        self.digest = digest
        self.device = device
        self.optimizer, self.scheduler = make_optimizer(model, config, planned_steps)
        self.parameters = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
        self.steps = self.batches = self.epoch = self.epoch_batches = 0
        self.best_val = math.inf
        self.elapsed = 0.0
        self.curves = []
        self.planned_steps = planned_steps
        self.output.mkdir()
        print(f"{model_config.kind}: {self.parameters:,} trainable parameters; "
              f"{planned_steps:,} planned optimizer steps", flush=True)

    def save(self, name, *, val_loss=None, epoch_complete=False):
        state = {
            "model": self.model.state_dict(), "optimizer": self.optimizer.state_dict(),
            "scheduler": self.scheduler.state_dict(), "manifest_sha256": self.digest,
            "model_config": asdict(self.model_config), "train_config": asdict(self.config),
            "epoch": self.epoch, "epoch_batches": self.epoch_batches, "epoch_complete": epoch_complete,
            "steps": self.steps, "batches_seen": self.batches, "parameters": self.parameters,
            "validation_loss": val_loss, "planned_steps": self.planned_steps,
        }
        with atomic_path(self.output / name) as temporary:
            torch.save(state, temporary)

    def batch_loss(self, batch):
        features, labels, padding = collate(batch, self.device)
        with torch.autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=self.config.bf16):
            embeddings = self.model(features, padding)
        return infonce(embeddings, labels, temperature=self.config.temperature)

    def update_batch(self, batch):
        """One event-mean optimizer update, split into memory-sized microbatches.

        InfoNCE is independent within each event. Weighting by event counts
        preserves the effective-batch objective, including partial final batches
        and zero-loss events. Dropout draws may differ from a dense forward pass.
        """
        if not batch or not any(event.has_positive for event in batch):
            return 0.0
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
                raise ValueError(f"{self.model_config.kind}: non-finite training loss")
            (loss * weight).backward()
            value += detached * weight
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.grad_clip,
                                       error_if_nonfinite=True)
        self.optimizer.step()
        self.scheduler.step()
        self.steps += 1
        return value

    @torch.no_grad()
    def validate(self, events, check_stop):
        self.model.eval()
        loss = 0.0
        n_events = 0
        for indices in batch_indices(np.arange(len(events)), self.config.microbatch):
            check_stop()
            batch = [events[i] for i in indices]
            value = float(self.batch_loss(batch).item()) if any(e.has_positive for e in batch) else 0.0
            loss += value * len(batch)
            n_events += len(batch)
        result = loss / n_events
        if not math.isfinite(result):
            raise ValueError(f"{self.model_config.kind}: non-finite validation loss")
        return result

    def train_epoch(self, epoch, order, events, validation, check_stop):
        check_stop()
        torch.manual_seed(self.config.seed + epoch)
        self.model.train()
        self.epoch, self.epoch_batches = epoch, 0
        start = perf_counter()
        total_loss = 0.0
        n_events = 0
        previous_steps = self.steps
        last_lr = None
        order_digest = hashlib.sha256()
        try:
            for indices in batch_indices(order, self.config.batch_size):
                check_stop()
                batch = [events[i] for i in indices]
                value = 0.0
                if any(event.has_positive for event in batch):
                    last_lr = self.optimizer.param_groups[0]["lr"]
                    value = self.update_batch(batch)
                total_loss += value * len(batch)
                n_events += len(batch)
                self.batches += 1
                self.epoch_batches += 1
                order_digest.update(indices.astype("<i8", copy=False).tobytes())
                if self.batches == 1 or self.batches % self.config.checkpoint_every == 0:
                    self.save("last.pt")
                    if self.batches % self.config.checkpoint_every == 0:
                        print(f"{self.model_config.kind} epoch {epoch}: {self.batches} batches, "
                              f"{self.steps} updates, mean train loss {total_loss / n_events:.5f}", flush=True)
            train_seconds = perf_counter() - start
            val_loss = self.validate(validation, check_stop)
        except TrainingInterrupted:
            self.save("last.pt")
            raise
        val_seconds = perf_counter() - start - train_seconds
        self.elapsed += train_seconds + val_seconds
        if val_loss < self.best_val:
            self.best_val = val_loss
            self.save("best.pt", val_loss=val_loss, epoch_complete=True)
        self.save("last.pt", val_loss=val_loss, epoch_complete=True)
        if self.config.milestone_every and epoch % self.config.milestone_every == 0:
            self.save(f"epoch_{epoch:03d}.pt", val_loss=val_loss, epoch_complete=True)
        row = {
            "epoch": epoch, "train_loss": total_loss / n_events, "validation_loss": val_loss,
            "optimizer_steps_this_epoch": self.steps - previous_steps, "optimizer_steps_total": self.steps,
            "epoch_train_batches": self.epoch_batches, "batches_seen_total": self.batches,
            "last_update_lr": last_lr, "batch_order_sha256": order_digest.hexdigest(),
            "effective_batch_size": self.config.batch_size, "microbatch_size": self.config.microbatch,
            "train_seconds": train_seconds, "validation_seconds": val_seconds,
            "train_validation_seconds_total": self.elapsed,
        }
        self.curves.append(row)
        write_csv(self.output / "loss_curve.csv", self.curves)
        print(f"{self.model_config.kind} epoch {epoch}: train {row['train_loss']:.5f}, "
              f"val {val_loss:.5f}, {self.steps} updates total, "
              f"{train_seconds + val_seconds:.1f}s", flush=True)
        return row


def make_training_runs(run_dir, run_config, digest, device, planned_steps):
    """Construct both encoders with paired initialization (also used by the pilot)."""
    config = TrainConfig(**run_config["train"])
    torch.manual_seed(config.seed)
    runs = {}
    for kind in MODEL_KINDS:
        model_config = ModelConfig(**run_config["models"][kind])
        model = Encoder(model_config)
        if runs:
            # Start the shared stem, head, normalization and feedforward weights identically.
            initial = dict(runs["transformer"].model.named_parameters())
            with torch.no_grad():
                for name, parameter in model.named_parameters():
                    if ".mixer." not in name:
                        parameter.copy_(initial[name])
        runs[kind] = TrainingRun(model.to(device), model_config, config, run_dir / kind,
                                 digest, device, int(planned_steps))
    return runs


def train_both(run_dir, events, run_config, digest, device, check_stop):
    config = TrainConfig(**run_config["train"])
    training, validation = events["train"], events["val"]
    if not any(e.has_positive for e in training) or not any(e.has_positive for e in validation):
        raise ValueError("Both training and validation need events with a labelled same-shower pair")
    orders = [epoch_order(len(training), config.seed, epoch) for epoch in range(1, config.epochs + 1)]
    positive = np.array([e.has_positive for e in training])
    planned_steps = sum(positive[indices].any() for order in orders
                        for indices in batch_indices(order, config.batch_size))
    runs = make_training_runs(run_dir, run_config, digest, device, planned_steps)
    for epoch, order in enumerate(orders, start=1):
        rows = [run.train_epoch(epoch, order, training, validation, check_stop) for run in runs.values()]
        audit_keys = ("batch_order_sha256", "epoch_train_batches", "optimizer_steps_this_epoch")
        if any(rows[0][key] != rows[1][key] for key in audit_keys):
            raise RuntimeError(f"Training order or step count differed at epoch {epoch}")
    return {
        kind: {"parameters": run.parameters, "optimizer_steps": run.steps, "batches_seen": run.batches,
               "train_validation_seconds": run.elapsed, "best_validation_loss": run.best_val}
        for kind, run in runs.items()
    }

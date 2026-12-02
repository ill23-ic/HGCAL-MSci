"""Geometry and plateau extensions; archived model/training core stays unchanged."""
from dataclasses import asdict
import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from evaluate import load_model
from io_utils import atomic_path, write_csv
from models import Encoder, ModelConfig
from train import TrainingRun


class AngularBias(nn.Module):
    """Signed learned per-head logit biases; zero initialization preserves control.

Angular term is squared chord distance between origin-to-LC unit directions.
The optional longitudinal term is squared delta(z/300), NOT detector layer ID.
Chunked query construction bounds temporaries; attention still needs N*N logits.
"""
    def __init__(self, config, variant):
        super().__init__()
        if variant not in ('angular', 'angular_z') or config.geometry_chunk_size < 1:
            raise ValueError('Invalid angular geometry configuration')
        self.variant = variant
        self.chunk_size = config.geometry_chunk_size
        self.coefficients = nn.Parameter(torch.zeros(2 if variant == 'angular_z' else 1, config.heads))

    def pairwise(self, queries, keys):
        q = F.normalize(queries, dim=-1, eps=1e-8)
        k = F.normalize(keys, dim=-1, eps=1e-8)
        angular = ((q[:, :, None] - k[:, None, :]) ** 2).sum(-1)
        terms = [angular]
        if self.variant == 'angular_z':
            terms.append((queries[:, :, None, 2] - keys[:, None, :, 2]) ** 2)
        values = torch.stack(terms, dim=-1)
        return -torch.einsum('bqkt,th->bhqk', values, self.coefficients)

    def forward(self, coordinates):
        if not coordinates.shape[1]:
            return coordinates.new_empty((len(coordinates), self.coefficients.shape[1], 0, 0))
        parts = []
        for start in range(0, coordinates.shape[1], self.chunk_size):
            query = coordinates[:, start:start + self.chunk_size]
            if self.training and torch.is_grad_enabled():
                parts.append(checkpoint(self.pairwise, query, coordinates, use_reentrant=False))
            else:
                parts.append(self.pairwise(query, coordinates))
        return torch.cat(parts, dim=2)


def make_encoder(config, extension=None):
    extension = extension or {}
    variant = extension.get('geometry', 'legacy')
    if variant not in ('legacy', 'none', 'xyz', 'angular', 'angular_z'):
        raise ValueError(f'Unknown geometry variant: {variant}')
    if variant in ('none', 'angular', 'angular_z') and config.geometry_bias:
        raise ValueError('New geometry variant conflicts with legacy XYZ bias')
    if variant == 'xyz' and not config.geometry_bias:
        raise ValueError('XYZ variant requires legacy geometry_bias flag')
    model = Encoder(config)
    if variant in ('angular', 'angular_z'):
        if config.kind != 'transformer':
            raise ValueError('Angular attention bias requires Transformer')
        model.geometry = AngularBias(config, variant)
    return model


def load_experiment_model(path, kind, digest, config, device):
    extension = config.get('model_extensions', {}).get(kind)
    if not extension:
        return load_model(path, kind, digest, config, device)
    state = torch.load(path, map_location='cpu', weights_only=True)
    if (state['manifest_sha256'] != digest or state['model_config'] != config['models'][kind]
            or state['train_config'] != config['train'] or state['steps'] < 1
            or state.get('model_extension') != extension
            or state.get('schedule_policy') != config.get('schedule_policy')):
        raise ValueError('Extended checkpoint provenance/configuration differs')
    model = make_encoder(ModelConfig(**state['model_config']), extension)
    model.load_state_dict(state['model'])
    if sum(p.numel() for p in model.parameters()) != state['parameters']:
        raise ValueError('Extended checkpoint parameter count differs')
    return model.to(device).eval(), state


class WarmupPlateau:
    """Per-update linear warmup followed by epoch validation-loss plateau checks.

Reduction after `patience` consecutive checks without absolute min_delta gain.
After max_reductions, allow another patience window at the reduced LR before
stopping. Checkpoint selection still uses strict best validation loss separately.
"""
    def __init__(self, optimizer, *, warmup_steps, peak_lr, patience=8, factor=.5,
                 min_delta=1e-4, min_lr=1e-6, max_reductions=3):
        if (warmup_steps < 0 or patience < 1 or max_reductions < 1
                or not all(math.isfinite(x) for x in (peak_lr, factor, min_delta, min_lr))
                or not 0 < factor < 1 or not 0 < min_lr <= peak_lr or min_delta < 0):
            raise ValueError('Invalid plateau policy')
        self.optimizer = optimizer
        self.policy = dict(warmup_steps=warmup_steps, peak_lr=peak_lr, patience=patience,
                           factor=factor, min_delta=min_delta, min_lr=min_lr, max_reductions=max_reductions)
        self.updates = self.bad_checks = self.reductions = 0
        self.best = math.inf
        self.held_lr = peak_lr
        self.stop = False
        self.set_lr()

    def set_lr(self):
        warm = self.policy['warmup_steps']
        rate = self.policy['peak_lr'] * min(1., (self.updates + 1) / warm) if warm else self.held_lr
        if self.updates >= warm:
            rate = self.held_lr
        for group in self.optimizer.param_groups:
            group['lr'] = rate

    def step(self):
        self.updates += 1
        self.set_lr()

    def observe(self, loss):
        if not math.isfinite(loss):
            raise ValueError('Non-finite plateau objective')
        if self.updates < self.policy['warmup_steps']:
            return
        if loss < self.best - self.policy['min_delta']:
            self.best = loss
            self.bad_checks = 0
            return
        self.bad_checks += 1
        if self.bad_checks < self.policy['patience']:
            return
        proposed = max(self.policy['min_lr'], self.held_lr * self.policy['factor'])
        if self.reductions >= self.policy['max_reductions'] or proposed >= self.held_lr:
            self.stop = True
            return
        self.held_lr = proposed
        self.reductions += 1
        self.bad_checks = 0
        self.set_lr()

    def state_dict(self):
        return {k: v for k, v in vars(self).items() if k != 'optimizer'}

    def load_state_dict(self, state):
        if state['policy'] != self.policy:
            raise ValueError('Plateau policy changed')
        for key in ('updates', 'bad_checks', 'reductions', 'best', 'held_lr', 'stop'):
            setattr(self, key, state[key])
        self.set_lr()


class ExperimentRun(TrainingRun):
    """Archived update math plus extension metadata, scheduling and gradient logs."""
    def __init__(self, *args, extension, policy, **kwargs):
        self.extension, self.policy = extension, policy
        self.gradient_rows = []
        super().__init__(*args, **kwargs)
        if policy['name'] == 'plateau':
            warmup = min(max(0, self.planned_steps - 1), math.ceil(self.config.warmup * self.planned_steps))
            self.scheduler = WarmupPlateau(self.optimizer, warmup_steps=warmup, peak_lr=self.config.lr,
                **{k: policy[k] for k in ('patience', 'factor', 'min_delta', 'min_lr', 'max_reductions')})

    def save(self, name, *, val_loss=None, epoch_complete=False):
        state = {'model': self.model.state_dict(), 'optimizer': self.optimizer.state_dict(),
            'scheduler': self.scheduler.state_dict(), 'manifest_sha256': self.digest,
            'model_config': asdict(self.model_config), 'train_config': asdict(self.config),
            'epoch': self.epoch, 'epoch_batches': self.epoch_batches, 'epoch_complete': epoch_complete,
            'steps': self.steps, 'batches_seen': self.batches, 'parameters': self.parameters,
            'validation_loss': val_loss, 'planned_steps': self.planned_steps,
            'model_extension': self.extension, 'schedule_policy': self.policy}
        with atomic_path(self.output / name) as temporary:
            torch.save(state, temporary)

    def validate(self, events, check_stop):
        result = super().validate(events, check_stop)
        if isinstance(self.scheduler, WarmupPlateau):
            self.scheduler.observe(result)
        return result

    def update_batch(self, batch):
        # Same event-mean objective/microbatch weighting as TrainingRun.update_batch.
        if not batch or not any(event.has_positive for event in batch):
            return 0.
        self.optimizer.zero_grad(set_to_none=True)
        value = 0.
        for start in range(0, len(batch), self.config.microbatch):
            part = batch[start:start + self.config.microbatch]
            if not any(event.has_positive for event in part):
                continue
            loss = self.batch_loss(part)
            weight = len(part) / len(batch)
            detached = float(loss.detach().item())
            if not math.isfinite(detached):
                raise ValueError('Non-finite training loss')
            (loss * weight).backward()
            value += detached * weight
        sample = self.steps == 0 or (self.steps + 1) % 100 == 0
        norms = {}
        if sample:
            for i, block in enumerate(self.model.blocks):
                norms[f'block_{i}_gradient_norm'] = math.sqrt(sum(float(p.grad.detach().float().square().sum())
                    for p in block.parameters() if p.grad is not None))
        total = torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.grad_clip, error_if_nonfinite=True)
        lr = self.optimizer.param_groups[0]['lr']
        self.optimizer.step()
        self.scheduler.step()
        self.steps += 1
        if sample:
            self.gradient_rows.append({'step': self.steps, 'epoch': self.epoch, 'lr': lr,
                'gradient_norm_before_clip': float(total), 'clipped': bool(total > self.config.grad_clip), **norms})
            write_csv(self.output / 'gradient_diagnostics.csv', self.gradient_rows)
        return value

    def train_epoch(self, *args, **kwargs):
        row = super().train_epoch(*args, **kwargs)
        row.update({'next_update_lr': self.optimizer.param_groups[0]['lr'],
            'plateau_reductions': self.scheduler.reductions if isinstance(self.scheduler, WarmupPlateau) else 0,
            'early_stop': self.should_stop})
        write_csv(self.output / 'loss_curve.csv', self.curves)
        return row

    @property
    def should_stop(self):
        return isinstance(self.scheduler, WarmupPlateau) and self.scheduler.stop

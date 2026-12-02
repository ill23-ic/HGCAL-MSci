"""Synthetic overlapping-shower generator for CPU tests and ceiling studies.

Not a detector simulation: each shower is a set of layer-cluster-like points along a
straight axis through 47 pseudo-layers with a longitudinal energy profile and a
Gaussian transverse spread. A controllable fraction of points are 'mixed' (energy from
two showers; dominant label assigned) to emulate the layer-cluster bottleneck.
"""
from __future__ import annotations

import numpy as np

from .contract import Event

N_LAYERS = 47
LAYER_Z = np.linspace(320.0, 520.0, N_LAYERS)  # cm, HGCAL-like depth range


def make_event(rng: np.random.Generator, n_showers: int = 3, separation: float = 6.0,
               sigma_t: float = 1.5, points_per_layer: int = 3, mixed_fraction: float = 0.0,
               unknown_fraction: float = 0.0, event_id: tuple = (1, 1, 0)) -> Event:
    axes = rng.normal(0.0, separation, size=(n_showers, 2))
    energies = rng.uniform(30.0, 300.0, size=n_showers)
    xs, ys, zs, es, ls, src = [], [], [], [], [], []
    for s in range(n_showers):
        depth = rng.uniform(5, 20)
        profile = np.exp(-0.5 * ((np.arange(N_LAYERS) - depth) / 6.0) ** 2)
        profile /= profile.sum()
        for layer in range(N_LAYERS):
            e_layer = energies[s] * profile[layer]
            if e_layer < 0.05:
                continue
            k = points_per_layer
            frac = rng.dirichlet(np.ones(k))
            off = rng.normal(0.0, sigma_t, size=(k, 2))
            xs.extend(axes[s, 0] + off[:, 0]); ys.extend(axes[s, 1] + off[:, 1])
            zs.extend([LAYER_Z[layer]] * k); es.extend(e_layer * frac); ls.extend([layer] * k); src.extend([s] * k)
    xyz = np.column_stack([xs, ys, zs]).astype(np.float32)
    energy = np.asarray(es, dtype=np.float32)
    labels = np.asarray(src, dtype=np.int64)
    layer = np.asarray(ls, dtype=np.int64)
    n = len(energy)
    # mixed points: merge a point with a neighbour of another shower in the same layer
    e_by_label = np.zeros((n, n_showers), dtype=np.float32)
    e_by_label[np.arange(n), labels] = energy
    if mixed_fraction > 0 and n_showers > 1:
        n_mix = int(mixed_fraction * n)
        for i in rng.choice(n, size=n_mix, replace=False):
            cands = np.nonzero((layer == layer[i]) & (labels != labels[i]))[0]
            if cands.size == 0:
                continue
            j = cands[np.argmin(np.linalg.norm(xyz[cands, :2] - xyz[i, :2], axis=1))]
            share = rng.uniform(0.1, 0.9) * energy[j]
            e_by_label[i, labels[j]] += share
            e_by_label[j, labels[j]] -= share
            energy[i] += share; energy[j] -= share
            labels[i] = int(np.argmax(e_by_label[i]))
    if unknown_fraction > 0:
        labels[rng.random(n) < unknown_fraction] = -1
    keep = energy > 0
    ev = Event(xyz[keep], energy[keep], labels[keep], event_id, layer[keep],
               meta={"n_gen": n_showers, "gen_energy": energies.tolist(), "e_by_label": e_by_label[keep]})
    return ev


def make_dataset(n_events: int, seed: int = 0, **kwargs) -> list[Event]:
    rng = np.random.default_rng(seed)
    events = [make_event(rng, event_id=(1, 1, i), n_showers=int(rng.integers(2, 6)), **kwargs) for i in range(n_events)]
    for i, e in enumerate(events):  # stable in-memory identity (see data/manifest.py); not a file
        e.meta.update(source=f"synthetic(seed={seed})", record_index=i, event_key=f"synthetic(seed={seed})#{i}@1/1/{i}")
    return events

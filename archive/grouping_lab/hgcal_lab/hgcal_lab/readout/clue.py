"""Hard CLUE (Rovere et al. 2020) in any dimension, NumPy, deterministic.

Per point i with weight w_i:
  rho_i   = sum_{j: d_ij < dc} w_j  (including itself)
  delta_i = distance to nearest point with higher density (ties broken by index:
            j is 'higher' if rho_j > rho_i, or rho_j == rho_i and j < i)
  seed    : rho_i >= rhoc and delta_i >= seed_distance (default dc)
  outlier : rho_i <  rhoc and delta_i >  outlier_distance (default dc) -> label -1
  follower: label of its nearest-higher, resolved by following the chain.
Points that are neither seed nor outlier but whose chain ends at an outlier get -1.
"""
from __future__ import annotations

import numpy as np


def clue(points: np.ndarray, weights: np.ndarray | None = None, *, dc: float, rhoc: float,
         seed_distance: float | None = None, outlier_distance: float | None = None) -> np.ndarray:
    x = np.asarray(points, dtype=np.float64)
    n = x.shape[0]
    if n == 0:
        return np.zeros(0, dtype=np.int64)
    w = np.ones(n) if weights is None else np.asarray(weights, dtype=np.float64)
    if w.shape != (n,) or (w < 0).any():
        raise ValueError("weights must be (N,) and non-negative")
    seed_distance = dc if seed_distance is None else seed_distance
    outlier_distance = dc if outlier_distance is None else outlier_distance
    d = np.sqrt(((x[:, None, :] - x[None, :, :]) ** 2).sum(-1))
    rho = ((d < dc) * w[None, :]).sum(1)
    idx = np.arange(n)
    higher = (rho[None, :] > rho[:, None]) | ((rho[None, :] == rho[:, None]) & (idx[None, :] < idx[:, None]))
    d_h = np.where(higher, d, np.inf)
    nearest_higher = d_h.argmin(1)
    delta = d_h[idx, nearest_higher]
    has_higher = np.isfinite(delta)
    nearest_higher = np.where(has_higher, nearest_higher, -1)
    is_seed = (rho >= rhoc) & (delta >= seed_distance)
    is_outlier = (rho < rhoc) & (delta > outlier_distance)
    labels = np.full(n, -2, dtype=np.int64)
    labels[is_outlier] = -1
    seeds = np.nonzero(is_seed)[0]
    labels[seeds] = np.arange(len(seeds))
    # resolve followers in decreasing-density order so parents are labelled first
    for i in sorted(idx, key=lambda k: (-rho[k], k)):
        if labels[i] != -2:
            continue
        p = nearest_higher[i]
        labels[i] = labels[p] if p >= 0 and labels[p] != -2 else -1
    return labels

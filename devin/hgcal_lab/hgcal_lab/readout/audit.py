"""Audit harness for ANY soft-clustering callable f(x, w) -> object with root_prob/coassignment/noise/hard_labels."""
from __future__ import annotations

import time

import numpy as np
import torch

from .clue import clue


def audit(fn, x: torch.Tensor, w: torch.Tensor, *, dc: float, rhoc: float, fd_eps: float = 1e-3) -> dict:
    """fn(x, w, tags=None) -> result. Tags carry node identity so tie-breaking is permutation-consistent
    (as the supplied baseline does with its ``tags`` argument); without them a relaxation that breaks
    density ties by position is NOT permutation invariant, by construction."""
    x = x.detach().clone().double().requires_grad_(True)
    w = w.detach().clone().double().requires_grad_(True)
    t0 = time.perf_counter()
    tags = torch.arange(x.shape[0], dtype=x.dtype)
    res = fn(x, w, tags=tags)
    elapsed = time.perf_counter() - t0
    R, C = res.root_prob, res.coassignment
    report = {
        "n": int(x.shape[0]), "seconds": elapsed,
        "rows_sum_to_one": float((R.sum(1) - 1).abs().max().detach()),
        "coassignment_in_unit_interval": bool(((C >= -1e-9) & (C <= 1 + 1e-9)).all()),
        "coassignment_symmetric": float((C - C.T).abs().max().detach()),
        "noise_in_unit_interval": bool(((res.noise >= -1e-9) & (res.noise <= 1 + 1e-9)).all()),
    }
    loss = C.triu(1).sum()
    gx, gw = torch.autograd.grad(loss, (x, w))
    report["grad_finite"] = bool(torch.isfinite(gx).all() and torch.isfinite(gw).all())
    report["grad_norm_x"] = float(gx.norm())
    # finite-difference check on one coordinate
    i, j = 0, 0
    with torch.no_grad():
        xp = x.clone(); xp[i, j] += fd_eps
        xm = x.clone(); xm[i, j] -= fd_eps
        fd = (fn(xp, w, tags=tags).coassignment.triu(1).sum() - fn(xm, w, tags=tags).coassignment.triu(1).sum()) / (2 * fd_eps)
    report["fd_vs_autograd_abs_diff"] = float((fd - gx[i, j]).abs())
    report["fd_vs_autograd_rel_diff"] = float((fd - gx[i, j]).abs() / (gx[i, j].abs() + 1e-12))
    # soft -> hard gap vs hard CLUE
    hard = clue(x.detach().numpy(), w.detach().numpy(), dc=dc, rhoc=rhoc)
    soft = res.hard_labels().numpy()
    report["hard_clue_groups"] = int(len(set(hard[hard >= 0])))
    report["soft_hard_groups"] = int(len(set(soft[soft >= 0])))
    report["soft_vs_hard_pair_agreement"] = float(np.mean((hard[:, None] == hard[None, :]) == (soft[:, None] == soft[None, :])))
    # permutation invariance
    perm = torch.randperm(x.shape[0])
    with torch.no_grad():
        Cp = fn(x[perm], w[perm], tags=tags[perm]).coassignment
    report["permutation_invariance_max_diff"] = float((Cp - C[perm][:, perm]).abs().max().detach())
    return report


def timing_scan(fn, sizes=(64, 128, 256, 512), dim: int = 8, seed: int = 0) -> list[dict]:
    g = torch.Generator().manual_seed(seed)
    rows = []
    for n in sizes:
        x = torch.randn(n, dim, generator=g, dtype=torch.float64)
        w = torch.ones(n, dtype=torch.float64)
        t0 = time.perf_counter(); fn(x, w, tags=None); t1 = time.perf_counter()
        rows.append({"n": n, "seconds": t1 - t0, "dense_entries": n * n})
    return rows

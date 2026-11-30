"""Minimal differentiable CLUE relaxation — my own re-derivation, NOT the supplied CLUEEEE code.

Soft density  rho_i = sum_j w_j * sigmoid((dc - d_ij)/t_s)              (self included)
Higher gate   H_ij  = sigmoid((rho_j - rho_i)/t_r) * sigmoid((dc - d_ij)/t_s), j != i
Stop prob     s_i   = prod_j (1 - H_ij)  (clamped >= floor): a point is a root only if nothing is higher & near
Routing       P_ij  = (1 - s_i) * H_ij softmax_j(-d_ij/t_n) / sum_j H_ij softmax_j(-d_ij/t_n)
Seed-ness     q_i   = sigmoid((rho_i - rhoc)/t_r)
Absorbing chain: M = P (transient->transient); A = (I - M)^-1 gives expected visits; the probability that
point i's chain ends at root r is  R_ir = A_ir * s_r.  Coassignment C_ij = sum_r R_ir R_jr * q_r ;
noise_i = sum_r R_ir (1 - q_r).  All differentiable in coordinates, weights, dc, rhoc.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class SoftResult:
    root_prob: torch.Tensor   # (N, N) R_ir
    seed_prob: torch.Tensor   # (N,) q_r
    density: torch.Tensor     # (N,)

    @property
    def coassignment(self) -> torch.Tensor:
        return (self.root_prob * self.seed_prob[None, :]) @ self.root_prob.T

    @property
    def noise(self) -> torch.Tensor:
        return self.root_prob @ (1 - self.seed_prob)

    def hard_labels(self) -> torch.Tensor:
        root = self.root_prob.argmax(1)
        labels = torch.full_like(root, -1)
        seeds = torch.unique(root[self.seed_prob[root] >= 0.5])
        for k, r in enumerate(seeds.tolist()):
            labels[(root == r) & (self.seed_prob[root] >= 0.5)] = k
        return labels


def soft_clue(x: torch.Tensor, w: torch.Tensor | None = None, *, dc, rhoc, t_s: float = 0.1,
              t_r: float = 0.02, t_n: float = 0.1, floor: float = 1e-3, tie_break: float = 0.2,
              tags: torch.Tensor | None = None) -> SoftResult:
    n = x.shape[0]
    w = torch.ones(n, dtype=x.dtype, device=x.device) if w is None else w
    eps = torch.finfo(x.dtype).eps
    d = ((x[:, None, :] - x[None, :, :]) ** 2).sum(-1).add(eps ** 2).sqrt()
    near = torch.sigmoid((dc - d) / t_s)
    rho = near @ w
    tags = torch.arange(n, dtype=x.dtype, device=x.device) if tags is None else tags.to(x.dtype)
    rank = rho + tie_break * tags / (1 + tags.abs().amax())   # strict ordering for density ties (as hard CLUE uses index)
    off = 1 - torch.eye(n, dtype=x.dtype, device=x.device)
    higher = torch.sigmoid((rank[None, :] - rank[:, None]) / t_r) * near * off
    logits = (-d / t_n).masked_fill(off == 0, float("-inf"))
    soft_nearest = torch.softmax(logits, dim=1) if n > 1 else torch.zeros_like(d)
    eligible = higher
    # a point stops (is a root candidate) only if NO neighbour is eligible: prod_j (1 - eligible_ij)
    stop = torch.log1p(-(1 - eps) * eligible).sum(1).exp().clamp_min(floor)
    route = eligible * soft_nearest
    P = route / route.sum(1, keepdim=True).clamp_min(eps) * (1 - stop)[:, None]
    eye = torch.eye(n, dtype=x.dtype, device=x.device)
    A = torch.linalg.solve(eye - P, eye)
    root_prob = A * stop[None, :]
    seed_prob = torch.sigmoid((rho - rhoc) / t_r)
    return SoftResult(root_prob, seed_prob, rho)

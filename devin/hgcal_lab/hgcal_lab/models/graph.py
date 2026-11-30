"""Per-event kNN graph utilities (pure torch)."""
from __future__ import annotations

import torch


def knn_indices(x: torch.Tensor, k: int, exclude_self: bool = True) -> torch.Tensor:
    """Return (N, k') neighbour indices within ONE event in Euclidean space of ``x``.

    k' = min(k, N-1). No cross-event edges can arise because the caller passes a single event.
    """
    n = x.shape[0]
    k = min(k, n - 1 if exclude_self else n)
    if k <= 0:
        return torch.zeros((n, 0), dtype=torch.long, device=x.device)
    d = torch.cdist(x, x)
    if exclude_self:
        d = d.masked_fill(torch.eye(n, device=x.device, dtype=torch.bool), float("inf"))
    return d.topk(k, largest=False).indices

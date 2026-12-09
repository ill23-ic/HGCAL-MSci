"""Local (kNN) multi-head attention encoder — the transformer route.

Each node attends only to its k nearest neighbours in graph coordinates (plus itself),
with a learned relative-position bias from (x_j - x_i) as in Point Transformer /
PCT-style local embeddings. Same input/head/output shape as the EdgeConv encoder so the
two differ only in the message-passing operator.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn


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


class LocalAttentionBlock(nn.Module):
    def __init__(self, hidden: int, heads: int, dropout: float):
        super().__init__()
        if hidden % heads:
            raise ValueError("hidden must be divisible by heads")
        self.heads, self.dh = heads, hidden // heads
        self.qkv = nn.Linear(hidden, 3 * hidden)
        self.pos = nn.Sequential(
            nn.Linear(3, hidden), nn.ELU(), nn.Linear(hidden, heads)
        )
        self.proj = nn.Linear(hidden, hidden)
        self.norm1, self.norm2 = nn.LayerNorm(hidden), nn.LayerNorm(hidden)
        self.ff = nn.Sequential(
            nn.Linear(hidden, 2 * hidden),
            nn.ELU(),
            nn.Dropout(dropout),
            nn.Linear(2 * hidden, hidden),
        )
        self.drop = nn.Dropout(dropout)

    def forward(
        self, h: torch.Tensor, pos: torch.Tensor, nbr: torch.Tensor
    ) -> torch.Tensor:
        n = h.shape[0]
        idx = torch.cat(
            [torch.arange(n, device=h.device)[:, None], nbr], dim=1
        )  # self + neighbours
        q, k, v = self.qkv(self.norm1(h)).chunk(3, dim=-1)
        q = q.view(n, self.heads, self.dh)
        k = k[idx].view(n, idx.shape[1], self.heads, self.dh)
        v = v[idx].view(n, idx.shape[1], self.heads, self.dh)
        bias = self.pos(pos[idx] - pos[:, None, :])  # (N, k+1, heads)
        logits = torch.einsum("nhd,nkhd->nkh", q, k) / math.sqrt(self.dh) + bias
        attn = self.drop(logits.softmax(dim=1))
        out = torch.einsum("nkh,nkhd->nhd", attn, v).reshape(n, -1)
        h = h + self.drop(self.proj(out))
        return h + self.ff(self.norm2(h))


class LocalAttentionEncoder(nn.Module):
    def __init__(
        self,
        in_dim: int = 4,
        hidden: int = 64,
        layers: int = 3,
        heads: int = 4,
        k: int = 16,
        head_dim: int = 32,
        embedding_dim: int = 16,
        dropout: float = 0.1,
        normalize_output: bool = True,
    ):
        super().__init__()
        self.k = k
        self.normalize_output = normalize_output
        self.encoder = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.ELU(), nn.Linear(hidden, hidden), nn.ELU()
        )
        self.blocks = nn.ModuleList(
            [LocalAttentionBlock(hidden, heads, dropout) for _ in range(layers)]
        )
        self.head = nn.Sequential(
            nn.Linear(hidden, head_dim), nn.ELU(), nn.Dropout(dropout)
        )
        self.out = nn.Linear(head_dim, embedding_dim)

    def forward(self, features: torch.Tensor, graph_xyz: torch.Tensor) -> torch.Tensor:
        nbr = knn_indices(graph_xyz, self.k)
        h = self.encoder(features)
        for block in self.blocks:
            h = block(h, graph_xyz, nbr)
        z = self.out(self.head(h))
        return F.normalize(z, dim=1) if self.normalize_output else z

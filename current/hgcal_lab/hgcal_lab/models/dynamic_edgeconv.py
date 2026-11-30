"""DynamicEdgeConv encoder in the CML-v2 shape (independent implementation).

EdgeConv (Wang et al. 2019): h'_i = max_{j in N_k(i)} MLP([h_i, h_j - h_i]).
Dynamic: N_k(i) is recomputed from the CURRENT layer input features (Euclidean kNN)
before every EdgeConv layer. ``static_graph=True`` is the fixed-physical-kNN control:
neighbours are computed once from ``graph_xyz`` and reused by every layer.
Shape per CML v2: input MLP -> 64 (ELU); 3 EdgeConv layers; 32-d head with dropout; linear
to ``embedding_dim`` (16 in the paper, 8 in the supplied baseline); l2-normalised output.
"""
from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F

from .graph import knn_indices


class EdgeConv(nn.Module):
    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(2 * in_dim, out_dim), nn.ELU(), nn.Linear(out_dim, out_dim), nn.ELU())

    def forward(self, h: torch.Tensor, nbr: torch.Tensor) -> torch.Tensor:
        if nbr.shape[1] == 0:
            return self.mlp(torch.cat([h, torch.zeros_like(h)], dim=1))
        hj = h[nbr]                                   # (N, k, D)
        hi = h[:, None, :].expand_as(hj)
        msg = self.mlp(torch.cat([hi, hj - hi], dim=-1))
        return msg.max(dim=1).values


class DynamicEdgeConvEncoder(nn.Module):
    def __init__(self, in_dim: int = 4, hidden: int = 64, layers: int = 3, k: int = 24,
                 head_dim: int = 32, embedding_dim: int = 16, dropout: float = 0.1,
                 static_graph: bool = False):
        super().__init__()
        self.k, self.static_graph = k, static_graph
        self.encoder = nn.Sequential(nn.Linear(in_dim, hidden), nn.ELU(), nn.Linear(hidden, hidden), nn.ELU())
        self.convs = nn.ModuleList([EdgeConv(hidden, hidden) for _ in range(layers)])
        self.head = nn.Sequential(nn.Linear(hidden * (layers + 1), head_dim), nn.ELU(), nn.Dropout(dropout))
        self.out = nn.Linear(head_dim, embedding_dim)
        self.last_neighbours: list[torch.Tensor] = []

    def forward(self, features: torch.Tensor, graph_xyz: torch.Tensor | None = None) -> torch.Tensor:
        h = self.encoder(features)
        skips = [h]
        self.last_neighbours = []
        static = knn_indices(graph_xyz, self.k) if self.static_graph else None
        for conv in self.convs:
            nbr = static if static is not None else knn_indices(h, self.k)
            self.last_neighbours.append(nbr)
            h = conv(h, nbr)
            skips.append(h)
        z = self.out(self.head(torch.cat(skips, dim=1)))
        return F.normalize(z, dim=1)

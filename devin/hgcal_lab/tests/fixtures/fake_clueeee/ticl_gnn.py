"""SYNTHETIC stand-in exposing only the interface hgcal_lab infers from train.py. It is NOT the supplied
CLUEEEE code and shares no logic with it; it exists so the adapter boundary can be exercised without
third-party source. Any numbers it produces are meaningless."""
from dataclasses import dataclass

import torch


@dataclass
class TrainConfig:
    embedding_dim: int = 8
    contrastive_mode: str = "provided"
    lambda_clue: float = 1.0
    lambda_noise: float = 0.1
    learnable_clue: bool = False
    seed: int = 0


class _Soft:
    def __init__(self, labels):
        self._labels = labels

    def hard_labels(self):
        return self._labels


class TICLGraphTransformer(torch.nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.lin = torch.nn.Linear(4, cfg.embedding_dim)

    def forward(self, features, graph_xyz):
        return torch.nn.functional.normalize(self.lin(features), dim=1)

    def clue(self, z, weights, tags=None):
        return _Soft(torch.zeros(z.shape[0], dtype=torch.long))

"""Benchmark Transformer with GeoTransformer-style pseudorapidity and azimuth inputs.

The pinned benchmark blocks are reused unchanged. Only the input features and the
columns that drive the pairwise geometry bias differ from ``models.Encoder``.
"""

import torch
from models import Block, GeometryBias, ModelConfig
from torch import Tensor, nn

BENCHMARK_XYZ_SCALE = 300.0
INPUT_FEATURES = ("x/300", "y/300", "z/300", "log1p(E)", "eta", "sin_phi", "cos_phi")
GEOMETRY_FEATURES = ("x/300", "y/300", "z/300", "eta", "sin_phi", "cos_phi")


def eta_phi_features(features: Tensor) -> Tensor:
    """Append eta, sin(phi) and cos(phi) to the benchmark's four per-LC features."""
    xyz = features[..., :3] * BENCHMARK_XYZ_SCALE
    rho = torch.linalg.vector_norm(xyz[..., :2], dim=-1).clamp_min(
        torch.finfo(features.dtype).eps
    )
    phi = torch.atan2(xyz[..., 1], xyz[..., 0])
    eta = torch.asinh(xyz[..., 2] / rho)

    return torch.cat((features, torch.stack((eta, phi.sin(), phi.cos()), -1)), -1)


class EtaPhiGeometryBias(GeometryBias):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__(config)
        self.mlp[0] = nn.Linear(len(GEOMETRY_FEATURES), config.geometry_hidden)


class EtaPhiTransformer(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        if config.kind != "transformer":
            raise ValueError("EtaPhiTransformer uses the global-attention block")

        self.stem = nn.Sequential(
            nn.Linear(len(INPUT_FEATURES), config.width),
            nn.GELU(),
            nn.Linear(config.width, config.width),
        )
        self.blocks = nn.ModuleList(Block(config) for _ in range(config.layers))
        self.head = nn.Sequential(
            nn.LayerNorm(config.width), nn.Linear(config.width, config.output_dim)
        )
        self.geometry = EtaPhiGeometryBias(config) if config.geometry_bias else None
        self.register_buffer(
            "geometry_index",
            torch.tensor(
                [INPUT_FEATURES.index(name) for name in GEOMETRY_FEATURES],
                dtype=torch.long,
            ),
            persistent=False,
        )

    def forward(self, features: Tensor, padding: Tensor) -> Tensor:
        inputs = eta_phi_features(features)
        hidden = self.stem(inputs).masked_fill(padding[..., None], 0)
        if hidden.shape[1]:
            attention_bias = (
                None
                if self.geometry is None
                else self.geometry(inputs[..., self.geometry_index])
            )
            for block in self.blocks:
                hidden = block(hidden, padding, attention_bias)

        return self.head(hidden).masked_fill(padding[..., None], 0)

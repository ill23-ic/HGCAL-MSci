"""Benchmark Transformer with GeoTransformer-style inputs and pairwise attention biases.

The pinned benchmark blocks are reused unchanged. Only the input features and the
pairwise geometry bias differ from ``models.Encoder``:

- inputs ``eta-phi`` append eta, sin(phi) and cos(phi); ``benchmark`` keeps the four;
- bias ``eta-phi`` learns from differences of x, y, z, eta, sin(phi) and cos(phi);
  ``euclidean`` learns from the 3D distance between LCs; ``none`` has no bias.
"""

import torch
from models import Block, GeometryBias, ModelConfig
from torch import Tensor, nn

BENCHMARK_XYZ_SCALE = 300.0
BENCHMARK_FEATURES = ("x/300", "y/300", "z/300", "log1p(E)")
INPUT_FEATURES = (*BENCHMARK_FEATURES, "eta", "sin_phi", "cos_phi")
INPUT_SETS = {"eta-phi": INPUT_FEATURES, "benchmark": BENCHMARK_FEATURES}
GEOMETRY_FEATURES = ("x/300", "y/300", "z/300", "eta", "sin_phi", "cos_phi")
BIAS_KINDS = ("eta-phi", "euclidean", "none")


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


class EuclideanGeometryBias(GeometryBias):
    """Per-head bias learned from the 3D distance |r_i - r_j| between LCs (x/300 units)."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__(config)
        self.mlp[0] = nn.Linear(1, config.geometry_hidden)

    def pairwise(self, queries: Tensor, keys: Tensor) -> Tensor:
        distance = torch.linalg.vector_norm(
            queries[:, :, None, :] - keys[:, None, :, :], dim=-1, keepdim=True
        )

        return self.mlp(distance).permute(0, 3, 1, 2)


def resolve_bias(config: ModelConfig, bias: str | None) -> str:
    resolved = bias or ("eta-phi" if config.geometry_bias else "none")
    if resolved not in BIAS_KINDS:
        raise ValueError(f"Unknown bias {resolved!r}; choose from {BIAS_KINDS}")
    if config.geometry_bias != (resolved != "none"):
        raise ValueError(
            f"geometry_bias={config.geometry_bias} contradicts bias {resolved!r}"
        )

    return resolved


class EtaPhiTransformer(nn.Module):
    def __init__(
        self,
        config: ModelConfig,
        inputs: str = "eta-phi",
        bias: str | None = None,
    ) -> None:
        super().__init__()
        if config.kind != "transformer":
            raise ValueError("EtaPhiTransformer uses the global-attention block")
        if inputs not in INPUT_SETS:
            raise ValueError(
                f"Unknown inputs {inputs!r}; choose from {tuple(INPUT_SETS)}"
            )

        self.inputs = inputs
        self.bias = resolve_bias(config, bias)
        self.stem = nn.Sequential(
            nn.Linear(len(INPUT_SETS[inputs]), config.width),
            nn.GELU(),
            nn.Linear(config.width, config.width),
        )
        self.blocks = nn.ModuleList(Block(config) for _ in range(config.layers))
        self.head = nn.Sequential(
            nn.LayerNorm(config.width), nn.Linear(config.width, config.output_dim)
        )
        geometry_classes = {
            "eta-phi": EtaPhiGeometryBias,
            "euclidean": EuclideanGeometryBias,
        }
        self.geometry = (
            geometry_classes[self.bias](config)
            if self.bias in geometry_classes
            else None
        )
        self.register_buffer(
            "geometry_index",
            torch.tensor(
                [INPUT_FEATURES.index(name) for name in GEOMETRY_FEATURES],
                dtype=torch.long,
            ),
            persistent=False,
        )

    def geometry_inputs(self, features: Tensor, derived: Tensor) -> Tensor:
        if self.bias == "euclidean":
            return features[..., :3]

        return derived[..., self.geometry_index]

    def forward(self, features: Tensor, padding: Tensor) -> Tensor:
        derived = eta_phi_features(features)
        inputs = derived if self.inputs == "eta-phi" else features
        hidden = self.stem(inputs).masked_fill(padding[..., None], 0)
        if hidden.shape[1]:
            attention_bias = (
                None
                if self.geometry is None
                else self.geometry(self.geometry_inputs(features, derived))
            )
            for block in self.blocks:
                hidden = block(hidden, padding, attention_bias)

        return self.head(hidden).masked_fill(padding[..., None], 0)

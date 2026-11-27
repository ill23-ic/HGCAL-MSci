"""Shared pre-norm encoder with global attention or CML-style DynamicEdgeConv."""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


@dataclass(frozen=True)
class ModelConfig:
    kind: str
    width: int = 128
    layers: int = 3
    heads: int = 8
    k: int = 24
    output_dim: int = 3
    ffn_multiplier: int = 2
    dropout: float = 0.1
    geometry_bias: bool = False
    geometry_hidden: int = 32
    geometry_chunk_size: int = 256


class GeometryBias(nn.Module):
    """Learn one attention bias per head from scaled XYZ differences."""

    def __init__(self, config):
        super().__init__()
        self.chunk_size = config.geometry_chunk_size
        self.mlp = nn.Sequential(
            nn.Linear(3, config.geometry_hidden), nn.SiLU(),
            nn.Linear(config.geometry_hidden, config.heads),
        )
        # Start with the same attention scores as the reference model.
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def pairwise(self, queries, keys):
        difference = queries[:, :, None, :] - keys[:, None, :, :]
        return self.mlp(difference).permute(0, 3, 1, 2)

    def forward(self, coordinates):
        chunks = []
        for start in range(0, coordinates.shape[1], self.chunk_size):
            queries = coordinates[:, start:start + self.chunk_size]
            if self.training and torch.is_grad_enabled():
                bias = checkpoint(self.pairwise, queries, coordinates, use_reentrant=False)
            else:
                bias = self.pairwise(queries, coordinates)
            chunks.append(bias)
        return torch.cat(chunks, dim=2)


class GlobalAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.attn = nn.MultiheadAttention(config.width, config.heads, batch_first=True)

    def forward(self, hidden, padding, attention_bias=None):
        # An empty event gets one dummy key to keep the attention softmax finite.
        keys = padding.clone()
        keys[:, 0] &= ~padding.all(dim=1)
        if attention_bias is not None:
            mask = attention_bias.to(hidden.dtype).masked_fill(keys[:, None, None, :], -torch.inf)
            return self.attn(hidden, hidden, hidden, attn_mask=mask.flatten(0, 1), need_weights=False)[0]
        return self.attn(hidden, hidden, hidden, key_padding_mask=keys, need_weights=False)[0]


def knn(hidden, padding, k):
    """Return indices and an edge mask, including when there are fewer than k neighbours."""
    with torch.no_grad(), torch.autocast(device_type=hidden.device.type, enabled=False):
        points = hidden.float()
        distances = torch.cdist(points, points)
        self_edge = torch.eye(points.shape[1], dtype=torch.bool, device=points.device)
        invalid = self_edge | padding[:, :, None] | padding[:, None, :]
        distances.masked_fill_(invalid, torch.inf)
        values, indices = distances.topk(min(k, points.shape[1] - 1), dim=-1, largest=False)
        return indices, values.isfinite()


class DynamicEdgeConv(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.k = config.k
        self.message = nn.Sequential(
            nn.Linear(2 * config.width, config.width), nn.ELU(),
            nn.Linear(config.width, config.width),
        )

    def forward(self, hidden, padding):
        if hidden.shape[1] < 2:
            return torch.zeros_like(hidden)
        indices, valid = knn(hidden, padding, self.k)
        batch = torch.arange(len(hidden), device=hidden.device)[:, None, None]
        neighbours = hidden[batch, indices]
        centers = hidden.unsqueeze(2).expand_as(neighbours)
        messages = self.message(torch.cat([centers, neighbours - centers], dim=-1))
        pooled = messages.masked_fill(~valid[..., None], -torch.inf).amax(dim=2)
        return F.elu(pooled.masked_fill(~valid.any(dim=-1, keepdim=True), 0))


class Block(nn.Module):
    def __init__(self, config):
        super().__init__()
        width = config.width
        self.mix_norm = nn.LayerNorm(width)
        self.mixer = {"transformer": GlobalAttention, "edgeconv": DynamicEdgeConv}[config.kind](config)
        self.ffn_norm = nn.LayerNorm(width)
        self.ffn = nn.Sequential(
            nn.Linear(width, width * config.ffn_multiplier), nn.GELU(),
            nn.Dropout(config.dropout), nn.Linear(width * config.ffn_multiplier, width),
        )
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, hidden, padding, attention_bias=None):
        normalized = self.mix_norm(hidden)
        if attention_bias is None:
            mixed = self.mixer(normalized, padding)
        else:
            mixed = self.mixer(normalized, padding, attention_bias)
        hidden = hidden + self.dropout(mixed)
        hidden = hidden + self.dropout(self.ffn(self.ffn_norm(hidden)))
        return hidden.masked_fill(padding[..., None], 0)


class Encoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Linear(4, config.width), nn.GELU(), nn.Linear(config.width, config.width),
        )
        self.blocks = nn.ModuleList(Block(config) for _ in range(config.layers))
        self.head = nn.Sequential(nn.LayerNorm(config.width), nn.Linear(config.width, config.output_dim))
        self.geometry = None
        if config.geometry_bias:
            if config.kind != "transformer":
                raise ValueError("Geometry attention bias requires the transformer encoder")
            if config.geometry_hidden < 1 or config.geometry_chunk_size < 1:
                raise ValueError("Geometry hidden width and chunk size must be positive")
            # Keep the paired GNN initialization identical when adding this module.
            with torch.random.fork_rng(devices=[]):
                self.geometry = GeometryBias(config)

    def forward(self, features, padding):
        hidden = self.stem(features).masked_fill(padding[..., None], 0)
        if hidden.shape[1]:
            attention_bias = self.geometry(features[..., :3]) if self.geometry is not None else None
            for block in self.blocks:
                hidden = block(hidden, padding, attention_bias)
        return self.head(hidden).masked_fill(padding[..., None], 0)


def infonce(embeddings, labels, temperature=0.1):
    """Louis's mean over valid anchors followed by the mean over events."""
    # Explicit autocast guard also covers direct callers from a mixed-precision context.
    with torch.autocast(device_type=embeddings.device.type, enabled=False):
        z = F.normalize(embeddings.float(), dim=-1)
        if z.shape[1] < 2:
            return z.sum() * 0
        valid = labels >= 0
        off_diagonal = ~torch.eye(z.shape[1], device=z.device, dtype=torch.bool)
        candidates = valid[:, :, None] & valid[:, None, :] & off_diagonal
        positives = candidates & (labels[:, :, None] == labels[:, None, :])
        logits = (z @ z.transpose(1, 2)) / temperature
        logits = logits.masked_fill(~candidates, torch.finfo(logits.dtype).min)
        log_prob = logits - logits.logsumexp(dim=-1, keepdim=True)
        per_anchor = -log_prob.masked_fill(~positives, 0).sum(dim=-1) / positives.sum(dim=-1).clamp_min(1)
        per_event = per_anchor.sum(dim=-1) / positives.any(dim=-1).sum(dim=-1).clamp_min(1)
        return per_event.mean()

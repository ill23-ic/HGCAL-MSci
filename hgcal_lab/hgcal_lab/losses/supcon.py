"""Supervised contrastive loss (Khosla et al. 2020, Eq. 2) for event-local instance labels.

L = -(1/|V|) sum_{i in V} (1/|P(i)|) sum_{p in P(i)} log( exp(s_ip/τ) / sum_{a != i} exp(s_ia/τ) )
V = anchors with known label and at least one positive; P(i) = same-label, j != i;
the denominator runs over all other KNOWN-label nodes. Unknown (-1) nodes are excluded
from anchors, positives and denominators. Cosine similarity on l2-normalised embeddings.
``mode="provided"`` reproduces the supplied baseline's variant (log of the SUM over
positives, divided by |P(i)|, averaged over all known anchors) for parity checks only.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def supcon_loss(z: torch.Tensor, labels: torch.Tensor, temperature: float = 0.1, mode: str = "khosla") -> torch.Tensor:
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    known = labels >= 0
    z, y = F.normalize(z[known], dim=1), labels[known]
    n = z.shape[0]
    if n < 2:
        return z.sum() * 0
    logits = z @ z.T / temperature
    self_mask = torch.eye(n, dtype=torch.bool, device=z.device)
    pos = (y[:, None] == y[None, :]) & ~self_mask
    counts = pos.sum(1)
    valid = counts > 0
    if not valid.any():
        return z.sum() * 0
    log_den = logits.masked_fill(self_mask, float("-inf")).logsumexp(1)
    if mode == "khosla":
        log_prob = logits - log_den[:, None]
        return -((log_prob * pos).sum(1)[valid] / counts[valid]).mean()
    if mode == "provided":
        log_num = logits[valid].masked_fill(~pos[valid], float("-inf")).logsumexp(1)
        return ((log_den[valid] - log_num) / counts[valid]).sum() / n
    raise ValueError("mode must be 'khosla' or 'provided'")

"""Ward-linkage readout as used by CML v2 (arXiv 2603.23356v2): agglomerative clustering with Ward
linkage on the l2-normalised embedding, cut at an aggregation distance threshold tuned on validation."""

from __future__ import annotations

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage


def ward_readout(z: np.ndarray, threshold: float, *, normalise: bool = True) -> np.ndarray:
    """Return 0-based cluster labels; a single node is its own cluster."""
    z = np.asarray(z, dtype=np.float64)
    if z.ndim != 2 or z.shape[0] == 0:
        raise ValueError("z must be (N, D) with N > 0")
    if threshold <= 0:
        raise ValueError("threshold must be positive")
    if normalise:
        z = z / np.clip(np.linalg.norm(z, axis=1, keepdims=True), 1e-12, None)
    if z.shape[0] == 1:
        return np.zeros(1, dtype=np.int64)
    link = linkage(z, method="ward", metric="euclidean")
    return (fcluster(link, t=threshold, criterion="distance") - 1).astype(np.int64)

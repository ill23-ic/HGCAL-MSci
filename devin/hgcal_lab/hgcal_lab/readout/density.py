"""Paper density readout of Marriott-Clarke et al., CML v2 (arXiv 2603.23356v2, Sec. II "Density-based
readout of metric embeddings", Eq. 8). Independent implementation from the paper text; NOT CLUE.

  d_k(i)      distance from hit i to its k-th nearest neighbour in the (l2-normalised) embedding
  beta_i      = exp(-d_k(i) / tau)                                   (Eq. 8; tau = contrastive temperature)
  centres     candidates with beta_i > t_beta, visited in decreasing beta; a candidate is kept only if it is
              at least t_d from every centre already kept (minimum separation, as in the paper's OC inference)
  assignment  hits within t_d of a centre go to it (nearest centre if several); every remaining hit is
              assigned to its nearest centre  -> the paper readout leaves NO unassigned hits.

Paper choices recorded: k equals the DynamicEdgeConv k (24) "although conceptually independent";
tau = 0.1; t_beta, t_d tuned on an auxiliary set (Table 1). Differences from hard CLUE: density from a
kNN distance, not a weighted count within dc; no outlier class; no follower chains.

Degenerate cases (our policy, the paper does not specify): n == 1 -> single cluster; k >= n -> k = n-1;
no candidate above t_beta -> ``fallback`` = "argmax" (the highest-beta hit seeds one cluster, flagged)
or "unassigned" (all -1). Ties in beta are broken by index (stable sort).
"""
from __future__ import annotations

import numpy as np


# Published thresholds, arXiv:2603.23356v2 Table 1 ("Clustering thresholds"), tuned by the authors on an
# auxiliary optimisation dataset of simulated HITS (not our LC data). delta_agg is the Ward dendrogram cut;
# t_beta / t_d apply to both the density readout (CML) and OC inference. Transcribed 2026-11-05 from the
# arXiv HTML; scale is that of the authors' 16-d embeddings and is NOT transferable to this lab's
# normalised 8-d embeddings without re-tuning on validation.
PAPER_TABLE1 = {
    "EM":    {"CML": {"delta_agg": 8.0,  "t_beta": 0.4, "t_d": 0.45}, "OC": {"delta_agg": 6.75, "t_beta": 0.1, "t_d": 0.25}},
    "HAD":   {"CML": {"delta_agg": 10.0, "t_beta": 0.4, "t_d": 0.45}, "OC": {"delta_agg": 11.0, "t_beta": 0.1, "t_d": 0.35}},
    "Mixed": {"CML": {"delta_agg": 9.5,  "t_beta": 0.4, "t_d": 0.45}, "OC": {"delta_agg": 7.5,  "t_beta": 0.1, "t_d": 0.3}},
}
PAPER_GRAPH_K = 24       # DynamicEdgeConv k, also used for the density estimate in the paper
PAPER_TAU = 0.1          # contrastive temperature reused in Eq. 8


def kth_neighbour_distance(z: np.ndarray, k: int) -> np.ndarray:
    n = z.shape[0]
    if n < 2:
        return np.zeros(n)
    k = int(min(max(k, 1), n - 1))
    d = np.sqrt(np.maximum(((z[:, None, :] - z[None, :, :]) ** 2).sum(-1), 0.0))
    np.fill_diagonal(d, np.inf)
    return np.partition(d, k - 1, axis=1)[:, k - 1]


def density_scores(z: np.ndarray, *, k: int, tau: float, normalise: bool = True) -> np.ndarray:
    z = np.asarray(z, dtype=np.float64)
    if z.ndim != 2 or z.shape[0] == 0:
        raise ValueError("z must be (N, D) with N > 0")
    if tau <= 0:
        raise ValueError("tau must be positive")
    if normalise:
        z = z / np.clip(np.linalg.norm(z, axis=1, keepdims=True), 1e-12, None)
    return np.exp(-kth_neighbour_distance(z, k) / tau)


def density_readout(z: np.ndarray, *, k: int, tau: float, t_beta: float, t_d: float,
                    normalise: bool = True, fallback: str = "argmax", return_info: bool = False):
    """Return 0-based labels (and, optionally, a dict with beta, centres, fallback_used)."""
    z = np.asarray(z, dtype=np.float64)
    if t_d <= 0:
        raise ValueError("t_d must be positive")
    if normalise:
        z = z / np.clip(np.linalg.norm(z, axis=1, keepdims=True), 1e-12, None)
    n = z.shape[0]
    beta = density_scores(z, k=k, tau=tau, normalise=False)
    order = np.argsort(-beta, kind="stable")
    centres: list[int] = []
    for i in order:
        if beta[i] <= t_beta:
            break
        if all(np.linalg.norm(z[i] - z[c]) >= t_d for c in centres):
            centres.append(int(i))
    fallback_used = False
    if not centres:
        fallback_used = True
        if fallback == "argmax":
            centres = [int(order[0])]
        elif fallback == "unassigned":
            labels = np.full(n, -1, dtype=np.int64)
            return (labels, {"beta": beta, "centres": [], "fallback_used": True}) if return_info else labels
        else:
            raise ValueError("fallback must be 'argmax' or 'unassigned'")
    dc = np.linalg.norm(z[:, None, :] - z[None, centres, :], axis=-1)   # (N, C)
    nearest = dc.argmin(1)
    labels = nearest.astype(np.int64)        # within-t_d hits and leftovers both go to the nearest centre
    info = {"beta": beta, "centres": centres, "fallback_used": fallback_used,
            "within_t_d_fraction": float((dc.min(1) < t_d).mean())}
    return (labels, info) if return_info else labels

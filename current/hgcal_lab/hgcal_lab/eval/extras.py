"""Evaluation extras beyond hgcal_eval: paper-style embedding metrics and the LC energy-attribution ceiling."""
from __future__ import annotations

import numpy as np


def recall_at_k(z: np.ndarray, labels: np.ndarray, k: int = 10) -> float:
    """Fraction of a node's k nearest neighbours (cosine) sharing its label; unknown excluded (CML 'R@k')."""
    m = labels >= 0
    z, y = z[m], labels[m]
    n = len(y)
    if n < 2:
        return float("nan")
    k = min(k, n - 1)
    zn = z / np.clip(np.linalg.norm(z, axis=1, keepdims=True), 1e-12, None)
    d = 1 - zn @ zn.T
    np.fill_diagonal(d, np.inf)
    nbr = np.argpartition(d, k - 1, axis=1)[:, :k]
    return float((y[nbr] == y[:, None]).mean())


def contamination_at_k(z: np.ndarray, labels: np.ndarray, k: int = 10) -> float:
    return 1.0 - recall_at_k(z, labels, k)


def energy_attribution_ceiling(e_by_label: np.ndarray) -> dict[str, float]:
    """Upper bound on correctly attributable energy under whole-node hard assignment.

    e_by_label: (N, S) energy of node n from truth shower s. Ceiling = sum_n max_s e_ns / sum e.
    """
    total = float(e_by_label.sum())
    if total <= 0:
        return {"ceiling": float("nan"), "unavoidable_misassignment": float("nan"), "mixed_node_fraction": float("nan")}
    best = float(e_by_label.max(1).sum())
    mixed = float(((e_by_label > 0).sum(1) > 1).mean())
    return {"ceiling": best / total, "unavoidable_misassignment": 1 - best / total, "mixed_node_fraction": mixed}

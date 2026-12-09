"""Cosine ROC AUC of same-shower versus different-shower LC pairs.

sample_pairs() draws up to max_per_class positive (same truth) and negative
(different truth) pairs with a fixed seed; cosine_scores() scores them on unit
embeddings; roc_auc() is the Mann-Whitney AUC with average ranks for ties.
Output key: "cosine_roc_auc" (via summary.summarize).
"""

import numpy as np
from scipy.stats import rankdata

from .validation import choose2


def normalize(embeddings):
    values = np.asarray(embeddings, dtype=np.float64)
    if values.ndim != 2 or not np.isfinite(values).all():
        raise ValueError("Expected finite 2-D embeddings")
    norm = np.linalg.norm(values, axis=1, keepdims=True)
    return np.divide(values, norm, out=np.zeros_like(values), where=norm > 0)


def sample_pairs(labels, max_per_class, seed):
    labels = np.asarray(labels)
    if labels.ndim != 1 or max_per_class < 0:
        raise ValueError("Expected a label vector and nonnegative pair limit")
    known = np.flatnonzero(labels >= 0)
    ordered = known[np.argsort(labels[known], kind="stable")]
    sorted_labels = labels[ordered]
    ends = sorted_labels.searchsorted(sorted_labels, side="right")
    rng = np.random.default_rng(seed)

    def sample(counts, starts):
        cumulative = np.cumsum(counts)
        total = int(cumulative[-1]) if len(cumulative) else 0
        ranks = (
            rng.choice(total, size=min(total, max_per_class), replace=False)
            if total
            else np.empty(0, dtype=int)
        )
        rows = cumulative.searchsorted(ranks, side="right")
        columns = starts[rows] + ranks - (cumulative[rows] - counts[rows])
        return np.column_stack((ordered[rows], ordered[columns]))

    next_row = np.arange(1, len(ordered) + 1)
    return sample(ends - next_row, next_row), sample(len(ordered) - ends, ends)


def cosine_scores(unit_embeddings, pairs):
    left, right = np.asarray(pairs).T
    return np.clip(
        np.einsum("ij,ij->i", unit_embeddings[left], unit_embeddings[right]), -1, 1
    )


def roc_auc(positive, negative):
    n_pos, n_neg = len(positive), len(negative)
    if not n_pos or not n_neg:
        return None
    ranks = rankdata(np.concatenate((positive, negative)), method="average")
    return float((ranks[:n_pos].sum() - choose2(n_pos + 1)) / (n_pos * n_neg))

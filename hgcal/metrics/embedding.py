"""Compatibility re-exports; see pair_roc_auc.py and knn_purity.py."""

from .knn_purity import _knn_purity, contamination_at_k, knn_purity, recall_at_k
from .pair_roc_auc import cosine_scores, normalize, roc_auc, sample_pairs
from .validation import choose2

__all__ = [
    "_knn_purity",
    "contamination_at_k",
    "knn_purity",
    "recall_at_k",
    "cosine_scores",
    "normalize",
    "roc_auc",
    "sample_pairs",
    "choose2",
]

"""Compatibility re-exports; see ari.py and pair_scores.py."""

from .ari import adjusted_rand_index
from .pair_scores import pair_metrics, partition_scores
from .validation import (
    choose2,
    fraction,
    pair_counts,
    pairs_in_groups,
    undefined_value,
    validate_labels,
)
from .validation import pair_counts as _counts

__all__ = [
    "adjusted_rand_index",
    "pair_metrics",
    "partition_scores",
    "choose2",
    "fraction",
    "pair_counts",
    "pairs_in_groups",
    "undefined_value",
    "validate_labels",
    "_counts",
]

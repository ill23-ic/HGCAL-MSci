"""Readout-agnostic shower-grouping metrics for HGCAL layer-cluster studies.

Inputs are per-event integer label arrays: ``truth`` (event-local group id,
-1 = unknown, excluded everywhere) and ``pred`` (predicted group id, -1 =
noise/unassigned). Nothing here depends on CLUEEEE or hgcal_gnn.
"""
from .metrics import (
    adjusted_rand_index,
    energy_completeness_contamination,
    evaluate_event,
    group_counts,
    knn_purity,
    pair_metrics,
)

__all__ = [
    "adjusted_rand_index",
    "energy_completeness_contamination",
    "evaluate_event",
    "group_counts",
    "knn_purity",
    "pair_metrics",
]

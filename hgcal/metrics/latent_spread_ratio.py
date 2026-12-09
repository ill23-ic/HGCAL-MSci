"""Latent spread ratio: mean intra-cluster spread / mean centroid separation.

Per event, spread is the mean Euclidean distance of each LC to its truth-cluster
centroid and separation the mean pairwise centroid distance (needs >= 2
clusters). The per-axis version uses mean |offset| and mean |centroid gap| per
dimension. Lower values mean tighter, better-separated clusters.
Output key: SPREAD_RATIO_NAME (plus " dim <i>" per axis and "input " prefix for
the same ratio on input positions).
"""

import numpy as np

from hgcal.metrics.geometry import EventGeometry

SPREAD_RATIO_NAME = "mean intra-cluster spread/mean centroid separation"


def spread_ratio(geometry: EventGeometry) -> float | None:
    if not geometry.separation:
        return None

    spread = float(np.linalg.norm(geometry.intra_distances, axis=1).mean())

    return spread / geometry.separation


def axis_spread_ratio(geometry: EventGeometry) -> np.ndarray | None:
    if geometry.axis_separation is None:
        return None

    with np.errstate(divide="ignore", invalid="ignore"):
        return np.abs(geometry.intra_distances).mean(axis=0) / geometry.axis_separation

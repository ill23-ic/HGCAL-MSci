"""Latent cosine ratio: mean centroid cosine / mean intra-cluster cosine.

Per event, the numerator is the mean cosine similarity between distinct truth
cluster centroids (needs >= 2 clusters) and the denominator the mean cosine of
each LC with its own centroid. The per-axis version uses per-dimension products
of unit vectors. Lower values mean clusters point in more distinct directions.
Output key: COSINE_RATIO_NAME (plus " dim <i>" and "input " variants).
"""

import numpy as np

from hgcal.metrics.geometry import EventGeometry

COSINE_RATIO_NAME = (
    "mean centroid cosine similarity/mean intra-cluster cosine similarity"
)


def cosine_ratio(geometry: EventGeometry) -> float | None:
    if geometry.centroid_cosine is None:
        return None

    intra_cosine = float(geometry.intra_cosine.mean())

    if not intra_cosine:
        return None

    return geometry.centroid_cosine / intra_cosine


def axis_cosine_ratio(geometry: EventGeometry) -> np.ndarray | None:
    if geometry.axis_centroid_cosine is None:
        return None

    with np.errstate(divide="ignore", invalid="ignore"):
        return geometry.axis_centroid_cosine / geometry.axis_intra_cosine.mean(axis=0)

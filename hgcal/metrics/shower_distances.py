"""Per-event intra- and inter-shower pairwise distances and their margin.

Replicates the embedding-geometry metrics of Fig. 1 in Marriott-Clarke et al.,
"Contrastive Metric Learning for Point Cloud Segmentation in Highly Granular
Detectors":
- Each truth shower is restricted to its energetic core: its highest-energy LCs
  that together account for 95% of the shower energy (the LC crossing 95% is
  kept; ties keep input order; a zero-energy shower keeps every LC).
- Distances are cosine distances d = 1 - z_i . z_j on unit vectors (norm floor
  1e-12). metric="euclidean" is used for input positions, where cosine distance
  has no physical meaning; the paper reports cosine on embeddings only.
- q99_intra: 99th percentile (linear interpolation) of all same-shower core pair
  distances in the event, pooled over showers.
- median_inter: median of all core pair distances between different showers.
- margin = median_inter - q99_intra (the paper's Delta; > 0 means a single
  distance scale separates the showers); ratio = median_inter / q99_intra.
Undefined values are None: q99_intra without any same-shower pair, median_inter
with fewer than two showers, ratio when q99_intra is 0.
Output keys: INTER_MEDIAN_NAME, INTRA_Q99_NAME, MARGIN_NAME, MARGIN_RATIO_NAME
(with "input " prefix for input positions).
"""

from typing import Literal, NamedTuple

import numpy as np

CORE_ENERGY_FRACTION = 0.95
INTRA_QUANTILE = 0.99
NORM_FLOOR = 1e-12
INTER_MEDIAN_NAME = "median inter-shower distance"
INTRA_Q99_NAME = "99th percentile intra-shower distance"
MARGIN_NAME = "separation margin (median inter - Q99 intra)"
MARGIN_RATIO_NAME = "median inter / Q99 intra distance"
DISTANCE_NAMES = (INTER_MEDIAN_NAME, INTRA_Q99_NAME, MARGIN_NAME, MARGIN_RATIO_NAME)

Metric = Literal["cosine", "euclidean"]


class ShowerDistances(NamedTuple):
    median_inter: float | None
    q99_intra: float | None

    @property
    def margin(self) -> float | None:
        if self.median_inter is None or self.q99_intra is None:
            return None

        return self.median_inter - self.q99_intra

    @property
    def ratio(self) -> float | None:
        if self.median_inter is None or not self.q99_intra:
            return None

        return self.median_inter / self.q99_intra

    def values(self) -> dict[str, float | None]:
        return {
            INTER_MEDIAN_NAME: self.median_inter,
            INTRA_Q99_NAME: self.q99_intra,
            MARGIN_NAME: self.margin,
            MARGIN_RATIO_NAME: self.ratio,
        }


def core_mask(
    labels: np.ndarray,
    energy: np.ndarray,
    fraction: float = CORE_ENERGY_FRACTION,
) -> np.ndarray:

    if not 0 < fraction <= 1:
        raise ValueError("fraction must be in (0,1]")

    labels, energy = np.asarray(labels), np.asarray(energy, dtype=np.float64)
    keep = np.zeros(len(labels), dtype=bool)

    for group in np.unique(labels[labels >= 0]):
        members = np.flatnonzero(labels == group)
        ordered = members[np.argsort(-energy[members], kind="stable")]
        total = energy[ordered].sum()

        if total <= 0:
            keep[members] = True
            continue

        before = np.cumsum(energy[ordered]) - energy[ordered]
        keep[ordered[before < fraction * total]] = True

    return keep


def block_distances(a: np.ndarray, b: np.ndarray, metric: Metric) -> np.ndarray:
    if metric == "cosine":
        return np.clip(1.0 - a @ b.T, 0.0, 2.0)

    squares = (a * a).sum(1)[:, None] + (b * b).sum(1)[None, :] - 2.0 * a @ b.T

    return np.sqrt(np.maximum(squares, 0.0))


def pair_distances(
    points: np.ndarray,
    labels: np.ndarray,
    metric: Metric = "cosine",
) -> tuple[np.ndarray, np.ndarray]:

    if metric not in ("cosine", "euclidean"):
        raise ValueError("metric must be cosine or euclidean")

    values = np.asarray(points, dtype=np.float64)
    labels = np.asarray(labels)

    if values.ndim != 2 or len(values) != len(labels) or not np.isfinite(values).all():
        raise ValueError("Expected finite 2-D points aligned with labels")

    if metric == "cosine":
        norms = np.linalg.norm(values, axis=1, keepdims=True)
        values = values / np.maximum(norms, NORM_FLOOR)

    showers = [values[labels == group] for group in np.unique(labels[labels >= 0])]
    intra = [block_distances(s, s, metric)[np.triu_indices(len(s), 1)] for s in showers]
    inter = [
        block_distances(showers[i], showers[j], metric).ravel()
        for i in range(len(showers))
        for j in range(i + 1, len(showers))
    ]
    empty = np.empty(0, dtype=np.float64)

    return (
        np.concatenate(intra) if intra else empty,
        np.concatenate(inter) if inter else empty,
    )


def shower_distances(
    points: np.ndarray,
    labels: np.ndarray,
    energy: np.ndarray,
    *,
    metric: Metric = "cosine",
    core_fraction: float = CORE_ENERGY_FRACTION,
    quantile: float = INTRA_QUANTILE,
) -> ShowerDistances:

    if not 0 <= quantile <= 1:
        raise ValueError("quantile must be in [0,1]")

    labels = np.asarray(labels)

    if len(np.asarray(energy)) != len(labels):
        raise ValueError("energy must be aligned with labels")

    core = core_mask(labels, energy, core_fraction)
    intra, inter = pair_distances(np.asarray(points)[core], labels[core], metric)

    return ShowerDistances(
        median_inter=float(np.median(inter)) if inter.size else None,
        q99_intra=float(np.quantile(intra, quantile)) if intra.size else None,
    )

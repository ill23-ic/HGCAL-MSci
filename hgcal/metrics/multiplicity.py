import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from hgcal.metrics.geometry import EventGeometry
from hgcal.metrics.reconstruction import ReconstructionCounts

INPUT_PREFIX = "input "
SPREAD_RATIO_NAME = "mean intra-cluster spread/mean centroid separation"
COSINE_RATIO_NAME = (
    "mean centroid cosine similarity/mean intra-cluster cosine similarity"
)


def event_multiplicity(labels: np.ndarray) -> int:
    return int(np.unique(labels).size)


def mean_or_nan(values: list[float]) -> float:
    return float(np.mean(values)) if values else math.nan


def finite_mean_or_nan(values: list[float]) -> float:
    return mean_or_nan([value for value in values if math.isfinite(value)])


@dataclass
class MultiplicityBin:
    counts: ReconstructionCounts = field(default_factory=ReconstructionCounts)
    spread_ratios: list[float] = field(default_factory=list)
    axis_spread_ratios: list[np.ndarray] = field(default_factory=list)
    input_spread_ratios: list[float] = field(default_factory=list)
    input_axis_spread_ratios: list[np.ndarray] = field(default_factory=list)
    cosine_ratios: list[float] = field(default_factory=list)
    axis_cosine_ratios: list[np.ndarray] = field(default_factory=list)
    input_cosine_ratios: list[float] = field(default_factory=list)
    input_axis_cosine_ratios: list[np.ndarray] = field(default_factory=list)
    n_events: int = 0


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


def ratio_metric(
    name: str,
    ratios: dict[int, list[float]],
    prefix: str = "",
) -> dict[str, dict[int, float]]:

    return {f"{prefix}{name}": {k: finite_mean_or_nan(rs) for k, rs in ratios.items()}}


def ratio_by_dimension(
    name: str,
    ratios: dict[int, list[np.ndarray]],
    prefix: str = "",
) -> dict[str, dict[int, float]]:

    n_dimensions = next((len(r) for rs in ratios.values() for r in rs), 0)

    return {
        f"{prefix}{name} dim {dim}": {
            k: finite_mean_or_nan([float(r[dim]) for r in rs])
            for k, rs in ratios.items()
        }
        for dim in range(n_dimensions)
    }


class MultiplicityStratifiedReco:
    def __init__(self) -> None:
        self.bins: dict[int, MultiplicityBin] = {}

    def add(
        self,
        multiplicity: int,
        counts: ReconstructionCounts,
        geometry: EventGeometry,
    ) -> None:

        bins = self.bins.setdefault(multiplicity, MultiplicityBin())
        bins.counts.add(counts)
        bins.n_events += 1
        ratio, axis_ratio = spread_ratio(geometry), axis_spread_ratio(geometry)
        cosine, axis_cosine = cosine_ratio(geometry), axis_cosine_ratio(geometry)

        if ratio is not None and axis_ratio is not None:
            bins.spread_ratios.append(ratio)
            bins.axis_spread_ratios.append(axis_ratio)

        if cosine is not None and axis_cosine is not None:
            bins.cosine_ratios.append(cosine)
            bins.axis_cosine_ratios.append(axis_cosine)

    def add_input_geometry(
        self,
        multiplicity: int,
        geometry: EventGeometry,
    ) -> None:

        bins = self.bins.setdefault(multiplicity, MultiplicityBin())
        ratio, axis_ratio = spread_ratio(geometry), axis_spread_ratio(geometry)
        cosine, axis_cosine = cosine_ratio(geometry), axis_cosine_ratio(geometry)

        if ratio is not None and axis_ratio is not None:
            bins.input_spread_ratios.append(ratio)
            bins.input_axis_spread_ratios.append(axis_ratio)

        if cosine is not None and axis_cosine is not None:
            bins.input_cosine_ratios.append(cosine)
            bins.input_axis_cosine_ratios.append(axis_cosine)

    @property
    def n_events(self) -> dict[int, int]:
        return {key: self.bins[key].n_events for key in sorted(self.bins)}

    def metrics(self) -> dict[str, dict[int, float]]:
        keys = sorted(self.bins)

        return {
            "efficiency": {k: self.bins[k].counts.efficiency for k in keys},
            "purity": {k: self.bins[k].counts.purity for k in keys},
            "multiplicity ratio": {
                k: self.bins[k].counts.multiplicity_ratio for k in keys
            },
            **ratio_metric(
                SPREAD_RATIO_NAME, {k: self.bins[k].spread_ratios for k in keys}
            ),
            **ratio_by_dimension(
                SPREAD_RATIO_NAME, {k: self.bins[k].axis_spread_ratios for k in keys}
            ),
            **ratio_metric(
                COSINE_RATIO_NAME, {k: self.bins[k].cosine_ratios for k in keys}
            ),
            **ratio_by_dimension(
                COSINE_RATIO_NAME, {k: self.bins[k].axis_cosine_ratios for k in keys}
            ),
            **ratio_metric(
                SPREAD_RATIO_NAME,
                {k: self.bins[k].input_spread_ratios for k in keys},
                INPUT_PREFIX,
            ),
            **ratio_by_dimension(
                SPREAD_RATIO_NAME,
                {k: self.bins[k].input_axis_spread_ratios for k in keys},
                INPUT_PREFIX,
            ),
            **ratio_metric(
                COSINE_RATIO_NAME,
                {k: self.bins[k].input_cosine_ratios for k in keys},
                INPUT_PREFIX,
            ),
            **ratio_by_dimension(
                COSINE_RATIO_NAME,
                {k: self.bins[k].input_axis_cosine_ratios for k in keys},
                INPUT_PREFIX,
            ),
        }


def save_metrics(
    metrics: dict[str, dict[int, float]],
    n_events: dict[int, int],
    output_path: Path,
) -> None:

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps({"metrics": metrics, "n_events": n_events}, indent=2)
    )


def load_metrics(
    input_path: Path,
) -> tuple[dict[str, dict[int, float]], dict[int, int]]:

    payload = json.loads(input_path.read_text())

    metrics = {
        name: {int(key): float(value) for key, value in values.items()}
        for name, values in payload["metrics"].items()
    }

    n_events = {int(key): int(value) for key, value in payload["n_events"].items()}

    return metrics, n_events

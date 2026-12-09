import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from hgcal.metrics.geometry import EventGeometry
from hgcal.metrics.latent_cosine_ratio import (
    COSINE_RATIO_NAME,
    axis_cosine_ratio,
    cosine_ratio,
)
from hgcal.metrics.latent_spread_ratio import (
    SPREAD_RATIO_NAME,
    axis_spread_ratio,
    spread_ratio,
)
from hgcal.metrics.reco_counts import (
    LEGACY_OUTPUT_KEYS,
    RECO_EFFICIENCY,
    RECO_MULTIPLICITY_RATIO,
    RECO_PURITY,
    ReconstructionCounts,
)
from hgcal.metrics.shower_distances import DISTANCE_NAMES, ShowerDistances

__all__ = [
    "COSINE_RATIO_NAME",
    "INPUT_PREFIX",
    "SPREAD_RATIO_NAME",
    "MultiplicityBin",
    "MultiplicityStratifiedReco",
    "axis_cosine_ratio",
    "axis_spread_ratio",
    "cosine_ratio",
    "empty_distance_lists",
    "event_multiplicity",
    "finite_mean_or_nan",
    "load_metrics",
    "mean_or_nan",
    "ratio_by_dimension",
    "ratio_metric",
    "save_metrics",
    "spread_ratio",
]

INPUT_PREFIX = "input "


def event_multiplicity(labels: np.ndarray) -> int:
    return int(np.unique(labels).size)


def mean_or_nan(values: list[float]) -> float:
    return float(np.mean(values)) if values else math.nan


def finite_mean_or_nan(values: list[float]) -> float:
    return mean_or_nan([value for value in values if math.isfinite(value)])


def empty_distance_lists() -> dict[str, list[float]]:
    return {name: [] for name in DISTANCE_NAMES}


def append_distances(
    lists: dict[str, list[float]], distances: ShowerDistances | None
) -> None:

    if distances is None:
        return

    for name, value in distances.values().items():
        if value is not None and math.isfinite(value):
            lists[name].append(value)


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
    distances: dict[str, list[float]] = field(default_factory=empty_distance_lists)
    input_distances: dict[str, list[float]] = field(
        default_factory=empty_distance_lists
    )
    n_events: int = 0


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
        distances: ShowerDistances | None = None,
    ) -> None:

        bins = self.bins.setdefault(multiplicity, MultiplicityBin())
        bins.counts.add(counts)
        bins.n_events += 1
        append_distances(bins.distances, distances)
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
        distances: ShowerDistances | None = None,
    ) -> None:

        bins = self.bins.setdefault(multiplicity, MultiplicityBin())
        append_distances(bins.input_distances, distances)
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

    def distance_values(self) -> dict[str, dict[int, list[float]]]:
        keys = sorted(self.bins)
        values = {
            prefix + name: {k: getattr(self.bins[k], attribute)[name] for k in keys}
            for prefix, attribute in (
                ("", "distances"),
                (INPUT_PREFIX, "input_distances"),
            )
            for name in DISTANCE_NAMES
        }

        return {
            name: per_bin for name, per_bin in values.items() if any(per_bin.values())
        }

    def metrics(self) -> dict[str, dict[int, float]]:
        keys = sorted(self.bins)
        distance_means = {
            name: {k: finite_mean_or_nan(per_bin[k]) for k in keys}
            for name, per_bin in self.distance_values().items()
        }

        return {
            RECO_EFFICIENCY: {k: self.bins[k].counts.efficiency for k in keys},
            RECO_PURITY: {k: self.bins[k].counts.purity for k in keys},
            RECO_MULTIPLICITY_RATIO: {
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
            **distance_means,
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
        LEGACY_OUTPUT_KEYS.get(name, name): {
            int(key): float(value) for key, value in values.items()
        }
        for name, values in payload["metrics"].items()
    }

    n_events = {int(key): int(value) for key, value in payload["n_events"].items()}

    return metrics, n_events

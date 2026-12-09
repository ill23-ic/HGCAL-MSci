import math
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns

from hgcal.metrics.multiplicity import (
    COSINE_RATIO_NAME,
    INPUT_PREFIX,
    SPREAD_RATIO_NAME,
)
from hgcal.metrics.reco_counts import (
    RECO_EFFICIENCY,
    RECO_MULTIPLICITY_RATIO,
    RECO_PURITY,
)

LINE_COLOR = "#2a6fdb"
INPUT_LINE_COLOR = "#8a8a8a"
IDEAL_VALUES = {RECO_MULTIPLICITY_RATIO: 1.0}
UNIT_INTERVAL_METRICS = {RECO_EFFICIENCY, RECO_PURITY}
PANEL_COLUMNS = 3
OVERLAP_LINE_COLOR = "#c0392b"
# a 3D gaussian of width s has mean distance to centre s * sqrt(8 / pi), and mean
# |offset| s * sqrt(2 / pi) along one axis; two equal gaussians merge into one peak
# once their centres are closer than 2s
GAUSSIAN_OVERLAP_RATIO = math.sqrt(8.0 / math.pi) / 2.0
AXIS_GAUSSIAN_OVERLAP_RATIO = math.sqrt(2.0 / math.pi) / 2.0
TITLE_WIDTH = 34


def y_axis_top(name: str, values: list[float]) -> float:
    if name in UNIT_INTERVAL_METRICS:
        return 1.05

    finite_values = [value for value in values if math.isfinite(value)]
    peak = max([*finite_values, IDEAL_VALUES.get(name, 0.0), 1e-6])

    return peak * 1.15


def y_axis_bottom(values: list[float]) -> float:
    finite_values = [value for value in values if math.isfinite(value)]

    return min([*finite_values, 0.0]) * 1.15


def panel_names(metrics: dict[str, dict[int, float]]) -> list[str]:
    return [name for name in metrics if not name.startswith(INPUT_PREFIX)]


def is_ratio_metric(name: str) -> bool:
    return SPREAD_RATIO_NAME in name or COSINE_RATIO_NAME in name


def ratio_names(
    metrics: dict[str, dict[int, float]],
    ratio_name: str,
) -> list[str]:

    return [name for name in panel_names(metrics) if ratio_name in name]


def reco_metric_names(metrics: dict[str, dict[int, float]]) -> list[str]:
    return [name for name in panel_names(metrics) if not is_ratio_metric(name)]


def panel_title(name: str) -> str:
    return textwrap.fill(name, TITLE_WIDTH)


def overlap_ratio(name: str) -> float | None:
    if name == SPREAD_RATIO_NAME:
        return GAUSSIAN_OVERLAP_RATIO

    if SPREAD_RATIO_NAME in name:
        return AXIS_GAUSSIAN_OVERLAP_RATIO

    return None


def ratio_label(name: str, ratio_name: str) -> str:
    return "3D" if name == ratio_name else name.removeprefix(ratio_name).strip()


def plot_overlap_line(axis: plt.Axes, name: str) -> list[float]:
    ratio = overlap_ratio(name)

    if ratio is None:
        return []

    axis.axhline(
        ratio,
        color=OVERLAP_LINE_COLOR,
        linestyle=":",
        linewidth=1.5,
        label=f"gaussian overlap ({ratio:.2f})",
    )

    return [ratio]


def plot_input_line(
    axis: plt.Axes,
    metrics: dict[str, dict[int, float]],
    name: str,
    keys: list[int],
) -> list[float]:

    if INPUT_PREFIX + name not in metrics:
        return []

    values = [metrics[INPUT_PREFIX + name].get(k, math.nan) for k in keys]
    sns.lineplot(
        x=keys,
        y=values,
        ax=axis,
        color=INPUT_LINE_COLOR,
        linewidth=2,
        linestyle="--",
        marker="s",
        markersize=6,
        label="input data",
        legend=False,
    )

    return values


def plot_by_multiplicity(
    metrics: dict[str, dict[int, float]],
    n_events: dict[int, int],
    title: str,
    output_path: Path,
) -> None:

    names = reco_metric_names(metrics)
    n_rows = math.ceil(len(names) / PANEL_COLUMNS)
    sns.set_theme(style="whitegrid", rc={"axes.grid.axis": "y"})
    figure, axes = plt.subplots(
        n_rows,
        PANEL_COLUMNS,
        figsize=(4.2 * PANEL_COLUMNS, 3.4 * n_rows),
        squeeze=False,
    )
    keys = sorted(n_events)

    for axis, name in zip(axes.flat, names):
        values = [metrics[name].get(k, math.nan) for k in keys]
        sns.lineplot(
            x=keys,
            y=values,
            ax=axis,
            color=LINE_COLOR,
            linewidth=2,
            marker="o",
            markersize=8,
        )

        if name in IDEAL_VALUES:
            axis.axhline(IDEAL_VALUES[name], color="grey", linestyle="--", linewidth=1)

        axis.set_xticks(keys)
        axis.set_xlabel("multiplicity")
        axis.set_title(panel_title(name))
        sns.despine(ax=axis)
        axis.set_ylim(0.0, y_axis_top(name, values))

    for axis in axes.flat[len(names) :]:
        axis.set_visible(False)

    figure.suptitle(
        f"{title} | events per bin: " + ", ".join(f"{k}: {n_events[k]}" for k in keys)
    )

    figure.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=150)
    plt.close(figure)


def plot_ratios(
    metrics: dict[str, dict[int, float]],
    n_events: dict[int, int],
    title: str,
    ratio_name: str,
    output_path: Path,
) -> None:

    names = ratio_names(metrics, ratio_name)
    keys = sorted(n_events)
    sns.set_theme(style="whitegrid", rc={"axes.grid.axis": "y"})
    figure, axes = plt.subplots(
        1,
        len(names),
        figsize=(4.2 * len(names), 3.8),
        squeeze=False,
    )

    for axis, name in zip(axes.flat, names):
        values = [metrics[name].get(k, math.nan) for k in keys]
        sns.lineplot(
            x=keys,
            y=values,
            ax=axis,
            color=LINE_COLOR,
            linewidth=2,
            marker="o",
            markersize=8,
            label="latent space",
            legend=False,
        )
        values += plot_input_line(axis, metrics, name, keys)
        values += plot_overlap_line(axis, name)

        axis.legend(loc="best")
        axis.set_xticks(keys)
        axis.set_xlabel("multiplicity")
        axis.set_title(ratio_label(name, ratio_name))
        sns.despine(ax=axis)
        axis.set_ylim(y_axis_bottom(values), y_axis_top(name, values))

    axes.flat[0].set_ylabel(panel_title(ratio_name))
    figure.suptitle(f"{title} | {ratio_name}")
    figure.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=150)
    plt.close(figure)

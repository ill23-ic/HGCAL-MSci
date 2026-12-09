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
from hgcal.metrics.shower_distances import DISTANCE_NAMES, MARGIN_NAME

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


def is_distance_metric(name: str) -> bool:
    return name.removeprefix(INPUT_PREFIX) in DISTANCE_NAMES


def reco_metric_names(metrics: dict[str, dict[int, float]]) -> list[str]:
    return [
        name
        for name in panel_names(metrics)
        if not is_ratio_metric(name) and not is_distance_metric(name)
    ]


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


def distance_plot_names(values: dict[str, dict[int, list[float]]]) -> list[str]:
    latent = [name for name in DISTANCE_NAMES if name in values]

    return latent or [
        INPUT_PREFIX + name for name in DISTANCE_NAMES if INPUT_PREFIX + name in values
    ]


def plot_shower_distances(
    values: dict[str, dict[int, list[float]]],
    title: str,
    output_path: Path,
) -> bool:

    names = distance_plot_names(values)

    if not names:
        return False

    keys = sorted({k for name in names for k in values[name]})
    sns.set_theme(style="whitegrid")
    figure, axes = plt.subplots(
        len(names),
        len(keys),
        figsize=(3.4 * len(keys), 2.8 * len(names)),
        squeeze=False,
    )

    for row, name in zip(axes, names):
        for axis, k in zip(row, keys):
            events = values[name].get(k, [])

            if events:
                sns.histplot(x=events, ax=axis, color=LINE_COLOR, bins=30)

            if name.removeprefix(INPUT_PREFIX) == MARGIN_NAME:
                axis.axvline(
                    0.0, color=OVERLAP_LINE_COLOR, linestyle=":", linewidth=1.5
                )

            axis.set_title(f"N = {k} ({len(events)} events)")
            axis.set_xlabel(panel_title(name))
            sns.despine(ax=axis)

    figure.suptitle(f"{title} | event-level shower distances (95% energy core)")
    figure.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=150)
    plt.close(figure)

    return True


MetricSeries = tuple[dict[str, dict[int, float]], dict[int, int]]


SERIES_MARKERS = ("o", "^", "D", "v", "P", "X")
SERIES_DODGE = 0.06


def series_styles(labels: list[str]) -> dict[str, dict[str, object]]:
    colors = sns.color_palette("tab10", len(labels))

    return {
        label: dict(
            color=colors[index],
            marker=SERIES_MARKERS[index % len(SERIES_MARKERS)],
            alpha=0.85,
        )
        for index, label in enumerate(labels)
    }


def dodged_keys(keys: list[int], index: int, n_series: int) -> list[float]:
    shift = (index - (n_series - 1) / 2) * SERIES_DODGE

    return [k + shift for k in keys]


def comparison_keys(series: dict[str, MetricSeries]) -> list[int]:
    return sorted({k for _, n_events in series.values() for k in n_events})


def events_caption(series: dict[str, MetricSeries], keys: list[int]) -> str:
    _, n_events = next(iter(series.values()))

    return "events per bin: " + ", ".join(f"{k}: {n_events.get(k, 0)}" for k in keys)


def plot_comparison_by_multiplicity(
    series: dict[str, MetricSeries],
    title: str,
    output_path: Path,
) -> None:

    first_metrics, _ = next(iter(series.values()))
    names = reco_metric_names(first_metrics)
    n_rows = math.ceil(len(names) / PANEL_COLUMNS)
    sns.set_theme(style="whitegrid", rc={"axes.grid.axis": "y"})
    figure, axes = plt.subplots(
        n_rows,
        PANEL_COLUMNS,
        figsize=(4.2 * PANEL_COLUMNS, 3.4 * n_rows),
        squeeze=False,
    )
    keys = comparison_keys(series)
    styles = series_styles(list(series))

    for axis, name in zip(axes.flat, names):
        plotted: list[float] = []

        for index, (label, (metrics, _)) in enumerate(series.items()):
            values = [metrics.get(name, {}).get(k, math.nan) for k in keys]
            plotted += values
            sns.lineplot(
                x=dodged_keys(keys, index, len(series)),
                y=values,
                ax=axis,
                linewidth=2,
                markersize=7,
                **styles[label],
                label=label,
                legend=False,
            )

        if name in IDEAL_VALUES:
            axis.axhline(IDEAL_VALUES[name], color="grey", linestyle="--", linewidth=1)

        axis.set_xticks(keys)
        axis.set_xlim(keys[0] - 0.5, keys[-1] + 0.5)
        axis.set_xlabel("multiplicity")
        axis.set_title(panel_title(name))
        sns.despine(ax=axis)
        axis.set_ylim(0.0, y_axis_top(name, plotted))

    for axis in axes.flat[len(names) :]:
        axis.set_visible(False)

    handles, labels = axes.flat[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="lower center", ncol=len(labels))
    figure.suptitle(f"{title} | {events_caption(series, keys)}")
    figure.tight_layout(rect=(0.0, 0.05, 1.0, 1.0))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=150)
    plt.close(figure)


def plot_comparison_ratios(
    series: dict[str, MetricSeries],
    title: str,
    ratio_name: str,
    output_path: Path,
) -> None:

    first_metrics, _ = next(iter(series.values()))
    names = ratio_names(first_metrics, ratio_name)
    keys = comparison_keys(series)
    styles = series_styles(list(series))
    sns.set_theme(style="whitegrid", rc={"axes.grid.axis": "y"})
    figure, axes = plt.subplots(
        1,
        len(names),
        figsize=(4.2 * len(names), 3.8),
        squeeze=False,
    )

    for axis, name in zip(axes.flat, names):
        plotted: list[float] = []

        for index, (label, (metrics, _)) in enumerate(series.items()):
            values = [metrics.get(name, {}).get(k, math.nan) for k in keys]
            plotted += values
            sns.lineplot(
                x=dodged_keys(keys, index, len(series)),
                y=values,
                ax=axis,
                linewidth=2,
                markersize=7,
                **styles[label],
                label=label,
                legend=False,
            )

        plotted += plot_input_line(axis, first_metrics, name, keys)
        plotted += plot_overlap_line(axis, name)

        axis.legend(loc="best", fontsize=8)
        axis.set_xticks(keys)
        axis.set_xlim(keys[0] - 0.5, keys[-1] + 0.5)
        axis.set_xlabel("multiplicity")
        axis.set_title(ratio_label(name, ratio_name))
        sns.despine(ax=axis)
        axis.set_ylim(y_axis_bottom(plotted), y_axis_top(name, plotted))

    axes.flat[0].set_ylabel(panel_title(ratio_name))
    figure.suptitle(f"{title} | {ratio_name}")
    figure.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=150)
    plt.close(figure)

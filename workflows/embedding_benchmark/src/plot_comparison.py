"""Make meeting figures from a completed Transformer and EdgeConv benchmark."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

MODELS = ("transformer", "edgeconv")
NAMES = {"transformer": "Global Transformer", "edgeconv": "DynamicEdgeConv"}
COLORS = {"transformer": "#1b61aa", "edgeconv": "#bb542a"}
MARKERS = {"transformer": "o", "edgeconv": "D"}
INK = "#18283e"
MUTED = "#526277"
GRID = "#e3e9ef"
SUMMARY_METRICS = {
    "mean_event_ari": "Mean event ARI",
    "matching_efficiency": "Shower efficiency",
    "matching_purity": "Shower purity",
    "reco_truth_ratio": "Reco / truth showers",
    "cosine_roc_auc": "Cosine ROC AUC",
}
CI_METRICS = {
    "mean_event_ari": ("ari", None),
    "matching_efficiency": ("matched_showers", "truth_showers"),
    "matching_purity": ("matched_showers", "reco_labelled"),
    "reco_truth_ratio": ("reco_labelled", "truth_showers"),
}


def rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def numeric(value):
    return float(value) if value not in ("", None) else np.nan


def choose_run(path):
    if (path / "evaluation" / "summary.json").is_file():
        return path
    completed = sorted(
        p for p in path.glob("full-*") if (p / "evaluation" / "summary.json").is_file()
    )
    if len(completed) != 1:
        raise ValueError(
            f"Expected one full run with evaluation/summary.json in {path}; found {len(completed)}"
        )
    return completed[0]


def paired_events(evaluation):
    events = {
        kind: sorted(
            rows(evaluation / f"test_{kind}_events.csv"),
            key=lambda row: (row["run"], row["luminosityBlock"], row["event"]),
        )
        for kind in MODELS
    }
    key = (
        "run",
        "luminosityBlock",
        "event",
        "file",
        "line_index",
        "selected_lcs",
        "labelled_lcs",
        "truth_showers",
        "truth_showers_before_cap",
    )
    identities = {
        kind: [tuple(row[field] for field in key) for row in part]
        for kind, part in events.items()
    }
    if (
        not identities["transformer"]
        or identities["transformer"] != identities["edgeconv"]
    ):
        raise ValueError(
            "The test CSVs must describe identical events and LC selections"
        )
    return events


def interval(draws):
    finite = draws[np.isfinite(draws)]
    return (
        tuple(np.quantile(finite, (0.025, 0.975))) if len(finite) else (np.nan, np.nan)
    )


def bootstrap(events):
    """Reuse the same 2,000 event draws for both checkpoints, including paired deltas."""
    count = len(events["transformer"])
    draws = np.random.default_rng(42).integers(
        count, size=(2000, count), dtype=np.int32
    )
    draws_by_metric = {}
    for metric, (numerator, denominator) in CI_METRICS.items():
        scores = {}
        for kind, part in events.items():
            values = np.array([numeric(row[numerator]) for row in part])
            weights = (
                np.isfinite(values).astype(float)
                if denominator is None
                else np.array([numeric(row[denominator]) for row in part])
            )
            sums = np.nan_to_num(values)[draws].sum(axis=1)
            counts = weights[draws].sum(axis=1)
            scores[kind] = np.divide(
                sums, counts, out=np.full(len(draws), np.nan), where=counts > 0
            )
        scores["delta"] = scores["transformer"] - scores["edgeconv"]
        draws_by_metric[metric] = {
            key: interval(values) for key, values in scores.items()
        }
    return draws_by_metric


def make_figure(title, subtitle, preview, footer):
    fig = plt.figure(figsize=(12.8, 7.2), facecolor="white")
    if preview:
        fig.text(
            0.055, 0.948, "LOCAL PREVIEW", color="#9c4b17", fontsize=10, weight="bold"
        )
    fig.text(0.055, 0.887, title, color=INK, fontsize=28, weight="bold")
    fig.text(0.055, 0.835, subtitle, color=MUTED, fontsize=12)
    handles = [
        Line2D(
            [],
            [],
            marker=MARKERS[kind],
            color=COLORS[kind],
            label=NAMES[kind],
            markersize=7,
            linewidth=1.8,
        )
        for kind in MODELS
    ]
    fig.legend(
        handles=handles,
        ncol=2,
        loc="upper left",
        bbox_to_anchor=(0.051, 0.814),
        frameon=False,
        fontsize=11,
        labelcolor=INK,
    )
    fig.text(
        0.055, 0.043, footer, color=MUTED, fontsize=9, va="bottom", linespacing=1.5
    )
    return fig


def style_axis(ax, title, grid_axis):
    ax.set_title(title, loc="left", pad=13, fontsize=13, color=INK, fontweight="bold")
    ax.set_axisbelow(True)
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.8)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(length=0, labelsize=10, labelcolor=MUTED, pad=7)
    ax.xaxis.label.set_color(MUTED)
    ax.yaxis.label.set_color(MUTED)


def figure_summary(test, intervals, subtitle, cut_text, preview):
    fig = make_figure(
        "Held-out shower reconstruction",
        subtitle,
        preview,
        "Whiskers show 95% intervals from resampling test events for the trained models. "
        f"AUC pools the sampled pairs.\n{cut_text}",
    )
    grid = fig.add_gridspec(
        2,
        2,
        left=0.225,
        right=0.94,
        bottom=0.19,
        top=0.695,
        width_ratios=[2.2, 1],
        hspace=0.7,
        wspace=0.38,
    )
    main, ratio, auc = (
        fig.add_subplot(grid[:, 0]),
        fig.add_subplot(grid[0, 1]),
        fig.add_subplot(grid[1, 1]),
    )
    metrics = tuple(CI_METRICS)[:3]
    style_axis(main, "Reconstruction scores", "x")
    style_axis(ratio, "Reco / truth showers", "x")
    style_axis(auc, "Cosine ROC AUC", "x")

    for ax, keys in (
        (main, metrics),
        (ratio, ("reco_truth_ratio",)),
        (auc, ("cosine_roc_auc",)),
    ):
        for pos, key in enumerate(keys):
            for model_position, kind in enumerate(MODELS):
                y = pos + (-0.14 if model_position == 0 else 0.14)
                score = numeric(test[kind][key])
                if not np.isfinite(score):
                    ax.text(
                        0.025,
                        y,
                        "undefined",
                        color=COLORS[kind],
                        fontsize=9,
                        va="center",
                        transform=ax.get_yaxis_transform(),
                    )
                    continue
                if key in intervals:
                    low, high = intervals[key][kind]
                    ax.hlines(y, low, high, color=COLORS[kind], linewidth=2.2)
                ax.plot(score, y, marker=MARKERS[kind], color=COLORS[kind], ms=6.5)
                ax.text(
                    1.028,
                    y,
                    f"{score:.3f}",
                    color=COLORS[kind],
                    fontsize=10,
                    va="center",
                    transform=ax.get_yaxis_transform(),
                )
        ax.set_ylim(len(keys) - 0.55, -0.55)
        ax.set_yticks(
            range(len(keys)),
            [SUMMARY_METRICS[key] for key in keys] if ax is main else [""],
        )
        ax.xaxis.set_major_locator(MaxNLocator(5))
    lower = min(0.0, *(intervals["mean_event_ari"][kind][0] for kind in MODELS))
    main.set_xlim(lower - 0.025, 1.025)
    ratio_highs = [intervals["reco_truth_ratio"][kind][1] for kind in MODELS]
    ratio.set_xlim(0, max(1.05, *(high * 1.08 for high in ratio_highs)))
    ratio.axvline(1, color=MUTED, linewidth=1, linestyle="--")
    auc.set_xlim(0, 1.025)
    auc.axvline(0.5, color=MUTED, linewidth=1, linestyle="--")
    return fig


def figure_multiplicity(grouped, subtitle, preview):
    fig = make_figure(
        "Reconstruction by shower multiplicity",
        subtitle,
        preview,
        "Groups use the truth multiplicity before the LC cap. The horizontal reference at 1 "
        "marks equal reco and truth counts.",
    )
    grid = fig.add_gridspec(
        2, 2, left=0.09, right=0.95, bottom=0.21, top=0.695, hspace=0.64, wspace=0.25
    )
    groups = sorted(grouped["transformer"])
    ticks = [
        f"{count}\nn = {grouped['transformer'][count]['events']}" for count in groups
    ]
    for index, key in enumerate(CI_METRICS):
        ax = fig.add_subplot(grid[index // 2, index % 2])
        style_axis(ax, SUMMARY_METRICS[key], "y")
        for kind in MODELS:
            scores = [numeric(grouped[kind][count][key]) for count in groups]
            ax.plot(
                range(len(groups)),
                scores,
                color=COLORS[kind],
                marker=MARKERS[kind],
                markerfacecolor="white" if kind == "edgeconv" else COLORS[kind],
                linestyle="--" if kind == "edgeconv" else "-",
                linewidth=2,
                markersize=6,
            )
        ax.set_xticks(range(len(groups)), ticks if index >= 2 else [])
        ax.set_xlim(-0.3, len(groups) - 0.7)
        ax.yaxis.set_major_locator(MaxNLocator(4))
        if key == "reco_truth_ratio":
            ax.axhline(1, color=MUTED, linewidth=1, linestyle=":")
            ax.set_ylim(0, max(1.08, ax.get_ylim()[1]))
        else:
            ax.set_ylim(min(0, ax.get_ylim()[0]), 1.025)
    fig.text(
        0.52, 0.112, "True showers per event", ha="center", color=MUTED, fontsize=11
    )
    return fig


def figure_diagnostics(curves, sweeps, summary, subtitle, preview):
    fig = make_figure(
        "Training and threshold selection",
        subtitle,
        preview,
        "Dashed lines show training loss. The larger markers show the best validation-loss "
        "checkpoint and the selected clustering threshold.",
    )
    grid = fig.add_gridspec(
        1, 2, left=0.088, right=0.95, bottom=0.18, top=0.685, wspace=0.28
    )
    loss, sweep = fig.add_subplot(grid[0]), fig.add_subplot(grid[1])
    style_axis(loss, "Supervised contrastive loss", "y")
    style_axis(sweep, "Validation clustering quality", "y")
    loss.set_xlabel("Epoch", labelpad=8)
    sweep.set_xlabel("Cosine distance threshold", labelpad=8)
    sweep.set_ylabel("Mean event ARI")
    sweep.set_xscale("log")
    sweep.axhline(0, color=MUTED, linewidth=0.8, linestyle=":")
    sweep_values = []
    for kind in MODELS:
        color, marker = COLORS[kind], MARKERS[kind]
        epochs = [int(row["epoch"]) for row in curves[kind]]
        for key, linestyle in (("train_loss", "--"), ("validation_loss", "-")):
            loss.plot(
                epochs,
                [numeric(row[key]) for row in curves[kind]],
                color=color,
                linewidth=2,
                linestyle=linestyle,
                marker=marker if len(epochs) == 1 else None,
                markerfacecolor="white",
                markersize=5,
            )
        best = summary["checkpoints"][kind]
        loss.plot(
            best["epoch"],
            best["validation_loss"],
            color=color,
            marker=marker,
            markersize=8,
            markerfacecolor="white",
            markeredgewidth=2,
        )
        distances = [numeric(row["threshold"]) for row in sweeps[kind]]
        aris = [numeric(row["mean_event_ari"]) for row in sweeps[kind]]
        sweep_values.extend(aris)
        sweep.plot(
            distances, aris, color=color, marker=marker, markersize=3.5, linewidth=2
        )
        best_distance = summary["selected_thresholds"][kind]
        selected = int(np.argmin(np.abs(np.asarray(distances) - best_distance)))
        if not np.isclose(distances[selected], best_distance):
            raise ValueError(
                f"Frozen threshold for {kind} is missing from the validation sweep"
            )
        sweep.plot(
            best_distance,
            aris[selected],
            color=color,
            marker=marker,
            markersize=8,
            markerfacecolor="white",
            markeredgewidth=2,
        )
    loss.xaxis.set_major_locator(MaxNLocator(7, integer=True))
    if max(int(row["epoch"]) for part in curves.values() for row in part) == 1:
        loss.set_xlim(0.75, 1.25)
        loss.set_xticks([1])
    sweep.set_ylim(
        min(-0.015, min(sweep_values) - 0.01), max(0.035, max(sweep_values) + 0.01)
    )
    sweep.yaxis.set_major_locator(MaxNLocator(5))
    return fig


def write_notes(path, test, intervals, summary, subtitle, preview):
    lines = ["# CLUEEEE model comparison", ""]
    if preview:
        lines += [
            "**Local preview. Use the CX3 figures for the overnight comparison.**",
            "",
        ]
    lines += [
        subtitle,
        "",
        "| Held-out metric | Global Transformer | DynamicEdgeConv | Difference (Transformer − EdgeConv) |",
        "| --- | ---: | ---: | ---: |",
    ]

    def cell(value):
        score = numeric(value)
        return f"{score:.3f}" if np.isfinite(score) else "Undefined"

    for key, label in SUMMARY_METRICS.items():
        first, second = (test[kind][key] for kind in MODELS)
        delta = numeric(first) - numeric(second)
        difference = f"{delta:+.3f}" if np.isfinite(delta) else "Undefined"
        if key in intervals:
            low, high = intervals[key]["delta"]
            if np.isfinite(low):
                difference += f" [{low:+.3f}, {high:+.3f}]"
        lines.append(f"| {label} | {cell(first)} | {cell(second)} | {difference} |")
    first, second = (summary["selected_thresholds"][kind] for kind in MODELS)
    lines += [
        "",
        f"Validation-selected cosine distance thresholds were {first:g} (Transformer) and "
        f"{second:g} (DynamicEdgeConv).",
        "",
        "Brackets show 95% paired bootstrap intervals across test events for this pair of trained checkpoints. "
        "These intervals quantify variation across events. Training-seed variation requires repeated runs. "
        "The AUC uses pooled pair scores and is reported as a point estimate.",
        "",
        "Read shower efficiency, purity and multiplicity together. A reco/truth ratio below one signals "
        "too few reconstructed objects on average, while a ratio above one signals too many.",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "run_dir", type=Path, help="A run directory or its PBS job directory"
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Defaults to meeting_figures inside the benchmark run",
    )
    parser.add_argument(
        "--preview", action="store_true", help="Mark the figures as a local preview"
    )
    args = parser.parse_args()
    run = choose_run(args.run_dir.expanduser().resolve())
    output = args.output or run / "meeting_figures"
    evaluation = run / "evaluation"
    summary = json.loads((evaluation / "summary.json").read_text())
    config = json.loads((run / "config.json").read_text())
    test = {row["model"]: row for row in summary["metrics"] if row["split"] == "test"}
    if set(test) != set(MODELS):
        parser.error("The plots require both held-out test results")
    events = paired_events(evaluation)
    if any(len(events[kind]) != test[kind]["events"] for kind in MODELS):
        parser.error("Test counts differ between the summary and the event CSVs")
    grouped = {kind: {} for kind in MODELS}
    for row in rows(evaluation / "by_truth_multiplicity.csv"):
        if row["split"] == "test":
            grouped[row["model"]][int(row["truth_showers_before_cap"])] = row
    if (
        not grouped["transformer"]
        or grouped["transformer"].keys() != grouped["edgeconv"].keys()
    ):
        parser.error("The models must report the same test multiplicity groups")
    intervals = bootstrap(events)
    curves = {kind: rows(run / kind / "loss_curve.csv") for kind in MODELS}
    sweeps = {kind: [] for kind in MODELS}
    for row in rows(evaluation / "validation_sweep.csv"):
        sweeps[row["model"]].append(row)

    plt.rcParams.update(
        {"font.family": "DejaVu Sans", "font.size": 11, "svg.fonttype": "path"}
    )
    cap = (
        f"≤{config['lc_cap']} LCs per event"
        if config["lc_cap"]
        else "All LCs per event"
    )
    preview = args.preview
    subtitle = f"CLUEEEE charged pions  ·  {test['transformer']['events']:,} test events  ·  {cap}"
    epochs = config["train"]["epochs"]
    epoch_label = "epoch" if epochs == 1 else "epochs"
    diagnostics_subtitle = (
        f"CLUEEEE charged pions  ·  {cap}  ·  {epochs} planned {epoch_label}"
    )
    if preview:
        subtitle += f"  ·  {epochs} {epoch_label} on {summary['device'].upper()}"
    cuts = config["evaluation"]
    cut_text = (
        f"Shower matching uses ≥{cuts['truth_overlap_cut']:.0%} truth and "
        f"≥{cuts['reco_overlap_cut']:.0%} reco labelled-energy overlap."
    )
    output.mkdir(parents=True, exist_ok=True)
    figures = (
        (
            "01_test_summary",
            figure_summary(test, intervals, subtitle, cut_text, preview),
        ),
        ("02_test_by_multiplicity", figure_multiplicity(grouped, subtitle, preview)),
        (
            "03_training_and_thresholds",
            figure_diagnostics(curves, sweeps, summary, diagnostics_subtitle, preview),
        ),
    )
    for name, fig in figures:
        fig.savefig(output / f"{name}.png", dpi=150)
        fig.savefig(output / f"{name}.svg")
        plt.close(fig)
    write_notes(
        output / "meeting_notes.md", test, intervals, summary, subtitle, preview
    )
    print(f"Meeting figures written to {output.resolve()}")


if __name__ == "__main__":
    main()

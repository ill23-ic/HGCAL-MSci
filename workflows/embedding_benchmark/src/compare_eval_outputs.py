"""Overlay eval-outputs metrics from several completed routes on shared plots."""

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

from eval_outputs import CLUSTERINGS, OUTPUT_DIRECTORY, check_plot_dependencies
from shared_package import package_root

sys.path.insert(0, str(package_root()))

from hgcal.metrics.multiplicity import (
    COSINE_RATIO_NAME,
    SPREAD_RATIO_NAME,
    load_metrics,
)

MetricSeries = tuple[dict[str, dict[int, float]], dict[int, int]]


@dataclass(frozen=True)
class Series:
    label: str
    run: Path
    route: str

    def metrics_path(self, clustering: str) -> Path:
        return (
            self.run
            / OUTPUT_DIRECTORY
            / self.route
            / f"{self.route}_{clustering}_metrics.json"
        )


def evaluated_routes(run: Path) -> list[str]:
    return sorted(
        path.name
        for path in (run / OUTPUT_DIRECTORY).glob("*")
        if any(path.glob(f"{path.name}_*_metrics.json"))
    )


def parse_series(text: str) -> Series:
    label, separator, location = text.partition("=")

    if not separator or not label or not location:
        raise ValueError(f"Expected LABEL=RUN or LABEL=RUN:ROUTE, got {text!r}")

    run_text, colon, route = location.rpartition(":")

    if not colon or "/" in route:
        run_text, route = location, ""

    run = Path(run_text)
    routes = evaluated_routes(run)

    if not routes:
        raise FileNotFoundError(
            f"No eval outputs under {run / OUTPUT_DIRECTORY}; run eval-outputs first"
        )

    if not route:
        if len(routes) != 1:
            raise ValueError(f"{run} has routes {routes}; use {label}={run}:ROUTE")

        route = routes[0]

    if route not in routes:
        raise ValueError(f"{run} has no evaluated route {route!r}; found {routes}")

    return Series(label, run, route)


def load_series(
    series: list[Series],
    clustering: str,
) -> dict[str, MetricSeries]:

    loaded = {
        item.label: load_metrics(item.metrics_path(clustering))
        for item in series
        if item.metrics_path(clustering).is_file()
    }
    event_counts = {label: n_events for label, (_, n_events) in loaded.items()}

    if (
        len({json.dumps(counts, sort_keys=True) for counts in event_counts.values()})
        > 1
    ):
        raise ValueError(
            f"{clustering}: routes were evaluated on different events: {event_counts}"
        )

    return loaded


def write_comparison(
    series: list[Series],
    output: Path,
    clusterings: tuple[str, ...] = CLUSTERINGS,
) -> list[Path]:

    from hgcal.metrics.multiplicity_plots import (
        plot_comparison_by_multiplicity,
        plot_comparison_ratios,
    )

    if len({item.label for item in series}) != len(series):
        raise ValueError("Series labels must be unique")

    check_plot_dependencies()
    written: list[Path] = []
    ratio_source: dict[str, MetricSeries] = {}

    for clustering in clusterings:
        loaded = load_series(series, clustering)

        if len(loaded) < 2:
            print(f"skipped {clustering}: fewer than two routes have it")
            continue

        plot_path = output / f"comparison_{clustering}_by_multiplicity.png"
        plot_comparison_by_multiplicity(loaded, clustering, plot_path)
        metrics_path = output / f"comparison_{clustering}_metrics.json"
        metrics_path.write_text(
            json.dumps(
                {
                    label: {"metrics": metrics, "n_events": n_events}
                    for label, (metrics, n_events) in loaded.items()
                },
                indent=2,
            )
        )
        written.extend([plot_path, metrics_path])

        if len(loaded) > len(ratio_source):
            ratio_source = loaded

    for ratio_name, kind in (
        (SPREAD_RATIO_NAME, "spread_ratio"),
        (COSINE_RATIO_NAME, "cosine_ratio"),
    ):
        if len(ratio_source) < 2:
            break

        ratio_path = output / f"comparison_{kind}.png"
        plot_comparison_ratios(ratio_source, "latent geometry", ratio_name, ratio_path)
        written.append(ratio_path)

    sources = {item.label: dict(run=str(item.run), route=item.route) for item in series}
    sources_path = output / "comparison_sources.json"
    sources_path.write_text(json.dumps(sources, indent=2))
    written.append(sources_path)

    return written


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--series",
        action="append",
        required=True,
        help="LABEL=RUN or LABEL=RUN:ROUTE for a run with eval_outputs; repeat",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--clustering", action="append", choices=CLUSTERINGS, default=None
    )
    args = parser.parse_args()

    if len(args.series) < 2:
        parser.error("Give at least two --series")

    return args


def main() -> None:
    args = parse_args()
    series = [parse_series(text) for text in args.series]
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)

    for path in write_comparison(series, output, tuple(args.clustering or CLUSTERINGS)):
        print(f"saved {path}")


if __name__ == "__main__":
    main()

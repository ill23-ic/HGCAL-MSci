"""Write multiplicity-stratified reconstruction metrics and plots from exported shards."""

import argparse
import json
import sys
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from shared_package import package_root

sys.path.insert(0, str(package_root()))

from hgcal.clustering.agglomerative import run_agglomerative
from hgcal.metrics.geometry import event_geometry
from hgcal.metrics.multiplicity import (
    COSINE_RATIO_NAME,
    SPREAD_RATIO_NAME,
    MultiplicityStratifiedReco,
    event_multiplicity,
    save_metrics,
)
from hgcal.metrics.reconstruction import (
    ReconstructionCounts,
    drop_small_clusters,
    event_counts,
    reconstruction_report,
)
from hgcal.metrics.shower_distances import shower_distances

CLUE = "clue"
AVERAGE_LINKAGE = "average_linkage"
AGGLOMERATIVE = "agglomerative"
CLUSTERINGS = (CLUE, AVERAGE_LINKAGE, AGGLOMERATIVE)
AVERAGE_LINKAGE_KEY = "average_linkage_reco"
OUTPUT_DIRECTORY = "eval_outputs"


@dataclass(frozen=True)
class AgglomerativeParameters:
    distance_threshold: float = 0.05
    method: str = "average"
    metric: str = "cosine"
    min_cluster_size: int = 1


@dataclass(frozen=True)
class EventArrays:
    embeddings: np.ndarray
    unit_embeddings: np.ndarray
    positions: np.ndarray
    labels: np.ndarray
    energy: np.ndarray
    reco: dict[str, np.ndarray]


def check_plot_dependencies() -> None:
    try:
        import matplotlib  # noqa: F401
        import seaborn  # noqa: F401
    except ImportError as error:
        raise ImportError(
            "Eval outputs need matplotlib and seaborn; install them or pass "
            "--no-eval-outputs"
        ) from error


def route_names(run_dir: Path) -> list[str]:
    return sorted(path.parent.name for path in run_dir.glob("*/EXPORT.json"))


def load_event(shard_path: Path) -> EventArrays | None:
    with np.load(shard_path, allow_pickle=False) as shard:
        is_labelled = shard["truth"] >= 0

        if not bool(is_labelled.any()):
            return None

        reco = {CLUE: shard["reco"][is_labelled]}

        if AVERAGE_LINKAGE_KEY in shard:
            reco[AVERAGE_LINKAGE] = shard[AVERAGE_LINKAGE_KEY][is_labelled]

        return EventArrays(
            embeddings=shard["clustering_points"][is_labelled],
            unit_embeddings=shard["unit"][is_labelled],
            positions=shard["features"][is_labelled, :3],
            labels=shard["truth"][is_labelled],
            energy=shard["energy"][is_labelled],
            reco=reco,
        )


def iter_events(route_dir: Path, export: dict) -> Iterator[EventArrays]:
    for item in export["files"]:
        event = load_event(route_dir / item["file"])

        if event is not None:
            yield event


def reco_labels(
    event: EventArrays,
    clustering: str,
    parameters: AgglomerativeParameters,
) -> np.ndarray | None:

    if clustering != AGGLOMERATIVE:
        return event.reco.get(clustering)

    labels = run_agglomerative(
        event.unit_embeddings,
        parameters.distance_threshold,
        method=parameters.method,
        metric=parameters.metric,
    )

    return drop_small_clusters(labels.astype(np.int64), parameters.min_cluster_size)


def run_report(
    route: str,
    clustering: str,
    counts: ReconstructionCounts,
    n_events: int,
    latent_dimensions: int,
    parameters: AgglomerativeParameters,
) -> str:

    header = f"{route} | clustering: {clustering}"

    if clustering == AGGLOMERATIVE:
        header += (
            f" | distance threshold: {parameters.distance_threshold}"
            f" | linkage: {parameters.method} | metric: {parameters.metric}"
            f" | min cluster size: {parameters.min_cluster_size}"
        )

    return "\n".join(
        [
            header,
            f"events: {n_events} | latent dimensions: {latent_dimensions}",
            reconstruction_report("val", counts),
        ]
    )


def write_route_outputs(
    run_dir: Path,
    route: str,
    output_dir: Path,
    clusterings: tuple[str, ...],
    parameters: AgglomerativeParameters,
) -> list[Path]:

    from hgcal.metrics.multiplicity_plots import (
        plot_by_multiplicity,
        plot_ratios,
        plot_shower_distances,
    )

    route_dir = run_dir / route
    export = json.loads((route_dir / "EXPORT.json").read_text())
    has_latent_space = bool(export.get("latent_space", True))
    stratified = {name: MultiplicityStratifiedReco() for name in clusterings}
    counts = {name: ReconstructionCounts() for name in clusterings}
    latent_dimensions = 0

    for event in iter_events(route_dir, export):
        multiplicity = event_multiplicity(event.labels)
        geometry = event_geometry(event.embeddings, event.labels)
        input_geometry = event_geometry(event.positions, event.labels)
        latent_dimensions = int(event.embeddings.shape[1])
        distances = (
            shower_distances(event.embeddings, event.labels, event.energy)
            if has_latent_space
            else None
        )
        input_distances = shower_distances(
            event.positions, event.labels, event.energy, metric="euclidean"
        )

        for name in clusterings:
            if name == AGGLOMERATIVE and not has_latent_space:
                continue

            labels = reco_labels(event, name, parameters)

            if labels is None:
                continue

            reconstruction = event_counts(labels, event.labels, event.energy)
            counts[name].add(reconstruction)
            stratified[name].add(multiplicity, reconstruction, geometry, distances)
            stratified[name].add_input_geometry(
                multiplicity, input_geometry, input_distances
            )

    written: list[Path] = []
    destination = output_dir / route
    ratio_plots_written = False

    for name in clusterings:
        n_events = stratified[name].n_events

        if not n_events:
            continue

        metrics = stratified[name].metrics()
        report = run_report(
            route,
            name,
            counts[name],
            sum(n_events.values()),
            latent_dimensions,
            parameters,
        )
        print(report)
        destination.mkdir(parents=True, exist_ok=True)
        report_path = destination / f"{route}_{name}_report.txt"
        report_path.write_text(report + "\n")
        metrics_path = destination / f"{route}_{name}_metrics.json"
        save_metrics(metrics, n_events, metrics_path)
        stratified_path = destination / f"{route}_{name}_by_multiplicity.png"
        plot_by_multiplicity(metrics, n_events, f"{route} {name}", stratified_path)
        written.extend([report_path, metrics_path, stratified_path])

        if ratio_plots_written:
            continue

        for ratio_name, kind in (
            (SPREAD_RATIO_NAME, "spread_ratio"),
            (COSINE_RATIO_NAME, "cosine_ratio"),
        ):
            ratio_path = destination / f"{route}_{kind}.png"
            plot_ratios(metrics, n_events, route, ratio_name, ratio_path)
            written.append(ratio_path)

        distance_values = stratified[name].distance_values()
        distances_path = destination / f"{route}_shower_distances.json"
        distances_path.write_text(
            json.dumps({"values": distance_values, "n_events": n_events}, indent=2)
        )
        distances_plot = destination / f"{route}_shower_distances.png"
        written.append(distances_path)

        if plot_shower_distances(distance_values, route, distances_plot):
            written.append(distances_plot)

        ratio_plots_written = True

    return written


def write_eval_outputs(
    run_dir: Path,
    output_dir: Path | None = None,
    routes: list[str] | None = None,
    clusterings: tuple[str, ...] = CLUSTERINGS,
    parameters: AgglomerativeParameters = AgglomerativeParameters(),
) -> list[Path]:

    check_plot_dependencies()
    selected_routes = routes or route_names(run_dir)

    if not selected_routes:
        raise FileNotFoundError(f"No exported routes under {run_dir}")

    destination = output_dir or run_dir / OUTPUT_DIRECTORY
    written: list[Path] = []

    for route in selected_routes:
        written.extend(
            write_route_outputs(run_dir, route, destination, clusterings, parameters)
        )

    return written


def parse_args() -> argparse.Namespace:
    defaults = AgglomerativeParameters()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--route", action="append", default=None)
    parser.add_argument(
        "--clustering", action="append", choices=CLUSTERINGS, default=None
    )
    parser.add_argument(
        "--distance-threshold", type=float, default=defaults.distance_threshold
    )
    parser.add_argument("--linkage-method", default=defaults.method)
    parser.add_argument("--metric", default=defaults.metric)
    parser.add_argument(
        "--min-cluster-size", type=int, default=defaults.min_cluster_size
    )

    return parser.parse_args()


def main() -> None:
    args = parse_args()
    written = write_eval_outputs(
        Path(args.run),
        Path(args.output) if args.output else None,
        args.route,
        tuple(args.clustering or CLUSTERINGS),
        AgglomerativeParameters(
            distance_threshold=float(args.distance_threshold),
            method=str(args.linkage_method),
            metric=str(args.metric),
            min_cluster_size=int(args.min_cluster_size),
        ),
    )

    for path in written:
        print(f"saved {path}")


if __name__ == "__main__":
    main()

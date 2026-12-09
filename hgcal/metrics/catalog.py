"""Every metric this package computes: output key, defining module and meaning.

Several metrics share the words purity, efficiency, contamination and ratio but
use different definitions. Check the "family" and "definition" here before
comparing numbers across workflows. tests/metrics/test_catalog.py fails when a
metric module or an evaluate_event key is missing from this list.
"""

from dataclasses import dataclass
from importlib import import_module
from types import ModuleType


@dataclass(frozen=True)
class Metric:
    key: str
    module: str
    function: str
    family: str
    definition: str

    def implementation(self) -> object:
        module: ModuleType = import_module(f"hgcal.metrics.{self.module}")
        return getattr(module, self.function)


PARTITION = "partition (truth-labelled LCs)"
BENCHMARK = "benchmark shower matching"
CALOEMBED = "CaloEmbed recipe"
ENERGY = "energy attribution"
EMBEDDING = "embedding separability"
RECO = "pooled reconstruction counts (eval-outputs)"
LATENT = "latent geometry (eval-outputs)"

METRICS: tuple[Metric, ...] = (
    Metric(
        "ari",
        "ari",
        "adjusted_rand_index",
        PARTITION,
        "Adjusted Rand index; rejected LCs are singletons by default.",
    ),
    Metric(
        "pair_precision",
        "pair_scores",
        "pair_metrics",
        PARTITION,
        "Shared same-truth/same-reco LC pairs / same-reco pairs.",
    ),
    Metric(
        "pair_recall",
        "pair_scores",
        "pair_metrics",
        PARTITION,
        "Shared same-truth/same-reco LC pairs / same-truth pairs.",
    ),
    Metric(
        "pair_f1",
        "pair_scores",
        "pair_metrics",
        PARTITION,
        "Harmonic mean of pair precision and recall.",
    ),
    Metric(
        "benchmark_matching_efficiency",
        "shower_matching",
        "event_metrics",
        BENCHMARK,
        "One-to-one matched truth showers (truth_cut/reco_cut) / truth showers.",
    ),
    Metric(
        "benchmark_matching_purity",
        "shower_matching",
        "event_metrics",
        BENCHMARK,
        "One-to-one matched showers / labelled reco clusters.",
    ),
    Metric(
        "benchmark_reco_truth_ratio",
        "shower_matching",
        "event_metrics",
        BENCHMARK,
        "Labelled reco clusters / truth showers (no minimum cluster size).",
    ),
    Metric(
        "benchmark_legacy_70pct_truth_efficiency",
        "shower_matching",
        "event_metrics",
        BENCHMARK,
        "Truth showers whose best reco holds >= 70% of their energy / truth showers.",
    ),
    Metric(
        "benchmark_legacy_squared_energy_purity",
        "shower_matching",
        "event_metrics",
        BENCHMARK,
        "Reco clusters with squared-energy impurity < 0.2 / labelled reco clusters.",
    ),
    Metric(
        "caloembed_purity",
        "caloembed_purity",
        "compute_purity",
        CALOEMBED,
        "Reco clusters (>= min_lc LCs) with squared-energy score < 0.2 / such clusters.",
    ),
    Metric(
        "caloembed_efficiency",
        "caloembed_efficiency",
        "compute_efficiency",
        CALOEMBED,
        "CPs whose pointing reco clusters hold >= 50% of their LC energy / all CPs.",
    ),
    Metric(
        "caloembed_reco_sim_ratio",
        "caloembed_number_ratio",
        "compute_number_ratio",
        CALOEMBED,
        "Reco clusters with >= min_lc LCs / CaloParticles in the full list.",
    ),
    Metric(
        "energy_completeness",
        "energy_completeness",
        "energy_completeness_contamination",
        ENERGY,
        "Mean over truth showers of energy in their best reco / shower energy.",
    ),
    Metric(
        "energy_contamination",
        "energy_completeness",
        "energy_completeness_contamination",
        ENERGY,
        "Mean over truth showers of foreign energy fraction in their best reco.",
    ),
    Metric(
        "rejected_energy_fraction_all_lcs",
        "rejected_energy",
        "rejected_energy_fraction",
        ENERGY,
        "Unclustered LC energy / all LC energy.",
    ),
    Metric(
        "rejected_energy_fraction_labelled_lcs",
        "rejected_energy",
        "rejected_energy_fraction",
        ENERGY,
        "Unclustered truth-labelled LC energy / truth-labelled LC energy.",
    ),
    Metric(
        "truth_fragmentation",
        "fragmentation",
        "fragmentation",
        ENERGY,
        "Table: per truth shower reco fragment counts and energy fractions.",
    ),
    Metric(
        "reco_mixing",
        "fragmentation",
        "fragmentation",
        ENERGY,
        "Table: per reco cluster truth showers mixed and dominant fraction.",
    ),
    Metric(
        "energy_attribution_ceiling",
        "energy_ceiling",
        "energy_attribution_ceiling",
        ENERGY,
        "Best achievable energy-weighted assignment with indivisible LCs.",
    ),
    Metric(
        "cosine_knn_purity",
        "knn_purity",
        "knn_purity",
        EMBEDDING,
        "Fraction of each LC's k cosine neighbours with the same truth label.",
    ),
    Metric(
        "recall_at_k",
        "knn_purity",
        "recall_at_k",
        EMBEDDING,
        "Cosine kNN purity with a 1e-12 norm floor.",
    ),
    Metric(
        "contamination_at_k",
        "knn_purity",
        "contamination_at_k",
        EMBEDDING,
        "1 - recall_at_k.",
    ),
    Metric(
        "cosine_roc_auc",
        "pair_roc_auc",
        "roc_auc",
        EMBEDDING,
        "ROC AUC of cosine scores, same-shower vs different-shower sampled pairs.",
    ),
    Metric(
        "reco efficiency",
        "reco_counts",
        "event_counts",
        RECO,
        "Sim showers whose best reco holds >= 70% of their energy / sim showers.",
    ),
    Metric(
        "reco purity",
        "reco_counts",
        "event_counts",
        RECO,
        "Reco clusters with impurity < 0.8 / reco clusters.",
    ),
    Metric(
        "reco multiplicity ratio",
        "reco_counts",
        "event_counts",
        RECO,
        "Reco clusters / sim showers, pooled over events.",
    ),
    Metric(
        "mean intra-cluster spread/mean centroid separation",
        "latent_spread_ratio",
        "spread_ratio",
        LATENT,
        "Mean LC distance to its truth centroid / mean centroid separation.",
    ),
    Metric(
        "median inter-shower distance",
        "shower_distances",
        "shower_distances",
        LATENT,
        "Median cosine distance between 95%-energy-core LCs of different showers.",
    ),
    Metric(
        "99th percentile intra-shower distance",
        "shower_distances",
        "shower_distances",
        LATENT,
        "99th percentile cosine distance between core LCs of the same shower.",
    ),
    Metric(
        "separation margin (median inter - Q99 intra)",
        "shower_distances",
        "shower_distances",
        LATENT,
        "CML paper Delta: median inter-shower minus Q99 intra-shower distance.",
    ),
    Metric(
        "median inter / Q99 intra distance",
        "shower_distances",
        "shower_distances",
        LATENT,
        "Median inter-shower distance / Q99 intra-shower distance.",
    ),
    Metric(
        "mean centroid cosine similarity/mean intra-cluster cosine similarity",
        "latent_cosine_ratio",
        "cosine_ratio",
        LATENT,
        "Mean centroid-centroid cosine / mean LC-to-own-centroid cosine.",
    ),
)

COUNT_KEYS: frozenset[str] = frozenset(
    {
        "benchmark_legacy_70pct_truth_matched",
        "benchmark_legacy_squared_energy_pure",
        "caloembed_n_reco",
        "caloembed_n_sim",
        "clustered_unknown_lc_energy",
        "labelled_lcs",
        "matched_shared_energy",
        "matched_showers",
        "pair_reco",
        "pair_tp",
        "pair_truth",
        "reco_all",
        "reco_labelled",
        "reco_unknown_only",
        "selected_lcs",
        "total_lc_energy",
        "truth_showers",
        "unknown_lc_energy",
        "unknown_lcs",
    }
)

SUPPORT_MODULES: frozenset[str] = frozenset(
    {
        "catalog",
        "validation",
        "geometry",
        "multiplicity",
        "multiplicity_plots",
        "summary",
        "partition",
        "matching",
        "energy",
        "embedding",
        "caloembed",
        "reconstruction",
    }
)


def by_key() -> dict[str, Metric]:
    return {metric.key: metric for metric in METRICS}


def by_family() -> dict[str, list[Metric]]:
    families: dict[str, list[Metric]] = {}
    for metric in METRICS:
        families.setdefault(metric.family, []).append(metric)
    return families

"""Pooled reconstruction efficiency, purity and multiplicity ratio (eval-outputs).

Computed on truth-labelled LCs, pooled over events (counts are summed first):
  reco efficiency         = sim showers whose best reco cluster holds >= 70% of
                            their energy / sim showers
  reco purity             = reco clusters with 1 - (largest sim share of their
                            energy) < 0.8 / reco clusters
  reco multiplicity ratio = reco clusters / sim showers
Reco label -1 is noise and never counted as a cluster.
Output keys: "reco efficiency", "reco purity", "reco multiplicity ratio".
Not the same as CaloEmbed purity/efficiency or benchmark matching scores.
"""

from dataclasses import dataclass

import numpy as np

RECO_EFFICIENCY = "reco efficiency"
RECO_PURITY = "reco purity"
RECO_MULTIPLICITY_RATIO = "reco multiplicity ratio"
LEGACY_OUTPUT_KEYS = {
    "efficiency": RECO_EFFICIENCY,
    "purity": RECO_PURITY,
    "multiplicity ratio": RECO_MULTIPLICITY_RATIO,
}
MATCH_ENERGY_FRACTION = 0.7
PURE_FRACTION_THRESHOLD = 0.8
NOISE_LABEL = -1
ENERGY_FLOOR = 1e-12


@dataclass
class ReconstructionCounts:
    n_sim: int = 0
    n_matched: int = 0
    n_reco: int = 0
    n_pure: int = 0

    def add(self, other: "ReconstructionCounts") -> None:
        self.n_sim += other.n_sim
        self.n_matched += other.n_matched
        self.n_reco += other.n_reco
        self.n_pure += other.n_pure

    @property
    def efficiency(self) -> float:
        return self.n_matched / max(self.n_sim, 1)

    @property
    def purity(self) -> float:
        return self.n_pure / max(self.n_reco, 1)

    @property
    def multiplicity_ratio(self) -> float:
        return self.n_reco / max(self.n_sim, 1)


def drop_small_clusters(labels: np.ndarray, min_cluster_size: int) -> np.ndarray:
    if min_cluster_size <= 1:
        return labels

    _, inverse, counts = np.unique(labels, return_inverse=True, return_counts=True)
    is_small = (counts < min_cluster_size)[inverse]

    return np.where(is_small, NOISE_LABEL, labels)


def event_counts(
    reco_labels: np.ndarray,
    sim_labels: np.ndarray,
    energy: np.ndarray,
) -> ReconstructionCounts:

    energy = np.asarray(energy, dtype=np.float64)
    sim_index = np.unique(sim_labels, return_inverse=True)[1]
    n_sim = int(sim_index.max()) + 1
    sim_energies = np.bincount(sim_index, weights=energy, minlength=n_sim)
    clustered = np.asarray(reco_labels) != NOISE_LABEL

    if not bool(clustered.any()):
        return ReconstructionCounts(n_sim=n_sim)

    reco_index = np.unique(reco_labels[clustered], return_inverse=True)[1]
    n_reco = int(reco_index.max()) + 1
    energy_per_reco_per_sim_cluster = np.zeros((n_reco, n_sim), dtype=np.float64)
    np.add.at(
        energy_per_reco_per_sim_cluster,
        (reco_index, sim_index[clustered]),
        energy[clustered],
    )

    frac_max_sim_energy_in_all_reco = energy_per_reco_per_sim_cluster.max(
        axis=0
    ) / np.maximum(sim_energies, ENERGY_FLOOR)
    n_matched = int((frac_max_sim_energy_in_all_reco >= MATCH_ENERGY_FRACTION).sum())

    reco_energy = energy_per_reco_per_sim_cluster.sum(axis=1)
    impurity = 1.0 - energy_per_reco_per_sim_cluster.max(axis=1) / np.maximum(
        reco_energy, ENERGY_FLOOR
    )
    n_pure = int((impurity < PURE_FRACTION_THRESHOLD).sum())

    return ReconstructionCounts(
        n_sim=n_sim,
        n_matched=n_matched,
        n_reco=n_reco,
        n_pure=n_pure,
    )


def reconstruction_report(name: str, counts: ReconstructionCounts) -> str:
    rows = [
        ("N_sim", str(counts.n_sim)),
        ("N_reco", str(counts.n_reco)),
        (RECO_EFFICIENCY, f"{counts.efficiency:.4f}"),
        (RECO_PURITY, f"{counts.purity:.4f}"),
        (RECO_MULTIPLICITY_RATIO, f"{counts.multiplicity_ratio:.4f}"),
    ]

    return "\n".join(
        [
            f"\n== {name}: reconstruction ==",
            *(f"{label + ':':<27}{value}" for label, value in rows),
        ]
    )

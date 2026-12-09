"""Benchmark one-to-one shower matching and the legacy matched/pure counts.

Overlap is the LC energy shared by each (reco, truth) pair, using only
truth-labelled LCs. A pair is eligible when overlap > 0, overlap >= truth_cut *
truth energy and overlap >= reco_cut * reco energy. The assignment maximises the
number of eligible matches, then their shared energy.
  matching_efficiency = matched / truth showers
  matching_purity     = matched / labelled reco clusters
  reco_truth_ratio    = labelled reco clusters / truth showers
Legacy scores (no one-to-one constraint):
  legacy_70pct_truth_efficiency: truth showers whose best reco holds >= 70% of
    their energy, over truth showers.
  legacy_squared_energy_purity: reco clusters with squared-energy impurity < 0.2,
    over labelled reco clusters.
evaluate_event() prefixes these keys with "benchmark_"; event_metrics() and
summary.summarize() keep the frozen benchmark names.
"""

import numpy as np

from .pair_scores import partition_scores
from .validation import fraction, validate_event


def match_showers(overlap, truth_energy, reco_energy, truth_cut, reco_cut):
    from scipy.optimize import linear_sum_assignment

    if not 0 <= truth_cut <= 1 or not 0 <= reco_cut <= 1:
        raise ValueError("Matching cuts must be in [0,1]")
    overlap = np.asarray(overlap, dtype=float)
    truth_energy, reco_energy = np.asarray(truth_energy), np.asarray(reco_energy)
    if overlap.shape != (len(reco_energy), len(truth_energy)):
        raise ValueError("Overlap shape must be (reco, truth)")
    if not overlap.size:
        return 0, 0.0
    eligible = (
        (overlap > 0)
        & (overlap >= truth_cut * truth_energy[None, :])
        & (overlap >= reco_cut * reco_energy[:, None])
    )
    scaled = overlap / max(1e-300, overlap.max())
    reward = np.where(eligible, min(overlap.shape) + 1 + scaled, 0.0)
    rows, cols = linear_sum_assignment(reward, maximize=True)
    matched = eligible[rows, cols]
    return int(matched.sum()), float(overlap[rows[matched], cols[matched]].sum())


def event_metrics(reco, truth, energy, truth_cut, reco_cut):
    truth, reco, energy = validate_event(truth, reco, energy)
    result = partition_scores(reco, truth)
    energy = energy.astype(np.float64)
    known, clustered = truth >= 0, reco >= 0
    unknown = ~known
    known_clustered = known & clustered
    all_reco = len(np.unique(reco[clustered]))
    truth_ids, truth_ix = np.unique(truth[known], return_inverse=True)
    reco_ids, reco_ix = np.unique(reco[known_clustered], return_inverse=True)
    truth_energy = np.bincount(
        truth_ix, weights=energy[known], minlength=len(truth_ids)
    )
    reco_energy = np.bincount(
        reco_ix, weights=energy[known_clustered], minlength=len(reco_ids)
    )
    overlap = np.zeros((len(reco_ids), len(truth_ids)), dtype=np.float64)
    squared = np.zeros_like(overlap)
    bins = (reco_ix, truth_ix[clustered[known]])
    np.add.at(overlap, bins, energy[known_clustered])
    np.add.at(squared, bins, energy[known_clustered] ** 2)
    matched, matched_energy = match_showers(
        overlap, truth_energy, reco_energy, truth_cut, reco_cut
    )
    legacy_matched = legacy_pure = 0
    if overlap.size:
        legacy_fraction = overlap.max(axis=0) / truth_energy.clip(min=1e-12)
        legacy_score = 1 - squared.max(axis=1) / squared.sum(axis=1).clip(min=1e-12)
        legacy_matched = int((legacy_fraction >= 0.7).sum())
        legacy_pure = int((legacy_score < 0.2).sum())
    n_truth, n_reco = len(truth_ids), len(reco_ids)
    result.update(
        {
            "selected_lcs": len(truth),
            "labelled_lcs": int(known.sum()),
            "unknown_lcs": int(unknown.sum()),
            "truth_showers": n_truth,
            "reco_labelled": n_reco,
            "reco_all": all_reco,
            "reco_unknown_only": all_reco - n_reco,
            "reco_truth_ratio": fraction(n_reco, n_truth),
            "matched_showers": matched,
            "matched_shared_energy": matched_energy,
            "matching_efficiency": fraction(matched, n_truth),
            "matching_purity": fraction(matched, n_reco),
            "total_lc_energy": float(energy.sum()),
            "unknown_lc_energy": float(energy[unknown].sum()),
            "clustered_unknown_lc_energy": float(energy[unknown & clustered].sum()),
            "legacy_70pct_truth_matched": legacy_matched,
            "legacy_squared_energy_pure": legacy_pure,
            "legacy_70pct_truth_efficiency": fraction(legacy_matched, n_truth),
            "legacy_squared_energy_purity": fraction(legacy_pure, n_reco),
        }
    )
    return result

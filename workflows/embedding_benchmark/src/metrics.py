"""Average-linkage clustering, labelled LC scores and energy matching."""

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import pdist
from scipy.stats import rankdata


def normalize(embeddings):
    values = np.asarray(embeddings, dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError("Non-finite embeddings in evaluation")
    norm = np.linalg.norm(values, axis=1, keepdims=True)
    return np.divide(values, norm, out=np.zeros_like(values), where=norm > 0)


def build_linkage(unit_embeddings):
    if len(unit_embeddings) < 2:
        return None
    distance = pdist(unit_embeddings, metric="cosine")
    # A zero embedding has cosine similarity zero with every other distinct LC.
    distance = np.nan_to_num(distance, nan=1.0)
    return linkage(np.clip(distance, 0, 2), method="average")


def cut_tree(tree, n, threshold, min_cluster_size):
    labels = fcluster(tree, t=threshold, criterion="distance") if tree is not None else np.ones(n, dtype=int)
    _, inverse, counts = np.unique(labels, return_inverse=True, return_counts=True)
    return np.where(counts[inverse] >= min_cluster_size, inverse, -1)


def fraction(numerator, denominator):
    return numerator / denominator if denominator else None


def choose2(n):
    return n * (n - 1) // 2


def pairs_in_groups(groups):
    _, counts = np.unique(groups, return_counts=True)
    return int(choose2(counts).sum())


def partition_scores(reco, truth):
    known = truth >= 0
    truth, reco = truth[known], reco[known].copy()
    noise = reco < 0
    # Treat every rejected LC as its own singleton for partition scores.
    reco[noise] = -1 - np.arange(noise.sum())
    truth_pairs = pairs_in_groups(truth)
    reco_pairs = pairs_in_groups(reco)
    _, counts = np.unique(np.column_stack((truth, reco)), axis=0, return_counts=True)
    shared_pairs = int(choose2(counts).sum())
    total = choose2(len(truth))
    ari = None
    if total:
        denominator = total * (truth_pairs + reco_pairs) - 2 * truth_pairs * reco_pairs
        ari = 2 * (total * shared_pairs - truth_pairs * reco_pairs) / denominator if denominator else 1.0
    return {
        "ari": ari, "pair_tp": shared_pairs, "pair_reco": reco_pairs, "pair_truth": truth_pairs,
        "pair_precision": fraction(shared_pairs, reco_pairs),
        "pair_recall": fraction(shared_pairs, truth_pairs),
    }


def match_showers(overlap, truth_energy, reco_energy, truth_cut, reco_cut):
    if not overlap.size:
        return 0, 0.0
    eligible = ((overlap > 0) & (overlap >= truth_cut * truth_energy[None, :])
                & (overlap >= reco_cut * reco_energy[:, None]))
    # First maximize eligible matches, then shared energy among those assignments.
    scaled = overlap / max(1e-300, overlap.max())
    reward = np.where(eligible, min(overlap.shape) + 1 + scaled, 0.0)
    rows, cols = linear_sum_assignment(reward, maximize=True)
    matched = eligible[rows, cols]
    return int(matched.sum()), float(overlap[rows[matched], cols[matched]].sum())


def event_metrics(reco, truth, energy, truth_cut, reco_cut):
    result = partition_scores(reco, truth)
    energy = energy.astype(np.float64)
    known = truth >= 0
    clustered = reco >= 0
    unknown = ~known
    known_clustered = known & clustered
    all_reco = len(np.unique(reco[clustered]))
    truth_ids, truth_ix = np.unique(truth[known], return_inverse=True)
    reco_ids, reco_ix = np.unique(reco[known_clustered], return_inverse=True)
    truth_energy = np.bincount(truth_ix, weights=energy[known], minlength=len(truth_ids))
    reco_energy = np.bincount(reco_ix, weights=energy[known_clustered], minlength=len(reco_ids))
    overlap = np.zeros((len(reco_ids), len(truth_ids)), dtype=np.float64)
    squared = np.zeros_like(overlap)
    bins = (reco_ix, truth_ix[clustered[known]])
    np.add.at(overlap, bins, energy[known_clustered])
    np.add.at(squared, bins, energy[known_clustered] ** 2)
    matched, matched_energy = match_showers(overlap, truth_energy, reco_energy, truth_cut, reco_cut)
    legacy_matched = legacy_pure = 0
    if overlap.size:
        legacy_fraction = overlap.max(axis=0) / truth_energy.clip(min=1e-12)
        legacy_score = 1 - squared.max(axis=1) / squared.sum(axis=1).clip(min=1e-12)
        legacy_matched = int((legacy_fraction >= 0.7).sum())
        legacy_pure = int((legacy_score < 0.2).sum())
    n_truth, n_reco = len(truth_ids), len(reco_ids)
    result.update({
        "selected_lcs": len(truth), "labelled_lcs": int(known.sum()), "unknown_lcs": int(unknown.sum()),
        "truth_showers": n_truth, "reco_labelled": n_reco, "reco_all": all_reco,
        "reco_unknown_only": all_reco - n_reco,
        "reco_truth_ratio": fraction(n_reco, n_truth),
        "matched_showers": matched, "matched_shared_energy": matched_energy,
        "matching_efficiency": fraction(matched, n_truth), "matching_purity": fraction(matched, n_reco),
        "total_lc_energy": float(energy.sum()), "unknown_lc_energy": float(energy[unknown].sum()),
        "clustered_unknown_lc_energy": float(energy[unknown & clustered].sum()),
        "legacy_70pct_truth_matched": legacy_matched, "legacy_squared_energy_pure": legacy_pure,
        "legacy_70pct_truth_efficiency": fraction(legacy_matched, n_truth),
        "legacy_squared_energy_purity": fraction(legacy_pure, n_reco),
    })
    return result


def sample_pairs(labels, max_per_class, seed):
    """Uniformly sample unordered labelled pairs per class without building an N×N table."""
    known = np.flatnonzero(labels >= 0)
    ordered = known[np.argsort(labels[known], kind="stable")]
    sorted_labels = labels[ordered]
    ends = sorted_labels.searchsorted(sorted_labels, side="right")
    rng = np.random.default_rng(seed)

    def sample(counts, starts):
        cumulative = np.cumsum(counts)
        total = int(cumulative[-1]) if len(cumulative) else 0
        ranks = rng.choice(total, size=min(total, max_per_class), replace=False) if total else np.empty(0, dtype=int)
        rows = cumulative.searchsorted(ranks, side="right")
        columns = starts[rows] + ranks - (cumulative[rows] - counts[rows])
        return np.column_stack((ordered[rows], ordered[columns]))

    next_row = np.arange(1, len(ordered) + 1)
    positive = sample(ends - next_row, next_row)
    negative = sample(len(ordered) - ends, ends)
    return positive, negative


def cosine_scores(unit_embeddings, pairs):
    left, right = pairs.T
    return np.clip(np.einsum("ij,ij->i", unit_embeddings[left], unit_embeddings[right]), -1, 1)


def roc_auc(positive, negative):
    n_pos, n_neg = len(positive), len(negative)
    if not n_pos or not n_neg:
        return None
    ranks = rankdata(np.concatenate((positive, negative)), method="average")
    return float((ranks[:n_pos].sum() - choose2(n_pos + 1)) / (n_pos * n_neg))


def summarize(rows, scores):
    """Report macro ARI and count-weighted pair, reconstruction and matching ratios."""
    aris = [row["ari"] for row in rows if row["ari"] is not None]
    pos, neg = (np.concatenate(part) for part in zip(*scores))

    def total(key):
        return sum(row[key] for row in rows)

    return {
        "events": len(rows), "ari_events": len(aris), "mean_event_ari": fraction(sum(aris), len(aris)),
        "events_no_truth": sum(row["truth_showers"] == 0 for row in rows),
        "selected_lcs": total("selected_lcs"), "labelled_lcs": total("labelled_lcs"),
        "truth_showers": total("truth_showers"), "reco_labelled": total("reco_labelled"),
        "reco_all": total("reco_all"), "reco_unknown_only": total("reco_unknown_only"),
        "reco_truth_ratio": fraction(total("reco_labelled"), total("truth_showers")),
        "pair_tp": total("pair_tp"), "pair_reco": total("pair_reco"), "pair_truth": total("pair_truth"),
        "pair_precision": fraction(total("pair_tp"), total("pair_reco")),
        "pair_recall": fraction(total("pair_tp"), total("pair_truth")),
        "matched_showers": total("matched_showers"),
        "matching_efficiency": fraction(total("matched_showers"), total("truth_showers")),
        "matching_purity": fraction(total("matched_showers"), total("reco_labelled")),
        "total_lc_energy": total("total_lc_energy"), "unknown_lc_energy": total("unknown_lc_energy"),
        "clustered_unknown_lc_energy": total("clustered_unknown_lc_energy"),
        "unknown_energy_fraction": fraction(total("unknown_lc_energy"), total("total_lc_energy")),
        "legacy_70pct_truth_efficiency": fraction(total("legacy_70pct_truth_matched"), total("truth_showers")),
        "legacy_squared_energy_purity": fraction(total("legacy_squared_energy_pure"), total("reco_labelled")),
        "auc_positive_pairs": len(pos), "auc_negative_pairs": len(neg), "cosine_roc_auc": roc_auc(pos, neg),
    }

from __future__ import annotations

from math import comb

import numpy as np


def _valid(truth: np.ndarray, pred: np.ndarray) -> np.ndarray:
    truth = np.asarray(truth)
    pred = np.asarray(pred)
    if truth.shape != pred.shape or truth.ndim != 1:
        raise ValueError("truth and pred must be 1-D arrays of equal length")
    return truth >= 0


def _contingency(truth: np.ndarray, pred: np.ndarray) -> np.ndarray:
    _, ti = np.unique(truth, return_inverse=True)
    _, pi = np.unique(pred, return_inverse=True)
    table = np.zeros((ti.max() + 1, pi.max() + 1), dtype=np.int64)
    np.add.at(table, (ti, pi), 1)
    return table


def adjusted_rand_index(truth, pred) -> float:
    """Hubert–Arabie ARI over nodes with known truth; pred -1 counts as its own group."""
    mask = _valid(truth, pred)
    truth, pred = np.asarray(truth)[mask], np.asarray(pred)[mask]
    n = truth.size
    if n < 2:
        return float("nan")
    table = _contingency(truth, pred)
    sum_ij = sum(comb(int(v), 2) for v in table.ravel())
    sum_a = sum(comb(int(v), 2) for v in table.sum(axis=1))
    sum_b = sum(comb(int(v), 2) for v in table.sum(axis=0))
    total = comb(n, 2)
    expected = sum_a * sum_b / total
    maximum = 0.5 * (sum_a + sum_b)
    if maximum == expected:
        return 1.0
    return float((sum_ij - expected) / (maximum - expected))


def pair_metrics(truth, pred) -> dict[str, float]:
    """Precision/recall/F1 over unordered node pairs with known truth.

    A pair is positive if both nodes share a truth group; predicted positive if
    both share a predicted group with id >= 0 (noise nodes never pair).
    """
    mask = _valid(truth, pred)
    truth, pred = np.asarray(truth)[mask], np.asarray(pred)[mask]
    if truth.size < 2:
        return {"pair_precision": float("nan"), "pair_recall": float("nan"), "pair_f1": float("nan")}
    same_truth = truth[:, None] == truth[None, :]
    same_pred = (pred[:, None] == pred[None, :]) & (pred[:, None] >= 0)
    upper = np.triu(np.ones_like(same_truth, dtype=bool), k=1)
    tp = int((same_truth & same_pred & upper).sum())
    fp = int((~same_truth & same_pred & upper).sum())
    fn = int((same_truth & ~same_pred & upper).sum())
    precision = tp / (tp + fp) if tp + fp else float("nan")
    recall = tp / (tp + fn) if tp + fn else float("nan")
    f1 = (2 * precision * recall / (precision + recall)) if (tp + fp and tp + fn and tp) else (0.0 if tp + fp and tp + fn else float("nan"))
    return {"pair_precision": precision, "pair_recall": recall, "pair_f1": f1}


def group_counts(truth, pred) -> dict[str, float]:
    """Truth/pred group counts plus merge and split rates.

    merged: fraction of truth groups whose dominant predicted group is also the
    dominant predicted group of another truth group. split: fraction of truth
    groups whose nodes span more than one predicted group (noise excluded).
    """
    mask = _valid(truth, pred)
    truth, pred = np.asarray(truth)[mask], np.asarray(pred)[mask]
    truth_ids = np.unique(truth)
    pred_ids = np.unique(pred[pred >= 0])
    dominant = {}
    split = 0
    for t in truth_ids:
        p = pred[truth == t]
        assigned = p[p >= 0]
        if assigned.size == 0:
            dominant[t] = None
            continue
        ids, counts = np.unique(assigned, return_counts=True)
        dominant[t] = int(ids[np.argmax(counts)])
        if ids.size > 1:
            split += 1
    owners: dict[int, int] = {}
    for t, d in dominant.items():
        if d is not None:
            owners[d] = owners.get(d, 0) + 1
    merged = sum(1 for d in dominant.values() if d is not None and owners[d] > 1)
    n_t = max(len(truth_ids), 1)
    return {
        "n_truth_groups": float(len(truth_ids)),
        "n_pred_groups": float(len(pred_ids)),
        "merge_rate": merged / n_t,
        "split_rate": split / n_t,
        "noise_fraction": float((pred < 0).mean()) if pred.size else float("nan"),
    }


def energy_completeness_contamination(truth, pred, energy) -> dict[str, float]:
    """Energy-weighted proxies using dominant-label sums (not CMS fraction-aware scores).

    For each truth group, take the predicted group holding most of its energy:
    completeness = that energy / truth-group energy; contamination = energy in
    the predicted group from other truth groups / predicted-group energy.
    Averaged over truth groups, weighted equally.
    """
    mask = _valid(truth, pred)
    truth, pred = np.asarray(truth)[mask], np.asarray(pred)[mask]
    energy = np.asarray(energy, dtype=float)[mask]
    comps, conts = [], []
    for t in np.unique(truth):
        in_t = truth == t
        e_t = energy[in_t].sum()
        assigned = pred[in_t] >= 0
        if not assigned.any() or e_t <= 0:
            comps.append(0.0)
            conts.append(float("nan"))
            continue
        ids = np.unique(pred[in_t & (pred >= 0)])
        best = max(ids, key=lambda p: energy[in_t & (pred == p)].sum())
        e_shared = energy[in_t & (pred == best)].sum()
        e_pred = energy[pred == best].sum()
        comps.append(e_shared / e_t)
        conts.append((e_pred - e_shared) / e_pred if e_pred > 0 else float("nan"))
    return {
        "energy_completeness": float(np.mean(comps)) if comps else float("nan"),
        "energy_contamination": float(np.nanmean(conts)) if conts and not np.all(np.isnan(conts)) else float("nan"),
    }


def knn_purity(embeddings, truth, k: int = 16, metric: str = "cosine") -> float:
    """Mean fraction of a node's k nearest embedding neighbours sharing its truth group.

    Readout-independent diagnostic. Nodes with unknown truth are excluded both
    as queries and as neighbours.
    """
    truth = np.asarray(truth)
    x = np.asarray(embeddings, dtype=float)
    mask = truth >= 0
    x, truth = x[mask], truth[mask]
    n = x.shape[0]
    if n < 2:
        return float("nan")
    k = min(k, n - 1)
    if metric == "cosine":
        norms = np.linalg.norm(x, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        xn = x / norms
        dist = 1.0 - xn @ xn.T
    elif metric == "euclidean":
        sq = (x * x).sum(axis=1)
        dist = np.sqrt(np.maximum(sq[:, None] + sq[None, :] - 2 * x @ x.T, 0.0))
    else:
        raise ValueError("metric must be 'cosine' or 'euclidean'")
    np.fill_diagonal(dist, np.inf)
    neighbours = np.argpartition(dist, k - 1, axis=1)[:, :k]
    same = truth[neighbours] == truth[:, None]
    return float(same.mean())


def evaluate_event(truth, pred, energy=None, embeddings=None, k: int = 16) -> dict[str, float]:
    """All metrics for one event in a flat dict."""
    out: dict[str, float] = {"ari": adjusted_rand_index(truth, pred)}
    out.update(pair_metrics(truth, pred))
    out.update(group_counts(truth, pred))
    if energy is not None:
        out.update(energy_completeness_contamination(truth, pred, energy))
    if embeddings is not None:
        out["knn_purity"] = knn_purity(embeddings, truth, k=k)
    return out

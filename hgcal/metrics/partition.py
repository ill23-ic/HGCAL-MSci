import numpy as np


def undefined_value(policy):
    if policy not in ("none", "nan", "zero"):
        raise ValueError("undefined must be none, nan or zero")
    return {"none": None, "nan": float("nan"), "zero": 0.0}[policy]


def fraction(numerator, denominator, undefined="none"):
    missing = undefined_value(undefined)
    return numerator / denominator if denominator else missing


def validate_labels(truth, reco):
    truth, reco = np.asarray(truth), np.asarray(reco)
    if truth.ndim != 1 or truth.shape != reco.shape:
        raise ValueError("truth and reco must be equal-length 1-D integer arrays")
    if truth.size and (truth.dtype.kind not in "iu" or reco.dtype.kind not in "iu"):
        raise ValueError("truth and reco must be integer labels")
    return truth.astype(np.int64), reco.astype(np.int64)


def choose2(n):
    return n * (n - 1) // 2


def pairs_in_groups(groups):
    _, counts = np.unique(groups, return_counts=True)
    return int(choose2(counts).sum())


def _counts(truth, reco, rejected):
    truth, reco = validate_labels(truth, reco)
    known = truth >= 0
    truth, reco = truth[known], reco[known].copy()
    if rejected not in ("singletons", "group"):
        raise ValueError("rejected must be singletons or group")
    noise = reco < 0
    if rejected == "singletons":
        reco[noise] = -1 - np.arange(noise.sum())
    else:
        reco[noise] = -1
    _, counts = np.unique(np.column_stack((truth, reco)), axis=0, return_counts=True)
    return (
        len(truth),
        pairs_in_groups(truth),
        pairs_in_groups(reco),
        int(choose2(counts).sum()),
    )


def adjusted_rand_index(truth, reco, *, rejected="singletons", undefined="none"):
    missing = undefined_value(undefined)
    n, a, b, shared = _counts(truth, reco, rejected)
    total = choose2(n)
    if not total:
        return missing
    if rejected == "group":
        expected = a * b / total
        maximum = 0.5 * (a + b)
        return (
            (shared - expected) / (maximum - expected) if maximum != expected else 1.0
        )
    denominator = total * (a + b) - 2 * a * b
    return 2 * (total * shared - a * b) / denominator if denominator else 1.0


def partition_scores(reco, truth):
    _, a, b, shared = _counts(truth, reco, "singletons")
    return dict(
        ari=adjusted_rand_index(truth, reco),
        pair_tp=shared,
        pair_reco=b,
        pair_truth=a,
        pair_precision=fraction(shared, b),
        pair_recall=fraction(shared, a),
    )


def pair_metrics(truth, reco, *, undefined="none"):
    missing = undefined_value(undefined)
    _, truth_pairs, reco_pairs, shared = _counts(truth, reco, "singletons")
    precision = fraction(shared, reco_pairs, undefined)
    recall = fraction(shared, truth_pairs, undefined)
    if undefined == "zero":
        f1 = fraction(2 * shared, truth_pairs + reco_pairs, undefined)
    elif not truth_pairs or not reco_pairs:
        f1 = missing
    else:
        f1 = 2 * precision * recall / (precision + recall) if shared else 0.0
    return dict(pair_precision=precision, pair_recall=recall, pair_f1=f1)

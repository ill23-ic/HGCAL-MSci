"""Input checks and undefined-value policy shared by every per-event metric."""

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


def validate_event(truth, reco, energy):
    truth, reco = validate_labels(truth, reco)
    energy = np.asarray(energy)
    if (
        energy.shape != truth.shape
        or not np.isfinite(energy).all()
        or (energy < 0).any()
    ):
        raise ValueError(
            "energy must be a finite nonnegative vector aligned with labels"
        )
    return truth, reco, energy


def choose2(n):
    return n * (n - 1) // 2


def pairs_in_groups(groups):
    _, counts = np.unique(groups, return_counts=True)
    return int(choose2(counts).sum())


def pair_counts(truth, reco, rejected):
    """(n, truth pairs, reco pairs, shared pairs) over truth-labelled LCs.

    rejected="singletons" makes every rejected LC its own reco group, so rejected
    LCs never form a positive pair; "group" pools them into one reco group.
    """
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

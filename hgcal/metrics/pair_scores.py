"""Pair-counting precision, recall and F1 over truth-labelled LC pairs.

A pair is positive in truth when both LCs share a truth label and positive in
reco when both share a nonnegative reco label; rejected LCs never form positive
pairs. precision = shared / reco pairs, recall = shared / truth pairs.
F1 with undefined="zero" is 2*shared / (truth pairs + reco pairs); otherwise it
is undefined when either pair count is zero.
Output keys: "pair_precision", "pair_recall", "pair_f1".

partition_scores() is the benchmark-compatible variant that also returns ARI
and the raw pair counts ("pair_tp", "pair_reco", "pair_truth").
"""

from .ari import adjusted_rand_index
from .validation import fraction, pair_counts, undefined_value


def partition_scores(reco, truth):
    _, a, b, shared = pair_counts(truth, reco, "singletons")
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
    _, truth_pairs, reco_pairs, shared = pair_counts(truth, reco, "singletons")
    precision = fraction(shared, reco_pairs, undefined)
    recall = fraction(shared, truth_pairs, undefined)
    if undefined == "zero":
        f1 = fraction(2 * shared, truth_pairs + reco_pairs, undefined)
    elif not truth_pairs or not reco_pairs:
        f1 = missing
    else:
        f1 = 2 * precision * recall / (precision + recall) if shared else 0.0
    return dict(pair_precision=precision, pair_recall=recall, pair_f1=f1)

"""Adjusted Rand index (ARI) between truth and reco partitions of one event.

Only truth-labelled LCs (truth >= 0) are scored. Rejected reco LCs (reco < 0)
are singletons by default (rejected="singletons") or one shared group
(rejected="group"). Fewer than two scored LCs gives the `undefined` policy
value; a degenerate denominator gives 1.0.
Output key: "ari".
"""

from .validation import choose2, pair_counts, undefined_value


def adjusted_rand_index(truth, reco, *, rejected="singletons", undefined="none"):
    missing = undefined_value(undefined)
    n, a, b, shared = pair_counts(truth, reco, rejected)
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

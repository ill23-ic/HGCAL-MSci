from math import isfinite
from numbers import Integral, Real

import numpy as np

from .embedding import roc_auc
from .partition import fraction


def event_mean(values):
    values = [value for value in values if value is not None and np.isfinite(value)]
    return fraction(sum(values), len(values))


def pooled_ratio(rows, numerator, denominator):
    return fraction(
        sum(row[numerator] for row in rows), sum(row[denominator] for row in rows)
    )


def summarize(rows, scores):
    if len(rows) != len(scores):
        raise ValueError("Expected one positive/negative score pair per event row")
    aris = [row["ari"] for row in rows if row["ari"] is not None]
    pos, neg = (
        (np.concatenate(part) for part in zip(*scores))
        if scores
        else (np.empty(0), np.empty(0))
    )

    def total(key):
        return sum(row[key] for row in rows)

    result = {
        "events": len(rows),
        "ari_events": len(aris),
        "mean_event_ari": fraction(sum(aris), len(aris)),
        "events_no_truth": sum(row["truth_showers"] == 0 for row in rows),
        "reco_truth_ratio": fraction(total("reco_labelled"), total("truth_showers")),
        "pair_precision": fraction(total("pair_tp"), total("pair_reco")),
        "pair_recall": fraction(total("pair_tp"), total("pair_truth")),
        "matching_efficiency": fraction(
            total("matched_showers"), total("truth_showers")
        ),
        "matching_purity": fraction(total("matched_showers"), total("reco_labelled")),
        "unknown_energy_fraction": fraction(
            total("unknown_lc_energy"), total("total_lc_energy")
        ),
        "legacy_70pct_truth_efficiency": fraction(
            total("legacy_70pct_truth_matched"), total("truth_showers")
        ),
        "legacy_squared_energy_purity": fraction(
            total("legacy_squared_energy_pure"), total("reco_labelled")
        ),
        "auc_positive_pairs": len(pos),
        "auc_negative_pairs": len(neg),
        "cosine_roc_auc": roc_auc(pos, neg),
    }
    for key in (
        "selected_lcs",
        "labelled_lcs",
        "truth_showers",
        "reco_labelled",
        "reco_all",
        "reco_unknown_only",
        "pair_tp",
        "pair_reco",
        "pair_truth",
        "matched_showers",
        "total_lc_energy",
        "unknown_lc_energy",
        "clustered_unknown_lc_energy",
    ):
        result[key] = total(key)
    return result


def _event_identity(value):
    if isinstance(value, Integral) and not isinstance(value, bool):
        return int(value)
    if isinstance(value, str) and value.strip():
        return value
    if isinstance(value, (list, tuple)) and value:
        return tuple(_event_identity(part) for part in value)
    raise ValueError(
        "event_id must be an integer, a nonempty string, or a nonempty list or tuple of IDs"
    )


def paired_bootstrap(
    left, right, metric, *, draws=20000, seed=20261203, confidence=0.95
):
    """Bootstrap right-minus-left scores for identical source events and ordered LC selections."""
    if draws < 1 or not 0 < confidence < 1:
        raise ValueError("Expected positive draws and confidence in (0,1)")
    identity_fields = ["event_id", "source_sha256", "selection_digest"]

    def index(rows):
        result = {}
        for row in rows:
            for field in identity_fields[1:]:
                if not isinstance(row.get(field), str) or not row[field].strip():
                    raise ValueError(f"Every row needs a nonempty {field}")
            key = _event_identity(row.get("event_id"))
            if key in result:
                raise ValueError("Duplicate event identity")
            result[key] = row
        return result

    a, b = index(left), index(right)
    if not a or a.keys() != b.keys():
        raise ValueError(
            "Paired cohorts must contain the same nonempty event identities"
        )
    differences = []
    for key in sorted(a, key=repr):
        if a[key]["source_sha256"] != b[key]["source_sha256"]:
            raise ValueError("Paired source hashes differ")
        if a[key]["selection_digest"] != b[key]["selection_digest"]:
            raise ValueError("Paired LC selections differ")
        x, y = a[key][metric], b[key][metric]
        if not all(isinstance(value, Real) and isfinite(value) for value in (x, y)):
            raise ValueError(
                "Paired metric values must be finite; select a common cohort explicitly"
            )
        x, y = (
            int(value) if isinstance(value, Integral) else float(value)
            for value in (x, y)
        )
        delta = y - x
        if not isfinite(delta):
            raise ValueError("Paired metric differences must be finite")
        differences.append(delta)
    differences = np.asarray(differences, dtype=float)
    rng = np.random.default_rng(seed)
    samples = np.empty(draws)
    for i in range(draws):
        samples[i] = differences[
            rng.integers(len(differences), size=len(differences))
        ].mean()
    low, high = np.quantile(samples, [(1 - confidence) / 2, (1 + confidence) / 2])
    return dict(
        mean_difference=float(differences.mean()),
        low=float(low),
        high=float(high),
        events=len(differences),
        draws=draws,
        seed=seed,
        confidence=confidence,
        direction="right-minus-left",
        identity_fields=identity_fields,
    )

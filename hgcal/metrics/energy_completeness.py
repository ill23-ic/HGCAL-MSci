"""Energy completeness and contamination, averaged over truth showers.

On truth-labelled LCs, for each truth shower the best reco cluster is the one
sharing most of its energy.
  completeness  = shared energy / truth shower energy (0 when no reco overlaps)
  contamination = (best reco energy - shared) / best reco energy
Both are equal-weight means over truth showers; contamination ignores showers
without a best reco (NaN). Output keys: "energy_completeness",
"energy_contamination". Not the same as knn_purity contamination_at_k.
"""

import numpy as np

from .validation import validate_event


def energy_completeness_contamination(truth, reco, energy):
    truth, reco, energy = validate_event(truth, reco, energy)
    known = truth >= 0
    truth, reco, energy = truth[known], reco[known], energy.astype(float)[known]
    completeness, contamination = [], []
    for group in np.unique(truth):
        selected = truth == group
        total = energy[selected].sum()
        ids = np.unique(reco[selected & (reco >= 0)])
        if not len(ids) or total <= 0:
            completeness.append(0.0)
            contamination.append(np.nan)
            continue
        best = max(ids, key=lambda p: energy[selected & (reco == p)].sum())
        shared = energy[selected & (reco == best)].sum()
        reco_energy = energy[reco == best].sum()
        completeness.append(shared / total)
        contamination.append(
            (reco_energy - shared) / reco_energy if reco_energy > 0 else np.nan
        )
    return dict(
        energy_completeness=float(np.mean(completeness)) if completeness else np.nan,
        energy_contamination=float(np.nanmean(contamination))
        if contamination and not np.all(np.isnan(contamination))
        else np.nan,
    )

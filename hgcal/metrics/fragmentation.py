"""Per-truth fragmentation and per-reco mixing tables.

Per truth shower: reco clusters touching it, clusters holding >= fragment_cut of
its energy, effective fragments (assigned E)^2 / sum(overlap^2), assigned and
largest-fragment fractions. Per reco cluster: truth showers it mixes, significant
ones, and its dominant-truth energy fraction.
Output tables: "truth_fragmentation", "reco_mixing".
"""

import numpy as np

from .validation import validate_event


def fragmentation(truth, reco, energy, fragment_cut=0.05):
    if not 0 < fragment_cut <= 1:
        raise ValueError("fragment_cut must be in (0,1]")
    truth, reco, energy = validate_event(truth, reco, energy)
    energy = energy.astype(float)
    particles, reconstructed = [], []
    for group in np.unique(truth[truth >= 0]):
        mask = truth == group
        assigned = mask & (reco >= 0)
        ids, inverse = np.unique(reco[assigned], return_inverse=True)
        overlap = np.bincount(inverse, weights=energy[assigned], minlength=len(ids))
        total, assigned_e = energy[mask].sum(), overlap.sum()
        particles.append(
            dict(
                truth_id=int(group),
                retained_truth_energy=float(total),
                n_reco_with_lc=len(ids),
                n_reco_positive_energy=int((overlap > 0).sum()),
                n_reco_significant=int((overlap >= fragment_cut * total).sum())
                if total > 0
                else np.nan,
                effective_fragments=float(assigned_e**2 / (overlap @ overlap))
                if assigned_e > 0
                else np.nan,
                assigned_fraction=float(assigned_e / total) if total > 0 else np.nan,
                largest_fragment_fraction=float(overlap.max() / total)
                if len(overlap) and total > 0
                else (0.0 if total > 0 else np.nan),
            )
        )
    known = truth >= 0
    for group in np.unique(reco[(reco >= 0) & known]):
        mask = (reco == group) & known
        ids, inverse = np.unique(truth[mask], return_inverse=True)
        overlap = np.bincount(inverse, weights=energy[mask], minlength=len(ids))
        total = overlap.sum()
        reconstructed.append(
            dict(
                reco_id=int(group),
                n_truth_with_lc=len(ids),
                n_truth_significant=int((overlap >= fragment_cut * total).sum())
                if total > 0
                else np.nan,
                dominant_truth_fraction=float(overlap.max() / total)
                if total > 0
                else np.nan,
            )
        )
    return particles, reconstructed

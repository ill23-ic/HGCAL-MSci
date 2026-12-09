import numpy as np

from .matching import validate_event
from .partition import fraction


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


def rejected_energy_fraction(truth, reco, energy, *, denominator, undefined="none"):
    truth, reco, energy = validate_event(truth, reco, energy)
    if denominator not in ("all", "labelled"):
        raise ValueError("denominator must be all or labelled")
    selected = np.ones(len(truth), dtype=bool) if denominator == "all" else truth >= 0
    rejected = energy[selected & (reco < 0)].sum(dtype=np.float64)
    total = energy[selected].sum(dtype=np.float64)
    return fraction(float(rejected), float(total), undefined)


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


def energy_attribution_ceiling(e_by_label):
    values = np.asarray(e_by_label)
    if values.ndim != 2 or not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("Expected a finite nonnegative LC-by-truth energy matrix")
    total = float(values.sum())
    if total <= 0:
        return dict(
            ceiling=np.nan, unavoidable_misassignment=np.nan, mixed_node_fraction=np.nan
        )
    best = float(values.max(1).sum())
    return dict(
        ceiling=best / total,
        unavoidable_misassignment=1 - best / total,
        mixed_node_fraction=float(((values > 0).sum(1) > 1).mean()),
    )

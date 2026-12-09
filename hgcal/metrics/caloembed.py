import numpy as np

from .matching import validate_event

REFERENCE_COMMIT = "e4eeb293a71e35a403884183c32b0d2e194581d4"


def _inputs(cluster_ids, weights, lc_cp_idx, cp_energies):
    truth, reco, weights = validate_event(lc_cp_idx, cluster_ids, weights)
    cp = np.asarray(cp_energies)
    if cp.ndim != 1 or not np.isfinite(cp).all() or (cp < 0).any():
        raise ValueError(
            "cp_energies must contain every CaloParticle, including those with no LCs"
        )
    if (truth < 0).any() or (truth >= len(cp)).any():
        raise ValueError(
            "CaloEmbed requires valid nonnegative CaloParticle indices for all LCs"
        )
    return reco, weights, truth, cp


def _columns(rows, schema):
    return {
        key: np.asarray([row[i] for row in rows], dtype=dtype)
        for i, (key, dtype) in enumerate(schema)
    }


def compute_purity(
    cluster_ids, weights, lc_cp_idx, cp_energies, min_lc=3, score_threshold=0.2
):
    reco, weights, truth, cp = _inputs(cluster_ids, weights, lc_cp_idx, cp_energies)
    if min_lc < 1 or not 0 <= score_threshold <= 1:
        raise ValueError("min_lc must be positive and score_threshold in [0,1]")
    rows = []
    squares = weights.astype(np.float64) ** 2
    ids, counts = np.unique(reco[reco >= 0], return_counts=True)
    for group, count in zip(ids, counts):
        if count < min_lc:
            continue
        selected = reco == group
        overlap = np.bincount(
            truth[selected], weights=squares[selected], minlength=len(cp)
        )
        best = int(overlap.argmax())
        total = squares[selected].sum()
        score = 1.0 - overlap[best] / total if total else np.nan
        rows.append(
            (
                group,
                count,
                float(weights[selected].sum()),
                best,
                cp[best],
                score,
                score < score_threshold,
            )
        )
    return _columns(
        rows,
        [
            ("reco_id", np.int32),
            ("n_lc", np.int32),
            ("reco_energy", np.float64),
            ("matched_cp_idx", np.int32),
            ("matched_cp_energy", np.float64),
            ("score", np.float64),
            ("is_pure", bool),
        ],
    )


def compute_efficiency(
    cluster_ids,
    weights,
    lc_cp_idx,
    cp_energies,
    purity_result,
    efficiency_threshold=0.5,
):
    reco, weights, truth, cp = _inputs(cluster_ids, weights, lc_cp_idx, cp_energies)
    if not 0 <= efficiency_threshold <= 1:
        raise ValueError("efficiency_threshold must be in [0,1]")
    rows = []
    for particle, cp_energy in enumerate(cp):
        selected = truth == particle
        total = float(weights[selected].sum())
        pointing = purity_result["reco_id"][purity_result["matched_cp_idx"] == particle]
        captured = float(weights[selected & np.isin(reco, pointing)].sum())
        efficiency = captured / total if total > 0 else 0.0
        rows.append(
            (
                particle,
                cp_energy,
                captured,
                total,
                efficiency,
                efficiency >= efficiency_threshold,
            )
        )
    return _columns(
        rows,
        [
            ("cp_idx", np.int32),
            ("cp_energy", np.float64),
            ("shared_energy", np.float64),
            ("total_lc_energy", np.float64),
            ("efficiency", np.float64),
            ("is_efficient", bool),
        ],
    )


def compute_number_ratio(purity_result, n_cp):
    if n_cp < 0:
        raise ValueError("n_cp must be nonnegative")
    n_reco = len(purity_result["reco_id"])
    return dict(n_reco=n_reco, n_sim=n_cp, ratio=float(n_reco / n_cp) if n_cp else 0.0)

"""CaloEmbed CaloParticle efficiency (pinned recipe).

For each CaloParticle, every qualifying reco cluster whose matched CP (from
caloembed_purity) is this CP is combined, and
  efficiency = energy of this CP's LCs inside those clusters / all its LC energy.
The CP is efficient when efficiency >= efficiency_threshold (default 0.5); a CP
with no retained LCs has efficiency 0.
Output key: "caloembed_efficiency" = mean of is_efficient over the full CP list.
Not the same as reco_counts "reco efficiency" or benchmark matching_efficiency.
"""

import numpy as np

from .caloembed_purity import _columns, _inputs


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

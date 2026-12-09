"""Fraction of LC energy left unclustered (reco label < 0).

denominator="all" uses every LC; denominator="labelled" only truth-labelled LCs.
Output keys: "rejected_energy_fraction_all_lcs",
"rejected_energy_fraction_labelled_lcs".
"""

import numpy as np

from .validation import fraction, validate_event


def rejected_energy_fraction(truth, reco, energy, *, denominator, undefined="none"):
    truth, reco, energy = validate_event(truth, reco, energy)
    if denominator not in ("all", "labelled"):
        raise ValueError("denominator must be all or labelled")
    selected = np.ones(len(truth), dtype=bool) if denominator == "all" else truth >= 0
    rejected = energy[selected & (reco < 0)].sum(dtype=np.float64)
    total = energy[selected].sum(dtype=np.float64)
    return fraction(float(rejected), float(total), undefined)

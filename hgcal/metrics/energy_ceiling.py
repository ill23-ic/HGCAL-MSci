"""Energy-attribution ceiling from an LC-by-truth energy matrix.

ceiling = sum over LCs of their largest single-truth energy / total energy: the
best achievable energy-weighted assignment when LCs are indivisible.
Also returns unavoidable_misassignment = 1 - ceiling and the fraction of LCs
with energy from more than one truth.
"""

import numpy as np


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

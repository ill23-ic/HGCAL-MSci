import math

import numpy as np

from hgcal_lab.eval.extras import contamination_at_k, energy_attribution_ceiling, recall_at_k


def test_recall_at_k_hand():
    z = np.array([[1, 0], [1, 0.01], [0, 1], [0, 1.01]], float)
    y = np.array([0, 0, 1, 1])
    assert recall_at_k(z, y, k=1) == 1.0 and recall_at_k(z, y, k=2) == 0.5
    assert math.isclose(contamination_at_k(z, y, k=2), 0.5)
    assert recall_at_k(np.vstack([z, [[0.5, 0.5]]]), np.append(y, -1), k=1) == 1.0


def test_energy_ceiling_hand():
    # node0: 10 from s0 ; node1: 6 from s0 + 4 from s1 ; node2: 5 from s1
    # total 25 ; best = 10 + 6 + 5 = 21 -> ceiling 0.84 ; mixed fraction 1/3
    e = np.array([[10, 0], [6, 4], [0, 5]], float)
    out = energy_attribution_ceiling(e)
    assert math.isclose(out["ceiling"], 0.84) and math.isclose(out["mixed_node_fraction"], 1 / 3)

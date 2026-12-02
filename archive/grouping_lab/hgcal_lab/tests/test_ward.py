import numpy as np
import pytest

from hgcal_lab.readout.ward import ward_readout


def test_ward_two_blobs_threshold_between_scales():
    rng = np.random.default_rng(0)
    a = np.array([1.0, 0, 0]) + 0.02 * rng.standard_normal((10, 3))
    b = np.array([0, 1.0, 0]) + 0.02 * rng.standard_normal((10, 3))
    lab = ward_readout(np.vstack([a, b]), threshold=0.5)
    assert len(set(lab[:10])) == 1 and len(set(lab[10:])) == 1 and lab[0] != lab[10]
    # tiny threshold -> every node separate; huge -> one cluster
    assert len(set(ward_readout(np.vstack([a, b]), threshold=1e-6))) == 20
    assert len(set(ward_readout(np.vstack([a, b]), threshold=100.0))) == 1


def test_ward_edge_cases():
    assert ward_readout(np.array([[0.3, 0.4]]), threshold=1.0).tolist() == [0]
    with pytest.raises(ValueError):
        ward_readout(np.zeros((3, 2)), threshold=0.0)

import numpy as np
import pytest

from hgcal_lab.readout.clue import clue
from hgcal_lab.readout.density import density_readout, density_scores, kth_neighbour_distance


def two_blobs(sep=2.0, n=6, seed=0):
    rng = np.random.default_rng(seed)
    a = rng.normal(0, 0.05, size=(n, 3)) + np.array([0, 0, 1.0])
    b = rng.normal(0, 0.05, size=(n, 3)) + np.array([sep, 0, 1.0])
    return np.vstack([a, b]), np.array([0] * n + [1] * n)


def test_kth_distance_hand_values():
    z = np.array([[0.0], [1.0], [3.0]])
    assert np.allclose(kth_neighbour_distance(z, 1), [1, 1, 2])
    assert np.allclose(kth_neighbour_distance(z, 2), [3, 2, 3])
    assert np.allclose(kth_neighbour_distance(z, 99), [3, 2, 3])   # k clipped to n-1
    assert np.allclose(density_scores(z, k=1, tau=0.5, normalise=False), np.exp(-np.array([1, 1, 2]) / 0.5))


def test_two_blobs_recovered_and_no_unassigned():
    z, truth = two_blobs()
    labels, info = density_readout(z, k=3, tau=0.1, t_beta=0.05, t_d=0.5, normalise=False, return_info=True)
    assert len(info["centres"]) == 2 and not info["fallback_used"]
    assert (labels >= 0).all()
    assert len(set(labels[:6])) == 1 and len(set(labels[6:])) == 1 and labels[0] != labels[6]


def test_min_separation_prevents_duplicate_centres():
    z, _ = two_blobs()
    # tiny t_d: every candidate becomes its own centre; large t_d: at most one centre per blob
    many = density_readout(z, k=3, tau=0.1, t_beta=0.0, t_d=1e-6, normalise=False, return_info=True)[1]["centres"]
    few = density_readout(z, k=3, tau=0.1, t_beta=0.0, t_d=1.0, normalise=False, return_info=True)[1]["centres"]
    assert len(many) == 12 and len(few) == 2


def test_fallback_policies_and_singletons():
    z = np.array([[0.0, 1.0], [10.0, 1.0], [20.0, 1.0]])            # sparse: all beta ~ 0 with tau small
    lab, info = density_readout(z, k=1, tau=0.1, t_beta=0.5, t_d=1.0, normalise=False, return_info=True)
    assert info["fallback_used"] and lab.tolist() == [0, 0, 0]
    lab2 = density_readout(z, k=1, tau=0.1, t_beta=0.5, t_d=1.0, normalise=False, fallback="unassigned")
    assert lab2.tolist() == [-1, -1, -1]
    assert density_readout(np.array([[0.3, 0.4]]), k=5, tau=0.1, t_beta=0.5, t_d=1.0).tolist() == [0]
    with pytest.raises(ValueError):
        density_readout(z, k=1, tau=0.1, t_beta=0.5, t_d=0.0)


def test_permutation_consistency_and_distinct_from_clue():
    z, truth = two_blobs(sep=0.6)
    rng = np.random.default_rng(1)
    perm = rng.permutation(len(z))
    a = density_readout(z, k=3, tau=0.1, t_beta=0.05, t_d=0.3, normalise=False)
    b = density_readout(z[perm], k=3, tau=0.1, t_beta=0.05, t_d=0.3, normalise=False)
    same_a = a[:, None] == a[None, :]
    same_b = b[:, None] == b[None, :]
    assert (same_b == same_a[perm][:, perm]).all()
    # hard CLUE with an outlier-producing setting leaves -1 labels; the paper readout never does
    z2 = np.vstack([z, [[5.0, 5.0, 5.0]]])
    assert (clue(z2, dc=0.3, rhoc=2) == -1).any()
    assert (density_readout(z2, k=3, tau=0.1, t_beta=0.05, t_d=0.3, normalise=False) >= 0).all()


def test_paper_table1_transcription_is_complete():
    from hgcal_lab.readout.density import PAPER_TABLE1, PAPER_GRAPH_K, PAPER_TAU
    assert set(PAPER_TABLE1) == {"EM", "HAD", "Mixed"} and PAPER_GRAPH_K == 24 and PAPER_TAU == 0.1
    for model in PAPER_TABLE1.values():
        assert set(model) == {"CML", "OC"}
        for row in model.values():
            assert set(row) == {"delta_agg", "t_beta", "t_d"} and all(v > 0 for v in row.values())
    assert PAPER_TABLE1["EM"]["CML"] == {"delta_agg": 8.0, "t_beta": 0.4, "t_d": 0.45}
    assert PAPER_TABLE1["HAD"]["OC"] == {"delta_agg": 11.0, "t_beta": 0.1, "t_d": 0.35}

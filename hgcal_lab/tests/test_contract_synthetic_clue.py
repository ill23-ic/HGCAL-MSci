import numpy as np
import pytest

from hgcal_lab.data.contract import Event, read_jsonl_gz, write_jsonl_gz
from hgcal_lab.data.synthetic import make_dataset, make_event
from hgcal_lab.readout.clue import clue


def test_event_validation_and_features():
    e = Event(np.array([[0, 0, 0], [20, 0, 0]], float), [1.0, 3.0], [0, 1])
    f = e.features()
    # centre = energy-weighted: x = (0*1+20*3)/4 = 15 ; rel x = -15, +5 ; /20 -> -0.75, 0.25
    assert np.allclose(f[:, 0], [-0.75, 0.25])
    # log1p(E)/2
    assert np.allclose(f[:, 3], [np.log1p(1.0) / 2, np.log1p(3.0) / 2])
    g = e.graph_coordinates()
    assert np.allclose(g[:, 0], [-1.5, 0.5])
    with pytest.raises(ValueError):
        Event(np.zeros((2, 3)), [1.0, -1.0], [0, 0])
    with pytest.raises(ValueError):
        Event(np.zeros((2, 3)), [1.0, 1.0], [0, -2])


def test_clue_weights_hand_values():
    e = Event(np.zeros((3, 3)), [1.0, 4.0, 4.0], [0, 0, 0])
    # mean E = 3 ; (E/3)^0.5 = 0.5774, 1.1547, 1.1547 ; mean = 0.9623 ; normalised -> 0.6, 1.2, 1.2
    assert np.allclose(e.clue_weights(), [0.6, 1.2, 1.2], atol=1e-6)


def test_jsonl_roundtrip(tmp_path):
    events = make_dataset(3, seed=1)
    path = tmp_path / "nano_v3_lc_all.jsonl.gz"
    write_jsonl_gz(path, events)
    back = list(read_jsonl_gz(path))
    assert len(back) == 3
    for a, b in zip(events, back):
        assert np.allclose(a.xyz, b.xyz) and np.allclose(a.energy, b.energy) and (a.labels == b.labels).all()


def test_synthetic_properties():
    rng = np.random.default_rng(0)
    e = make_event(rng, n_showers=4, mixed_fraction=0.2, unknown_fraction=0.05)
    assert set(np.unique(e.labels)) <= set(range(-1, 4))
    assert (e.energy > 0).all()
    assert e.layer is not None and e.layer.max() < 47
    sub = e.subsample(50, rng)
    assert sub.n == 50 and sub.meta["original_nodes"] == e.n
    perm = rng.permutation(sub.n)
    p = sub.permuted(perm)
    assert np.allclose(p.features(), sub.features()[perm], atol=1e-4)  # float32 summation order


def test_clue_two_blobs_hand_derived():
    # Blob A: 4 points at x=0,0.1,0.2,0.3 ; Blob B: 3 points at x=10,10.1,10.2 ; outlier at x=50.
    # dc=1: rho = 4 for A points, 3 for B points, 1 for outlier.
    # A: highest rho ties -> index order: point 0 is the seed (no higher), delta=inf >= dc.
    # Others in A: nearest higher within 0.3 < dc -> followers of 0.
    # B: point 4 has rho=3 < 4 -> nearest higher is in A at distance ~9.7 >= dc, rho 3 >= rhoc=2 -> seed.
    # Outlier: rho=1 < rhoc, delta ~39.7 > dc -> -1.
    x = np.array([[0], [0.1], [0.2], [0.3], [10], [10.1], [10.2], [50]], float)
    labels = clue(x, dc=1.0, rhoc=2.0)
    assert labels.tolist() == [0, 0, 0, 0, 1, 1, 1, -1]
    # weights change density: give the outlier weight 5 so rho=5 -> it becomes a seed
    w = np.array([1, 1, 1, 1, 1, 1, 1, 5.0])
    labels_w = clue(x, w, dc=1.0, rhoc=2.0)
    assert labels_w[7] >= 0 and len(set(labels_w.tolist())) == 3


def test_clue_follower_chain_through_non_seed():
    # chain: densities 3 (seed) -> 2 -> 1, each 0.5 apart; dc=0.6, rhoc=1.5
    # point2 (rho? all within dc of neighbours) -> compute: x=0,0.5,1.0 ; dc=0.6
    # rho0 = w0 + w1 ; rho1 = w0+w1+w2 ; rho2 = w1+w2 with w=(2,1,0.5): rho = 3, 3.5, 1.5
    # seed = point1 (highest, delta inf). point0: nearest higher = 1 (d .5 < dc) -> follower.
    # point2: rho 1.5 >= rhoc -> not outlier; nearest higher = 1 -> follower. All label 0.
    x = np.array([[0.0], [0.5], [1.0]])
    assert clue(x, np.array([2, 1, 0.5]), dc=0.6, rhoc=1.5).tolist() == [0, 0, 0]

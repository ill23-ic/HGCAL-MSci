"""Scientific invariants: Euclidean scale, unknown truth, matched inputs and established CLUE."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT), str(ROOT / "workflows")]

import numpy as np
import pytest
import torch
from learned_coordinates_clue.local_attention import LocalAttentionEncoder
from learned_coordinates_clue.train_and_cluster import (
    SAMPLES,
    decode,
    diagnostics,
    hard_clue,
    load_subset,
    margin_loss,
)

from hgcal.data.contract import Event, write_jsonl_gz
from hgcal.data.manifest import build_split_manifest


def test_euclidean_coordinates_and_existing_normalised_default():
    torch.manual_seed(1)
    f, xyz = torch.randn(12, 4), torch.randn(12, 3)
    old = LocalAttentionEncoder(embedding_dim=3, dropout=0).eval()
    new = LocalAttentionEncoder(
        embedding_dim=3, dropout=0, normalize_output=False
    ).eval()
    new.load_state_dict(old.state_dict())
    z = new(f, xyz)
    assert z.shape == (12, 3) and not torch.allclose(z.norm(dim=1), torch.ones(12))
    assert torch.allclose(old(f, xyz), torch.nn.functional.normalize(z, dim=1))
    perm = torch.randperm(12)
    assert torch.allclose(new(f[perm], xyz[perm]), z[perm], atol=1e-5)


def test_margin_geometry_unknown_and_event_local_labels():
    y = torch.tensor([3, 3, 8, 8, -1])
    z = torch.tensor(
        [[0.0, 0, 0], [0.0, 0, 0], [4.0, 0, 0], [4.0, 0, 0], [999.0, 0, 0]],
        requires_grad=True,
    )
    loss = margin_loss(z, y)
    assert loss.item() == pytest.approx(0.008)
    assert torch.allclose(loss, margin_loss(z[:4], y[:4]))
    loss.backward()
    assert torch.isfinite(z.grad).all() and torch.equal(z.grad[-1], torch.zeros(3))
    collapsed = torch.zeros(4, 3)
    assert margin_loss(collapsed, y[:4]).item() == pytest.approx(9.0)


def test_outliers_are_not_one_predicted_cluster():
    y, w = np.array([0, 0, 1, 1, -1]), np.ones(5)
    assert diagnostics(y, y, w)["pair_f1"] == 1
    result = diagnostics(y, np.full(5, -1), w)
    assert result["pair_f1"] == 0 and result["n_clusters"] == 0
    assert diagnostics(y, np.zeros(5), w)["pair_f1"] < 1


def test_established_clue_separates_two_compact_clouds():
    x = np.array(
        [[0.0, 0, 0], [0.01, 0, 0], [4.0, 0, 0], [4.01, 0, 0]], dtype=np.float32
    )
    labels = hard_clue(x, np.ones(4, dtype=np.float32), 0.1, 0.7)
    assert labels[0] == labels[1] >= 0
    assert labels[2] == labels[3] >= 0
    assert labels[0] != labels[2]


def test_round_robin_split_and_fixed_selections(tmp_path):
    paths = []
    for i, sample in enumerate(SAMPLES):
        p = tmp_path / sample / "chunk00/nano_v3_lc_all.jsonl.gz"
        p.parent.mkdir(parents=True)
        e = Event(
            np.arange(60).reshape(20, 3), np.ones(20), np.arange(20) % 2, (1, 1, i)
        )
        write_jsonl_gz(p, [e])
        paths.append(p)
    m = build_split_manifest(tmp_path, {"train": paths}, "test", 42)
    events, selection = load_subset(tmp_path, m, "train", 4, 8, 42)
    assert [e.meta["source"].split("/")[0] for e in events] == SAMPLES
    again, _ = load_subset(tmp_path, m, "train", 4, 8, 42)
    assert all(
        a.meta["selection_digest"] == b.meta["selection_digest"]
        for a, b in zip(events, again)
    )
    # A label permutation cannot alter node selection or feature/graph transforms.
    e = events[0]
    f, xyz = e.features(), e.graph_coordinates()
    e.labels[:] = -1
    assert np.array_equal(f, e.features()) and np.array_equal(
        xyz, e.graph_coordinates()
    )
    assert len(selection.entries) == 4


def test_reject_fractional_generator_labels():
    record = {
        "run": 1,
        "luminosityBlock": 1,
        "event": 1,
        "layer_clusters": {"x": [0], "y": [0], "z": [0], "E": [1], "gen_idx": [0.5]},
        "genparticles": {"energy": [1]},
    }
    with pytest.raises(ValueError, match="integer"):
        decode(record, "example", 0)

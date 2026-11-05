import numpy as np
import pytest

from hgcal_lab.data.manifest import MismatchError, SelectionManifest
from hgcal_lab.data.synthetic import make_dataset
from hgcal_lab.eval.compare import compare_report, event_rows, macro
from hgcal_lab.eval.predictions import PredictionStore, check_aligned, degenerate_controls, record_from_event, replay
from hgcal_lab.readout.clue import clue
from hgcal_lab.readout.ward import ward_readout


def _store(tmp_path, name, events, labels_fn, embed_fn=None, shard_size=2):
    st = PredictionStore.create(tmp_path / name, model_id="m", objective_id="o", readout_id=name, split="val",
                                data_source="SYNTHETIC make_dataset", shard_size=shard_size)
    for e in events:
        st.add(record_from_event(e, "val", labels=labels_fn(e), embedding=None if embed_fn is None else embed_fn(e)))
    return st.close()


def test_store_roundtrip_shards_and_identity(tmp_path):
    es = make_dataset(5, seed=1)
    sel = SelectionManifest("val", 40, seed=3)
    for e in es:
        sel.add(e)
    sub = [sel.select(e) for e in es]
    st = _store(tmp_path, "geo", sub, lambda e: clue(e.graph_coordinates(), e.clue_weights(), dc=0.5, rhoc=2), lambda e: e.graph_coordinates())
    assert len(st.index["shards"]) == 3 and st.index["n_events"] == 5
    back = list(PredictionStore.open(tmp_path / "geo"))
    assert len(back) == 5 and back[0].node_count == 40 and back[0].embedding.shape == (40, 3)
    assert (back[2].original_lc_indices == sub[2].meta["original_lc_indices"]).all()
    assert back[2].selection_digest == sub[2].meta["selection_digest"]
    assert (back[1].truth_labels == sub[1].labels).all()


def test_check_aligned_rejects_different_selection(tmp_path):
    es = make_dataset(3, seed=2)
    sel_a, sel_b = SelectionManifest("val", 30, seed=1), SelectionManifest("val", 30, seed=2)
    for e in es:
        sel_a.add(e); sel_b.add(e)
    a = _store(tmp_path, "a", [sel_a.select(e) for e in es], lambda e: np.zeros(e.n, int))
    b = _store(tmp_path, "b", [sel_b.select(e) for e in es], lambda e: np.zeros(e.n, int))
    a2 = _store(tmp_path, "a2", [sel_a.select(e) for e in es], lambda e: np.arange(e.n))
    assert check_aligned({"a": a, "a2": a2})["n_events"] == 3
    with pytest.raises(MismatchError, match="different LC indices"):
        check_aligned({"a": a, "b": b})
    c = _store(tmp_path, "c", [sel_a.select(e) for e in es[:2]], lambda e: np.zeros(e.n, int))
    with pytest.raises(MismatchError, match="event sets differ"):
        check_aligned({"a": a, "c": c})


def test_replay_two_readouts_and_report(tmp_path):
    es = make_dataset(4, seed=3, separation=12.0, sigma_t=0.5)
    sel = SelectionManifest("val", 60, seed=1)
    for e in es:
        sel.add(e)
    sub = [sel.select(e) for e in es]
    emb = _store(tmp_path, "emb", sub, lambda e: None, lambda e: e.graph_coordinates())
    assert all(r.labels is None for r in emb)
    with pytest.raises(ValueError, match="no predicted labels"):
        event_rows(emb)
    cl = replay(emb, tmp_path / "clue", lambda z, r: clue(z, dc=0.5, rhoc=2), readout_id="hard_clue", readout_parameters={"dc": 0.5, "rhoc": 2})
    wd = replay(emb, tmp_path / "ward", lambda z, r: ward_readout(z, 3.0, normalise=False), readout_id="ward", readout_parameters={"t": 3.0})
    bad = replay(emb, tmp_path / "bad", lambda z, r: 1 / 0, readout_id="boom", readout_parameters={})
    assert bad.index["status_counts"] and all(r.evaluation_status.startswith("readout_failed") for r in bad)
    rep = compare_report({"clue": cl, "ward": wd, "bad": bad}, tmp_path / "rep", title="t", data_source="SYNTHETIC")
    md = (tmp_path / "rep" / "report.md").read_text()
    assert "SYNTHETIC" in md and "all_one_cluster" in md and "label_shuffle" in md
    assert rep["summary"]["ward"]["ari"] > 0.1 and np.isfinite(rep["summary"]["clue"]["ari"]) and rep["controls"]["perfect"]["ari"] == 1.0
    assert rep["summary"]["bad"]["n_failed"] == 4 and np.isnan(rep["summary"]["bad"]["ari"])
    assert rep["controls"]["all_one_cluster"]["pair_recall"] == 1.0
    # all_unassigned: pair metrics have no predicted pairs -> precision nan; ARI sees one shared group
    assert np.isnan(rep["controls"]["all_unassigned"]["pair_precision"])
    assert rep["controls"]["all_unassigned"]["noise_fraction"] == 1.0


def test_degenerate_controls_shapes():
    t = np.array([0, 0, 1, -1])
    c = degenerate_controls(t)
    assert c["all_one_cluster"].tolist() == [0, 0, 0, 0] and c["singletons"].tolist() == [0, 1, 2, 3]
    assert c["all_unassigned"].tolist() == [-1] * 4 and c["perfect"].tolist() == [0, 0, 1, -1]
    assert macro([{"status": "ok", "ari": 0.5}, {"status": "x", "ari": float("nan")}])["n_failed"] == 1

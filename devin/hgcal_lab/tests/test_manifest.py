import numpy as np
import pytest

from hgcal_lab.data.contract import read_jsonl_gz, write_jsonl_gz
from hgcal_lab.data.manifest import (MismatchError, SelectionManifest, SplitManifest, apply_selection, build_split_manifest,
                                     check_same_inputs, event_key, selection_digest, stable_selection)
from hgcal_lab.data.synthetic import make_dataset


def _files(tmp_path, n_files=3, n_events=4):
    d = tmp_path / "data"; (d / "nA").mkdir(parents=True); (d / "nB").mkdir()
    paths = []
    for i in range(n_files):
        p = d / ("nA" if i % 2 == 0 else "nB") / f"chunk{i:02d}.jsonl.gz"
        write_jsonl_gz(p, make_dataset(n_events, seed=10 + i, points_per_layer=1))
        paths.append(p)
    return d, paths


def test_reader_sets_stable_event_keys(tmp_path):
    d, paths = _files(tmp_path)
    es = list(read_jsonl_gz(paths[0], source="nA/chunk00.jsonl.gz"))
    assert es[0].meta["event_key"] == "nA/chunk00.jsonl.gz#0@1/1/0" and es[3].meta["record_index"] == 3
    assert event_key(es[1]) == es[1].meta["event_key"]
    # identical run/lumi/event in another file must give a different key
    es2 = list(read_jsonl_gz(paths[1], source="nB/chunk01.jsonl.gz"))
    assert es2[0].event_id == es[0].event_id and event_key(es2[0]) != event_key(es[0])


def test_stable_selection_is_deterministic_label_blind_and_order_sensitive():
    a = stable_selection("k", 500, 64, seed=42)
    b = stable_selection("k", 500, 64, seed=42)
    c = stable_selection("k", 500, 64, seed=43)
    e = stable_selection("k", 500, 64, seed=42, epoch=0)
    assert (a == b).all() and len(a) == 64 and (np.diff(a) > 0).all()
    assert not (a == c).all() and not (a == e).all()
    assert (stable_selection("k", 50, 64, seed=42) == np.arange(50)).all()
    assert selection_digest(a) != selection_digest(a[::-1])          # same set, different order


def test_apply_selection_records_provenance_and_rejects_bad_indices():
    e = make_dataset(1, seed=3)[0]
    idx = stable_selection(event_key(e), e.n, 20, seed=1)
    s = apply_selection(e, idx)
    assert s.n == 20 and (s.meta["original_lc_indices"] == idx).all() and s.meta["original_nodes"] == e.n
    assert np.allclose(s.xyz, e.xyz[idx]) and (s.labels == e.labels[idx]).all()
    with pytest.raises(MismatchError):
        apply_selection(e, np.array([0, 0, 1]))
    with pytest.raises(MismatchError):
        apply_selection(e, np.array([e.n]))


def test_split_manifest_verify_detects_change(tmp_path):
    d, paths = _files(tmp_path)
    m = build_split_manifest(d, {"train": paths[:2], "val": paths[2:]}, rule="test", seed=0)
    m.write(tmp_path / "split.json")
    back = SplitManifest.read(tmp_path / "split.json")
    assert back.verify(d)["files"] == 3 and [p.name for p in back.paths(d, "val")] == ["chunk02.jsonl.gz"]
    write_jsonl_gz(paths[2], make_dataset(2, seed=99, points_per_layer=1))   # file content changes
    with pytest.raises(MismatchError, match="digest changed"):
        back.verify(d)
    paths[0].unlink()
    with pytest.raises(MismatchError, match="missing"):
        back.verify(d, hash_files=False)


def test_selection_manifest_roundtrip_and_mismatch(tmp_path):
    es = make_dataset(5, seed=4)
    m = SelectionManifest("val", max_nodes=30, seed=7)
    for e in es:
        m.add(e)
    m.write(tmp_path / "sel.jsonl")
    back = SelectionManifest.read(tmp_path / "sel.jsonl")
    assert back.digest() == m.digest() and len(back.entries) == 5
    s1, s2 = m.select(es[0]), back.select(es[0])
    assert s1.meta["selection_digest"] == s2.meta["selection_digest"] and s1.n == min(30, es[0].n)
    other = make_dataset(1, seed=5)[0]
    with pytest.raises(MismatchError, match="not in selection manifest"):
        back.select(other)
    shorter = es[0].permuted(np.arange(es[0].n - 1))
    shorter.meta["event_key"] = event_key(es[0])
    with pytest.raises(MismatchError, match="expects"):
        back.select(shorter)
    # tampering with the file is detected
    text = (tmp_path / "sel.jsonl").read_text().splitlines()
    text[1] = text[1].replace('"indices": [', '"indices": [0, ', 1)
    (tmp_path / "sel.jsonl").write_text("\n".join(text) + "\n")
    with pytest.raises(MismatchError):
        SelectionManifest.read(tmp_path / "sel.jsonl")


def test_check_same_inputs():
    a = {"event_key": "k", "selection_digest": "x"}
    check_same_inputs(a, dict(a))
    with pytest.raises(MismatchError):
        check_same_inputs(a, {"event_key": "k", "selection_digest": "y"})

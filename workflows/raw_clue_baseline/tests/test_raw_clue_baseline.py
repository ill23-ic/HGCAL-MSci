import json
import subprocess
import sys
from pathlib import Path

import caloembed
import h5py
import numpy as np
import pandas as pd
import pytest
from caloembed.data.loader import iter_hdf5_events
from caloembed.metrics.physics import (
    compute_efficiency,
    compute_number_ratio,
    compute_purity,
)
from raw_clue_baseline.caloembed_adapter import compatible_clue
from raw_clue_baseline.hdf5_schema import associations, validate_file
from raw_clue_baseline.prediction_store import PredictionStore
from raw_clue_baseline.run_raw_clue import identity, main
from raw_clue_baseline.synthetic_hdf5 import write_fixture

from hgcal.data.manifest import MismatchError, SelectionManifest


def score(labels, truth, energy, ncp):
    """Call the external scorer on hand-computable arrays; no local metric clone."""
    labels, truth, energy = (
        np.array(labels),
        np.array(truth),
        np.array(energy, np.float32),
    )
    cp_energy = np.ones(ncp, np.float32) * 20
    p = compute_purity(labels, energy, truth, cp_energy)
    e = compute_efficiency(labels, energy, truth, cp_energy, p)
    return p, e, compute_number_ratio(p, ncp)


def test_perfect_two_showers():
    p, e, n = score([0] * 3 + [1] * 3, [0] * 3 + [1] * 3, [1, 2, 3] * 2, 2)
    assert p["score"].tolist() == [0, 0]
    assert p["is_pure"].tolist() == [True, True]
    assert e["efficiency"].tolist() == [1, 1]
    assert n == {"n_reco": 2, "n_sim": 2, "ratio": 1.0}


def test_two_showers_merged_tie_chooses_lower_cp():
    p, e, n = score([0] * 6, [0] * 3 + [1] * 3, [1] * 6, 2)
    assert p["score"].tolist() == [0.5]
    assert p["matched_cp_idx"].tolist() == [0]
    assert p["is_pure"].tolist() == [False]
    # Matching does NOT require a pure object: even the impure merge captures CP0.
    assert e["efficiency"].tolist() == [1, 0]
    assert n["ratio"] == 0.5


def test_fragmented_shower_efficiency_is_blind_to_fragmentation():
    p, e, n = score([0] * 3 + [1] * 3, [0] * 6, [1] * 6, 1)
    assert p["score"].tolist() == [0, 0]
    assert e["efficiency"].tolist() == [1]
    assert n["ratio"] == 2


def test_fractional_lc_is_preserved_but_primary_is_hard_argmax(tmp_path):
    path = write_fixture(tmp_path)
    assert validate_file(path, synthetic=True) == [12] * 4
    t = associations(path, 3)
    shared = t["coo_lc_idx"] == 2
    assert t["coo_cp_idx"][shared].tolist() == [0, 1]
    assert t["coo_fraction"][shared].tolist() == pytest.approx([0.6, 0.4])
    p, e, n = score([0] * 3, [0] * 3, [2, 1, 1], 2)
    assert p["score"].tolist() == [0]
    assert e["efficiency"].tolist() == [1, 0]
    # Documented secondary LC-level fractional squared-difference proxy is different.
    fraction_score = ((1 - 0.6) * 2) ** 2 / (2**2 + 1**2 + 1**2)
    assert fraction_score == pytest.approx(8 / 75)
    assert fraction_score != p["score"][0]


def test_outliers_and_small_objects_are_filtered():
    p, e, n = score([0, 0, -1, -1], [0] * 4, [1] * 4, 1)
    assert len(p["score"]) == 0 and e["efficiency"].tolist() == [0]
    assert n["ratio"] == 0


def test_thresholds_strict_purity_inclusive_efficiency():
    ids, weights, truth, cp = (
        np.zeros(4, int),
        np.array([2, 2, 1, 1], np.float32),
        np.array([0, 0, 1, 1]),
        np.ones(2),
    )
    boundary = compute_purity(ids, weights, truth, cp)["score"][0]
    assert not compute_purity(ids, weights, truth, cp, score_threshold=boundary)[
        "is_pure"
    ][0]
    p, e, n = score([0, 0, 0, -1, -1, -1], [0] * 6, [1] * 6, 1)
    assert e["efficiency"].tolist() == [0.5] and e["is_efficient"].tolist() == [True]


@pytest.mark.parametrize(
    "key,value,message",
    [
        ("lc/offsets", None, "missing lc/offsets"),
        ("event/n_lc", [11, 12, 12, 12], "n_lc/offsets"),
        ("truth/argmax_cp_idx", None, "missing truth/argmax_cp_idx"),
        ("truth/coo_lc_idx", 99, "identity outside event"),
        ("truth/coo_cp_idx", 99, "identity outside event"),
        ("truth/argmax_cp_idx", 1, "argmax CP disagrees"),
        ("truth/argmax_fraction", 0.5, "argmax fraction disagrees"),
        ("truth/coo_fraction", 1.2, "fractions must be"),
        ("lc/energy", -1, "energies must be positive"),
    ],
)
def test_invalid_event_or_lc_identities_are_rejected(tmp_path, key, value, message):
    path = write_fixture(tmp_path)
    with h5py.File(path, "r+") as h:
        if value is None:
            del h[key]
        elif isinstance(value, list):
            h[key][:] = value
        else:
            h[key][0] = value
    with pytest.raises(ValueError, match=message):
        validate_file(path, synthetic=True)


def test_duplicate_association_and_excess_fraction_sum(tmp_path):
    path = write_fixture(tmp_path)
    with h5py.File(path, "r+") as h:
        h["truth/coo_lc_idx"][1] = 0
    with pytest.raises(ValueError, match="duplicate LC/CP"):
        validate_file(path, synthetic=True)
    with h5py.File(path, "r+") as h:
        h["truth/coo_lc_idx"][1] = 1
        h["truth/coo_fraction"][-1] = 0.6
    with pytest.raises(ValueError, match="fraction sum"):
        validate_file(path, synthetic=True)


def test_synthetic_cannot_silently_be_real(tmp_path):
    path = write_fixture(tmp_path)
    with pytest.raises(ValueError, match="synthetic flag disagrees"):
        validate_file(path, synthetic=False)


def test_selection_rejects_missing_or_changed_event_identity(tmp_path):
    path = write_fixture(tmp_path)
    ev = identity(next(iter_hdf5_events(path)), "fixture-hash")
    selection = SelectionManifest("evaluation", 0, 0)
    selection.add(ev)
    ev.meta["event_key"] = "wrong-file#0"
    with pytest.raises(MismatchError, match="not in selection"):
        selection.select(ev)
    ev.meta["event_key"] = next(iter(selection.entries))
    ev = ev.permuted(np.arange(11))
    with pytest.raises(MismatchError, match="expects 12 nodes"):
        selection.select(ev)


def test_214_adapter_matches_direct_package_and_restores_module(tmp_path):
    import caloembed.clustering.clue as wrapper
    import CLUEstering
    import yaml
    from caloembed.coords.raw import transform

    ev = next(iter_hdf5_events(write_fixture(tmp_path)))
    cfg = yaml.safe_load(
        (Path(wrapper.__file__).parents[2] / "configs/raw.yaml").read_text()
    )["clustering"]
    coords, weights = transform(ev)
    assert coords is ev.coords and weights is ev.weights
    original = wrapper.clue
    with compatible_clue():
        backend = wrapper.probe_backend("cpu serial")
        result = wrapper.run_clue(coords, weights, **{**cfg, "backend": backend})
    assert wrapper.clue is original
    c = CLUEstering.clusterer(cfg["dc"], cfg["rhoc"], cfg["do"], cfg["dm"])
    c.choose_kernel("flat", [0.5])
    c.choose_metric(cfg["metric"], cfg["metric_params"])
    c.read_data([*coords.T, weights])
    c.run_clue(backend="cpu serial")
    np.testing.assert_array_equal(result.cluster_ids, c.cluster_ids)
    assert len(np.unique(result.cluster_ids[result.cluster_ids >= 0])) == 2


def test_one_command_pipeline_outputs_and_exact_upstream_reference(tmp_path):
    write_fixture(tmp_path / "input")
    out = tmp_path / "output"
    root = Path(__file__).resolve().parents[3]
    cmd = [
        sys.executable,
        str(root / "run.py"),
        "raw-clue",
        "--data",
        str(tmp_path / "input"),
        "--output",
        str(out),
        "--caloembed",
        str(Path(caloembed.__file__).resolve().parents[1]),
        "--synthetic",
        "--max-events",
        "4",
        "--verify-reference",
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
    m = json.loads((out / "reproducibility.json").read_text())
    assert m["status"] == "complete" and m["n_events"] == 4
    assert m["data_kind"].startswith("SYNTHETIC")
    assert m["versions"]["CLUEstering"] == "2.14.0"
    assert all(v["exact_match"] for v in m["reference_comparison"].values())
    summary = json.loads((out / "summary.json").read_text())["results"]
    # Four known cases: 6/7 pure reco objects, 6/7 efficient CPs. Seven signed-PDG
    # event rows have ratios [1,1,1,0,2,1,1]; event-only averaging would be 1.125.
    assert summary["n_reco_objects"] == 7
    assert summary["mean_purity"] == pytest.approx(6 / 7)
    assert summary["mean_efficiency"] == pytest.approx(6 / 7)
    assert summary["mean_number_ratio"] == 1.0
    store = PredictionStore.open(out / "predictions")
    assert len(store) == 4 and all(r.node_count == 12 for r in store)
    assert len(list((out / "truth").glob("*.npz"))) == 4
    assert (out / "event_00000.png").stat().st_size > 10000
    assert (out / "event_00003.png").is_file()
    objects = pd.read_parquet(out / "objects.parquet")
    assert {"event_key", "source_sha256", "score", "matched_cp_idx"} <= set(
        objects.columns
    )
    # Source hashes must be sufficient to detect a change before another comparison.
    from hgcal.data.manifest import SplitManifest

    SplitManifest.read(out / "files.json").verify(tmp_path / "input")
    assert subprocess.run(cmd, capture_output=True).returncode != 0  # no overwrite


def test_all_outliers_still_produce_complete_output(tmp_path, monkeypatch):
    from caloembed.clustering.clue import ClueResult
    from raw_clue_baseline.caloembed_adapter import load

    checkout = Path(caloembed.__file__).resolve().parents[1]
    pipeline = load(checkout)
    write_fixture(tmp_path / "input")
    monkeypatch.setattr(
        pipeline,
        "run_clue",
        lambda *a, **kw: ClueResult(
            np.full(len(kw["weights"]), -1, np.int32),
            0,
            len(kw["weights"]),
            0.0,
            "cpu serial",
        ),
    )
    main(
        [
            "--data",
            str(tmp_path / "input"),
            "--output",
            str(tmp_path / "out"),
            "--caloembed",
            str(checkout),
            "--synthetic",
            "--max-events",
            "1",
        ]
    )
    summary = json.loads((tmp_path / "out/summary.json").read_text())
    assert summary["results"]["n_reco_objects"] == 0
    assert summary["results"]["mean_efficiency"] == 0

from pathlib import Path

import numpy as np
import pytest

from hgcal_lab.baselines.clueeee_adapter import (BlockedError, CLUEEEEModel, RECORDED_SHA256, check, import_saved_examples,
                                                 load_modules)
from hgcal_lab.data.manifest import sha256_file
from hgcal_lab.eval.predictions import PredictionStore

FAKE = Path(__file__).parent / "fixtures" / "fake_clueeee"


def test_missing_and_mismatched_sources_are_blocked(tmp_path):
    st = check(tmp_path)
    assert not st.available and any(r.startswith("missing_source") for r in st.blocked_reasons)
    st2 = check(FAKE)   # fixture exists but is not the recorded original -> blocked by digest
    assert st2.present["ticl_gnn.py"] and st2.matches_recorded["ticl_gnn.py"] is False
    assert "digest_mismatch:ticl_gnn.py" in st2.blocked_reasons and "missing_source:ticl_soft_clue.py" in st2.blocked_reasons
    with pytest.raises(BlockedError):
        load_modules(FAKE)


def test_fixture_module_loads_only_with_its_own_declared_digest():
    expected = {"ticl_gnn.py": sha256_file(FAKE / "ticl_gnn.py")}
    g = load_modules(FAKE, expected)
    m = CLUEEEEModel(g, {"embedding_dim": 8, "contrastive_mode": "khosla", "lambda_clue": 0.0})
    z = m.embed(np.random.default_rng(0).normal(size=(10, 4)).astype(np.float32), np.zeros((10, 3), np.float32))
    assert z.shape == (10, 8) and np.allclose(np.linalg.norm(z, axis=1), 1, atol=1e-5)
    assert m.native_labels(z, np.ones(10, np.float32), np.arange(10)).tolist() == [0] * 10
    assert RECORDED_SHA256["ticl_gnn.py"] != expected["ticl_gnn.py"]


def _fake_example(path, n=30, seed=0):
    rng = np.random.default_rng(seed)
    np.savez_compressed(path, event_key="n2_delta10/x.jsonl.gz#0@1/1/2", event_id=np.array([1, 1, 2], np.uint64),
                        original_nodes=200, cluster_indices=np.sort(rng.choice(200, n, replace=False)),
                        xyz=rng.normal(size=(n, 3)).astype(np.float32), E=rng.uniform(0.1, 3, n).astype(np.float32),
                        gen_idx=rng.integers(0, 2, n), embeddings=rng.normal(size=(n, 8)).astype(np.float32),
                        predicted_labels=np.zeros(n, np.int64), memberships=np.eye(n, dtype=np.float32), noise=np.zeros(n, np.float32))


def test_import_saved_examples_synthetic_npz(tmp_path):
    run = tmp_path / "run"; run.mkdir()
    _fake_example(run / "example_n2_delta10.npz"); _fake_example(run / "example_n3_delta10.npz", n=40, seed=1)
    st = import_saved_examples(run, tmp_path / "store", data_source="SYNTHETIC npz with the runner's keys")
    recs = list(PredictionStore.open(tmp_path / "store"))
    assert len(recs) == 2 and recs[0].embedding.shape == (30, 8) and recs[0].original_nodes == 200
    assert recs[1].node_count == 40 and (recs[1].labels == 0).all()
    with pytest.raises(BlockedError):
        import_saved_examples(tmp_path / "empty", tmp_path / "s2", data_source="none")


REAL = Path.home() / "hgcal_data" / "benedict_example_prediction.npz"


@pytest.mark.skipif(not REAL.is_file(), reason="Benedict's example npz not present on this machine")
def test_import_real_saved_example(tmp_path):
    run = tmp_path / "run"; run.mkdir()
    (run / "example_real.npz").write_bytes(REAL.read_bytes())
    st = import_saved_examples(run, tmp_path / "store", data_source="Benedict's CLUEEEE example npz (one event)")
    rec = next(iter(st))
    assert rec.node_count == 256 and rec.embedding.shape == (256, 8) and rec.labels is not None

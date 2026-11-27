"""Hand-derived expectations; no engine-derived values."""
import math

import numpy as np
import pytest

from hgcal_eval import (
    adjusted_rand_index,
    energy_completeness_contamination,
    evaluate_event,
    group_counts,
    knn_purity,
    pair_metrics,
)


def test_perfect_clustering_is_one():
    truth = np.array([0, 0, 1, 1, 2])
    pred = np.array([5, 5, 7, 7, 9])  # relabelled ids must not matter
    assert adjusted_rand_index(truth, pred) == 1.0
    assert pair_metrics(truth, pred) == {"pair_precision": 1.0, "pair_recall": 1.0, "pair_f1": 1.0}


def test_everything_merged_matches_saved_reference_pattern():
    # 4 nodes, 2 truth groups of 2, all predicted as one group.
    # Pairs: 6 total; positive truth pairs = 2; predicted positive = 6.
    # tp=2, fp=4, fn=0 -> P=1/3, R=1, F1=0.5. ARI: sum_ij = C(2,2)+C(2,2)=2,
    # sum_a=2, sum_b=C(4,2)=6, total=6, expected=2*6/6=2, max=(2+6)/2=4 -> (2-2)/(4-2)=0.
    truth = np.array([0, 0, 1, 1])
    pred = np.array([0, 0, 0, 0])
    assert adjusted_rand_index(truth, pred) == 0.0
    pm = pair_metrics(truth, pred)
    assert math.isclose(pm["pair_precision"], 1 / 3)
    assert pm["pair_recall"] == 1.0
    assert math.isclose(pm["pair_f1"], 0.5)
    gc = group_counts(truth, pred)
    assert gc["n_truth_groups"] == 2 and gc["n_pred_groups"] == 1
    assert gc["merge_rate"] == 1.0 and gc["split_rate"] == 0.0


def test_split_and_noise_handling():
    # truth group 0 split across pred 0 and 1; truth group 1 intact in pred 2;
    # one node predicted noise (-1), one node unknown truth (-1) ignored.
    truth = np.array([0, 0, 0, 1, 1, -1])
    pred = np.array([0, 0, 1, 2, -1, 3])
    gc = group_counts(truth, pred)
    assert gc["n_truth_groups"] == 2
    assert gc["n_pred_groups"] == 3  # ids 0,1,2 among valid nodes
    assert gc["split_rate"] == 0.5
    assert gc["merge_rate"] == 0.0
    assert math.isclose(gc["noise_fraction"], 1 / 5)
    # pairs among 5 valid nodes: truth positives = C(3,2)+C(2,2)=4;
    # predicted positives: (0,1) only -> tp=1, fp=0, fn=3 -> P=1, R=0.25.
    pm = pair_metrics(truth, pred)
    assert pm["pair_precision"] == 1.0 and pm["pair_recall"] == 0.25
    assert math.isclose(pm["pair_f1"], 0.4)


def test_ari_known_value():
    # Standard example: truth [0,0,0,1,1,1], pred [0,0,1,1,2,2].
    # contingency: t0 -> p0:2,p1:1 ; t1 -> p1:1,p2:2
    # sum_ij = C(2,2)+C(2,2) = 2 ; sum_a = 3+3 = 6 ; sum_b = C(2,2)+C(2,2)+C(2,2)=3
    # total = 15 ; expected = 6*3/15 = 1.2 ; max = 4.5 -> (2-1.2)/(4.5-1.2) = 0.242424..
    truth = [0, 0, 0, 1, 1, 1]
    pred = [0, 0, 1, 1, 2, 2]
    assert math.isclose(adjusted_rand_index(truth, pred), 0.8 / 3.3)


def test_energy_completeness_contamination():
    # truth 0: energies 10 (pred 0), 10 (pred 0), 5 (pred 1); truth 1: 20 (pred 0)
    # truth 0 best pred = 0 with 20 of 25 -> completeness 0.8;
    #   pred 0 total = 40, contamination = (40-20)/40 = 0.5
    # truth 1 best pred = 0 with 20 of 20 -> completeness 1.0; contamination = 20/40 = 0.5
    truth = np.array([0, 0, 0, 1])
    pred = np.array([0, 0, 1, 0])
    energy = np.array([10.0, 10.0, 5.0, 20.0])
    ec = energy_completeness_contamination(truth, pred, energy)
    assert math.isclose(ec["energy_completeness"], 0.9)
    assert math.isclose(ec["energy_contamination"], 0.5)


def test_knn_purity_separable_and_mixed():
    emb = np.array([[1, 0], [1, 0.01], [0, 1], [0, 1.01]], dtype=float)
    truth = np.array([0, 0, 1, 1])
    assert knn_purity(emb, truth, k=1) == 1.0
    # k=2: each node's two neighbours = its partner plus one from the other group -> 0.5
    assert knn_purity(emb, truth, k=2) == 0.5
    # unknown truth excluded
    assert knn_purity(np.vstack([emb, [[0.5, 0.5]]]), np.append(truth, -1), k=1) == 1.0


def test_evaluate_event_keys_and_validation():
    out = evaluate_event([0, 0, 1], [0, 0, 1], energy=[1, 1, 1], embeddings=np.eye(3))
    for key in ("ari", "pair_f1", "merge_rate", "energy_completeness", "knn_purity"):
        assert key in out
    with pytest.raises(ValueError):
        adjusted_rand_index([0, 1], [0])


def test_npz_reader_roundtrip(tmp_path):
    from hgcal_eval.runner_io import evaluate_npz, evaluate_run_dir

    path = tmp_path / "example_n2_delta10.npz"
    np.savez_compressed(
        path,
        gen_idx=np.array([0, 0, 1, 1]),
        predicted_labels=np.array([0, 0, 0, 0]),
        E=np.array([1.0, 1.0, 1.0, 1.0]),
        embeddings=np.eye(4),
    )
    out = evaluate_npz(path)
    assert out["ari"] == 0.0 and math.isclose(out["pair_f1"], 0.5)
    assert out["n_nodes"] == 4 and out["file"] == path.name
    assert len(evaluate_run_dir(tmp_path)) == 1
    with pytest.raises(KeyError):
        np.savez(tmp_path / "example_bad.npz", gen_idx=np.array([0]))
        evaluate_npz(tmp_path / "example_bad.npz")

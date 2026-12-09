import numpy as np
from scipy.stats import rankdata

from .partition import choose2


def normalize(embeddings):
    values = np.asarray(embeddings, dtype=np.float64)
    if values.ndim != 2 or not np.isfinite(values).all():
        raise ValueError("Expected finite 2-D embeddings")
    norm = np.linalg.norm(values, axis=1, keepdims=True)
    return np.divide(values, norm, out=np.zeros_like(values), where=norm > 0)


def sample_pairs(labels, max_per_class, seed):
    labels = np.asarray(labels)
    if labels.ndim != 1 or max_per_class < 0:
        raise ValueError("Expected a label vector and nonnegative pair limit")
    known = np.flatnonzero(labels >= 0)
    ordered = known[np.argsort(labels[known], kind="stable")]
    sorted_labels = labels[ordered]
    ends = sorted_labels.searchsorted(sorted_labels, side="right")
    rng = np.random.default_rng(seed)

    def sample(counts, starts):
        cumulative = np.cumsum(counts)
        total = int(cumulative[-1]) if len(cumulative) else 0
        ranks = (
            rng.choice(total, size=min(total, max_per_class), replace=False)
            if total
            else np.empty(0, dtype=int)
        )
        rows = cumulative.searchsorted(ranks, side="right")
        columns = starts[rows] + ranks - (cumulative[rows] - counts[rows])
        return np.column_stack((ordered[rows], ordered[columns]))

    next_row = np.arange(1, len(ordered) + 1)
    return sample(ends - next_row, next_row), sample(len(ordered) - ends, ends)


def cosine_scores(unit_embeddings, pairs):
    left, right = np.asarray(pairs).T
    return np.clip(
        np.einsum("ij,ij->i", unit_embeddings[left], unit_embeddings[right]), -1, 1
    )


def roc_auc(positive, negative):
    n_pos, n_neg = len(positive), len(negative)
    if not n_pos or not n_neg:
        return None
    ranks = rankdata(np.concatenate((positive, negative)), method="average")
    return float((ranks[:n_pos].sum() - choose2(n_pos + 1)) / (n_pos * n_neg))


def knn_purity(embeddings, truth, k=16, metric="cosine", *, cosine_norm_floor=None):
    return _knn_purity(
        np.asarray(embeddings, dtype=float), truth, k, metric, cosine_norm_floor
    )


def _knn_purity(values, truth, k, metric, cosine_norm_floor):
    truth = np.asarray(truth)
    if (
        truth.ndim != 1
        or values.ndim != 2
        or len(truth) != len(values)
        or not np.isfinite(values).all()
    ):
        raise ValueError("Expected aligned labels and finite embeddings")
    if k < 1 or metric not in ("cosine", "euclidean"):
        raise ValueError("Expected positive k and cosine or euclidean metric")
    if cosine_norm_floor is not None and cosine_norm_floor <= 0:
        raise ValueError("cosine_norm_floor must be positive")
    known = truth >= 0
    values, truth = values[known], truth[known]
    if len(truth) < 2:
        return float("nan")
    k = min(k, len(truth) - 1)
    if metric == "cosine":
        norms = np.linalg.norm(values, axis=1, keepdims=True)
        if cosine_norm_floor is None:
            norms[norms == 0] = 1.0
        else:
            norms = norms.clip(min=cosine_norm_floor)
        unit = values / norms
        distance = 1.0 - unit @ unit.T
    else:
        squares = (values * values).sum(1)
        distance = np.sqrt(
            np.maximum(squares[:, None] + squares[None, :] - 2 * values @ values.T, 0.0)
        )
    np.fill_diagonal(distance, np.inf)
    neighbours = np.argpartition(distance, k - 1, axis=1)[:, :k]
    return float((truth[neighbours] == truth[:, None]).mean())


def recall_at_k(embeddings, truth, k=10):
    return _knn_purity(np.asarray(embeddings), truth, k, "cosine", 1e-12)


def contamination_at_k(embeddings, truth, k=10):
    return 1.0 - recall_at_k(embeddings, truth, k)

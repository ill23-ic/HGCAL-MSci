"""Nearest-neighbour label purity of an embedding.

For each truth-labelled LC, the fraction of its k nearest labelled neighbours
(cosine or euclidean, self excluded) with the same truth label, averaged over
LCs. NaN with fewer than two labelled LCs.
  recall_at_k        = cosine kNN purity with a 1e-12 norm floor, input dtype
  contamination_at_k = 1 - recall_at_k
Output key: "cosine_knn_purity". Not the same as CaloEmbed or reco purity.
"""

import numpy as np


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

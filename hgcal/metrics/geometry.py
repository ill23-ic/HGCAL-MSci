from typing import NamedTuple

import numpy as np

NORM_FLOOR = 1e-12


class EventGeometry(NamedTuple):
    intra_distances: np.ndarray
    separation: float | None
    axis_separation: np.ndarray | None
    intra_cosine: np.ndarray
    centroid_cosine: float | None
    axis_intra_cosine: np.ndarray
    axis_centroid_cosine: np.ndarray | None


def unit_vectors(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)

    return vectors / np.maximum(norms, NORM_FLOOR)


def cluster_centroids(
    embeddings: np.ndarray,
    labels: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:

    _, inverse, counts = np.unique(labels, return_inverse=True, return_counts=True)
    centroids = np.zeros((len(counts), embeddings.shape[1]), dtype=embeddings.dtype)
    np.add.at(centroids, inverse, embeddings)

    return centroids / counts.astype(embeddings.dtype)[:, None], inverse


def event_geometry(embeddings: np.ndarray, labels: np.ndarray) -> EventGeometry:
    centroids, inverse = cluster_centroids(embeddings, labels)
    intra_distances = embeddings - centroids[inverse]
    unit_embeddings = unit_vectors(embeddings)
    unit_centroids = unit_vectors(centroids)
    axis_intra_cosine = unit_embeddings * unit_centroids[inverse]
    intra_cosine = axis_intra_cosine.sum(axis=1)
    n_clusters = len(centroids)

    if n_clusters < 2:
        return EventGeometry(
            intra_distances, None, None, intra_cosine, None, axis_intra_cosine, None
        )

    off_diagonal = ~np.eye(n_clusters, dtype=bool)
    axis_pairwise = np.abs(centroids[:, None, :] - centroids[None, :, :])
    pairwise = np.linalg.norm(axis_pairwise, axis=2)
    axis_pairwise_cosine = unit_centroids[:, None, :] * unit_centroids[None, :, :]
    pairwise_cosine = axis_pairwise_cosine.sum(axis=2)

    return EventGeometry(
        intra_distances,
        float(pairwise[off_diagonal].mean()),
        axis_pairwise[off_diagonal].mean(axis=0),
        intra_cosine,
        float(pairwise_cosine[off_diagonal].mean()),
        axis_intra_cosine,
        axis_pairwise_cosine[off_diagonal].mean(axis=0),
    )


def geometry_metrics(
    embeddings: np.ndarray,
    labels: np.ndarray,
) -> tuple[np.ndarray, float | None]:

    geometry = event_geometry(embeddings, labels)

    return geometry.intra_distances, geometry.separation

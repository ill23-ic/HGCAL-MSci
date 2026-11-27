"""CPU CLUE prototype for low-dimensional embeddings (not production CLUE timing).

Rovere et al., doi:10.3389/fdata.2020.591315, section 2.2. Uses a cKDTree
instead of the published fixed grid. Flat density kernel, including self;
equal-density ties prefer the lower input index, as in our existing reference.
Distances are Euclidean; on unit vectors squared distance = 2*cosine distance.
No dense N*N distance matrix or stored all-event neighbour lists.
"""
import math
import numpy as np
from scipy.spatial import cKDTree


def clue(points, weights=None, *, dc, rhoc, seed_factor=1., outlier_factor=2.,
         min_cluster_size=1):
    x = np.asarray(points, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] < 1 or not np.isfinite(x).all():
        raise ValueError("points must be finite (N,D)")
    if (not all(math.isfinite(v) and v > 0 for v in (dc, seed_factor, outlier_factor))
            or not math.isfinite(rhoc) or rhoc < 0 or min_cluster_size < 1):
        raise ValueError("invalid CLUE parameters")
    n = len(x)
    w = np.ones(n) if weights is None else np.asarray(weights, dtype=np.float64)
    if w.shape != (n,) or not np.isfinite(w).all() or (w < 0).any():
        raise ValueError("weights must be finite nonnegative (N,)")
    if not n:
        return np.empty(0, dtype=np.int64)
    tree = cKDTree(x)
    rho = np.empty(n)
    for i in range(n):
        near = np.sort(tree.query_ball_point(x[i], dc))
        # query_ball_point includes the boundary: use it consistently for rho/delta.
        rho[i] = w[near].sum()
    parent = np.full(n, -1, dtype=np.int64)
    delta = np.full(n, np.inf)
    dm = max(seed_factor, outlier_factor) * dc
    for i in range(n):
        near = np.asarray(tree.query_ball_point(x[i], dm), dtype=np.int64)
        higher = near[(rho[near] > rho[i]) | ((rho[near] == rho[i]) & (near < i))]
        if len(higher):
            distances = np.linalg.norm(x[higher] - x[i], axis=1)
            chosen = np.lexsort((higher, distances))[0]
            parent[i], delta[i] = higher[chosen], distances[chosen]
    seeds = (rho >= rhoc) & (delta > seed_factor * dc)
    outliers = (rho < rhoc) & (delta > outlier_factor * dc)
    labels = np.full(n, -1, dtype=np.int64)
    followers = [[] for _ in range(n)]
    for i in range(n):
        if not seeds[i] and not outliers[i] and parent[i] >= 0:
            followers[parent[i]].append(i)
    for label, seed in enumerate(np.flatnonzero(seeds)):
        stack = [int(seed)]
        while stack:
            i = stack.pop()
            labels[i] = label
            stack.extend(followers[i])
    ids, counts = np.unique(labels[labels >= 0], return_counts=True)
    labels[np.isin(labels, ids[counts < min_cluster_size])] = -1
    return labels

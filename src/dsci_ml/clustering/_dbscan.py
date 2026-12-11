from __future__ import annotations

from collections import deque

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ..base import BaseModel, _check_positive_float, _check_positive_int, check_array
from ..neighbors._knn import pairwise_distances

NOISE = -1


def k_distances(X: ArrayLike, k: int) -> NDArray[np.float64]:
    """Distance from every point to its ``k``-th nearest *other* point, sorted.

    Plotting this curve and looking for the "elbow" is the usual heuristic for
    choosing DBSCAN's ``eps`` with ``min_samples = k + 1``.
    """
    X = check_array(X)
    _check_positive_int(k, "k")
    if k >= X.shape[0]:
        raise ValueError("k must be smaller than the number of samples.")
    D = np.sort(pairwise_distances(X, X), axis=1)
    return np.sort(D[:, k])  # column 0 is the point itself


class DBSCAN(BaseModel):
    """Density-Based Spatial Clustering of Applications with Noise.

    A point is a *core* point if at least ``min_samples`` points (itself
    included) lie within distance ``eps``. Clusters are the connected groups
    of core points plus any border points within ``eps`` of them; everything
    else is labelled noise (``-1``). Unlike K-means, the number of clusters is
    not fixed in advance and clusters can have any shape.

    Parameters
    ----------
    eps : float, default=0.5
        Neighborhood radius.
    min_samples : int, default=5
        Neighbors (including the point) needed to be a core point.

    Attributes
    ----------
    labels_ : ndarray of shape (n_samples,)
        Cluster index for each point, ``-1`` for noise.
    core_sample_indices_ : ndarray of int
    components_ : ndarray of shape (n_core, n_features)
        The core points themselves.
    n_clusters_ : int
    n_features_in_ : int

    Notes
    -----
    The full pairwise distance matrix is computed, so memory is O(n^2).
    Fine for thousands of points, not for millions.

    Examples
    --------
    Two tight pairs become clusters and the far point is noise (-1):

    >>> import numpy as np
    >>> X = np.array([[0, 0], [0, 1], [10, 10], [10, 11], [50, 50]], dtype=float)
    >>> DBSCAN(eps=1.5, min_samples=2).fit(X).labels_
    array([ 0,  0,  1,  1, -1])
    """

    def __init__(self, eps: float = 0.5, min_samples: int = 5) -> None:
        self.eps = eps
        self.min_samples = min_samples

    def fit(self, X: ArrayLike) -> DBSCAN:
        """Find dense clusters in ``X``."""
        _check_positive_float(self.eps, "eps")
        _check_positive_int(self.min_samples, "min_samples")
        X = check_array(X)
        n = X.shape[0]
        self.n_features_in_ = X.shape[1]

        neighbors = [
            np.flatnonzero(row <= self.eps) for row in pairwise_distances(X, X)
        ]
        is_core = np.array([len(nb) >= self.min_samples for nb in neighbors])

        labels = np.full(n, NOISE)
        cluster = 0
        for i in range(n):  # deterministic: clusters numbered in data order
            if labels[i] != NOISE or not is_core[i]:
                continue
            # Breadth-first expansion from an unvisited core point.
            labels[i] = cluster
            queue = deque([i])
            while queue:
                j = queue.popleft()
                if not is_core[j]:
                    continue  # border points join but do not expand
                for nb in neighbors[j]:
                    if labels[nb] == NOISE:
                        labels[nb] = cluster
                        queue.append(nb)
            cluster += 1

        self.labels_ = labels
        self.core_sample_indices_ = np.flatnonzero(is_core)
        self.components_ = X[is_core]
        self.n_clusters_ = cluster
        return self

    def fit_predict(self, X: ArrayLike) -> NDArray[np.intp]:
        """Fit and return ``labels_``."""
        return self.fit(X).labels_

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ..base import (
    BaseModel,
    _check_positive_float,
    _check_positive_int,
    check_array,
    check_random_state,
)
from ..neighbors._knn import pairwise_distances


class KMeans(BaseModel):
    """K-means clustering with Lloyd's algorithm and k-means++ seeding.

    Minimizes the within-cluster sum of squares (inertia)

        J = sum_i ||x_i - mu_{c(i)}||^2

    by alternating two steps that each never increase ``J``:
    assign every point to its nearest centroid, then move every centroid to
    the mean of its points. Because the result depends on the starting
    centroids, the algorithm is run ``n_init`` times and the lowest-inertia
    run is kept.

    Parameters
    ----------
    n_clusters : int, default=8
    init : {"k-means++", "random"}, default="k-means++"
        k-means++ picks each new seed with probability proportional to its
        squared distance to the nearest existing seed.
    n_init : int, default=10
    max_iter : int, default=300
    tol : float, default=1e-6
        Stop when no centroid moves more than ``tol``.
    random_state : int, optional

    Attributes
    ----------
    cluster_centers_ : ndarray of shape (n_clusters, n_features)
    labels_ : ndarray of shape (n_samples,)
    inertia_ : float
    n_iter_ : int
    n_features_in_ : int

    Examples
    --------
    >>> import numpy as np
    >>> X = np.array([[0.0, 0.0], [0.0, 1.0], [10.0, 10.0], [10.0, 11.0]])
    >>> km = KMeans(n_clusters=2, random_state=0).fit(X)
    >>> km.labels_
    array([1, 1, 0, 0])
    >>> km.cluster_centers_
    array([[10. , 10.5],
           [ 0. ,  0.5]])
    """

    def __init__(
        self,
        n_clusters: int = 8,
        init: str = "k-means++",
        n_init: int = 10,
        max_iter: int = 300,
        tol: float = 1e-6,
        random_state: int | None = None,
    ) -> None:
        self.n_clusters = n_clusters
        self.init = init
        self.n_init = n_init
        self.max_iter = max_iter
        self.tol = tol
        self.random_state = random_state

    def _init_centers(self, X: NDArray, rng: np.random.Generator) -> NDArray:
        n = X.shape[0]
        if self.init == "random":
            return X[rng.choice(n, self.n_clusters, replace=False)].copy()
        centers = [X[rng.integers(n)]]
        for _ in range(1, self.n_clusters):
            d2 = np.min(pairwise_distances(X, np.array(centers)) ** 2, axis=1)
            probs = d2 / d2.sum() if d2.sum() > 0 else np.full(n, 1 / n)
            centers.append(X[rng.choice(n, p=probs)])
        return np.array(centers)

    def _lloyd(self, X: NDArray, centers: NDArray):
        for it in range(1, self.max_iter + 1):
            D = pairwise_distances(X, centers)
            labels = np.argmin(D, axis=1)
            new = centers.copy()
            for k in range(self.n_clusters):
                members = X[labels == k]
                if len(members):
                    new[k] = members.mean(axis=0)
                else:
                    # Empty cluster: restart it at the point worst served now.
                    far = np.argmax(D[np.arange(len(X)), labels])
                    new[k] = X[far]
            shift = np.max(np.linalg.norm(new - centers, axis=1))
            centers = new
            if shift <= self.tol:
                break
        labels = np.argmin(pairwise_distances(X, centers), axis=1)
        inertia = float(np.sum((X - centers[labels]) ** 2))
        return centers, labels, inertia, it

    def fit(self, X: ArrayLike) -> KMeans:
        """Cluster ``X``."""
        _check_positive_int(self.n_clusters, "n_clusters")
        _check_positive_int(self.n_init, "n_init")
        _check_positive_int(self.max_iter, "max_iter")
        _check_positive_float(self.tol, "tol", allow_zero=True)
        if self.init not in ("k-means++", "random"):
            raise ValueError("init must be 'k-means++' or 'random'.")
        X = check_array(X)
        if self.n_clusters > X.shape[0]:
            raise ValueError(
                f"n_clusters={self.n_clusters} exceeds n_samples={X.shape[0]}."
            )
        self.n_features_in_ = X.shape[1]
        rng = check_random_state(self.random_state)
        best = None
        for _ in range(self.n_init):
            result = self._lloyd(X, self._init_centers(X, rng))
            if best is None or result[2] < best[2]:
                best = result
        self.cluster_centers_, self.labels_, self.inertia_, self.n_iter_ = best
        return self

    def predict(self, X: ArrayLike) -> NDArray[np.intp]:
        """Index of the nearest fitted centroid for each sample."""
        self._check_is_fitted("cluster_centers_")
        X = self._validate_predict_X(X)
        return np.argmin(pairwise_distances(X, self.cluster_centers_), axis=1)

    def fit_predict(self, X: ArrayLike) -> NDArray[np.intp]:
        """Fit and return ``labels_``."""
        return self.fit(X).labels_

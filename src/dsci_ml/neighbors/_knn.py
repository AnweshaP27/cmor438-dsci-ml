from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ..base import BaseModel, _check_positive_int, check_X_y
from ..metrics import accuracy_score, r2_score


def pairwise_distances(A: NDArray, B: NDArray) -> NDArray[np.float64]:
    """Euclidean distances between rows of ``A`` and rows of ``B``.

    Uses ``||a - b||^2 = ||a||^2 + ||b||^2 - 2 a.b`` so the whole matrix is
    computed with one matrix product.
    """
    sq = (A**2).sum(1)[:, None] + (B**2).sum(1)[None, :] - 2 * A @ B.T
    return np.sqrt(np.maximum(sq, 0.0))


class _KNNBase(BaseModel):
    def __init__(self, n_neighbors: int = 5, weights: str = "uniform") -> None:
        self.n_neighbors = n_neighbors
        self.weights = weights

    def _fit(self, X, y, y_numeric):
        _check_positive_int(self.n_neighbors, "n_neighbors")
        if self.weights not in ("uniform", "distance"):
            raise ValueError("weights must be 'uniform' or 'distance'.")
        X, y = check_X_y(X, y, y_numeric=y_numeric)
        if self.n_neighbors > X.shape[0]:
            raise ValueError(
                f"n_neighbors={self.n_neighbors} exceeds the {X.shape[0]} training "
                "samples."
            )
        # KNN is a "lazy" learner: fitting just stores the training set.
        self.X_train_, self.n_features_in_ = X, X.shape[1]
        return X, y

    def kneighbors(self, X: ArrayLike) -> tuple[NDArray, NDArray]:
        """Distances and indices of the ``n_neighbors`` closest training points.

        Ties in distance are broken by training-set order (stable sort).
        """
        self._check_is_fitted("X_train_")
        X = self._validate_predict_X(X)
        D = pairwise_distances(X, self.X_train_)
        idx = np.argsort(D, axis=1, kind="stable")[:, : self.n_neighbors]
        return np.take_along_axis(D, idx, axis=1), idx

    def _neighbor_weights(self, dist: NDArray) -> NDArray:
        if self.weights == "uniform":
            return np.ones_like(dist)
        # Inverse-distance weights; an exact match (distance 0) takes all weight.
        with np.errstate(divide="ignore"):
            w = 1.0 / dist
        exact = np.isinf(w)
        rows = exact.any(axis=1)
        w[rows] = exact[rows].astype(float)
        return w


class KNeighborsClassifier(_KNNBase):
    """Classify by (optionally distance-weighted) vote of the k nearest points.

    Parameters
    ----------
    n_neighbors : int, default=5
    weights : {"uniform", "distance"}, default="uniform"

    Attributes
    ----------
    classes_ : ndarray
    X_train_ : ndarray of shape (n_samples, n_features)
    y_train_ : ndarray of shape (n_samples,)
        Training labels encoded as indices into ``classes_``.
    n_features_in_ : int

    Examples
    --------
    >>> import numpy as np
    >>> X = np.array([[0.0], [1.0], [2.0], [3.0], [4.0], [5.0]])
    >>> y = np.array([0, 0, 0, 1, 1, 1])
    >>> KNeighborsClassifier(n_neighbors=3).fit(X, y).predict([[1.0], [4.0]])
    array([0, 1])
    """

    def fit(self, X: ArrayLike, y: ArrayLike) -> KNeighborsClassifier:
        """Store the training data."""
        X, y = self._fit(X, y, y_numeric=False)
        self.classes_, self.y_train_ = np.unique(y, return_inverse=True)
        return self

    def predict_proba(self, X: ArrayLike) -> NDArray[np.float64]:
        """Weighted vote share of each class among the neighbors."""
        dist, idx = self.kneighbors(X)
        w = self._neighbor_weights(dist)
        votes = np.zeros((len(idx), len(self.classes_)))
        np.add.at(votes, (np.arange(len(idx))[:, None], self.y_train_[idx]), w)
        return votes / votes.sum(axis=1, keepdims=True)

    def predict(self, X: ArrayLike) -> NDArray:
        """Majority class; ties go to the class listed first in ``classes_``."""
        proba = self.predict_proba(X)  # raises NotFittedError if needed
        return self.classes_[np.argmax(proba, axis=1)]

    def score(self, X: ArrayLike, y: ArrayLike) -> float:
        """Accuracy on ``(X, y)``."""
        return accuracy_score(y, self.predict(X))


class KNeighborsRegressor(_KNNBase):
    """Predict the (optionally distance-weighted) mean target of the k nearest points.

    Parameters
    ----------
    n_neighbors : int, default=5
    weights : {"uniform", "distance"}, default="uniform"

    Attributes
    ----------
    X_train_, y_train_ : ndarray
    n_features_in_ : int

    Examples
    --------
    The prediction is the mean target of the two nearest points (3 and 5):

    >>> import numpy as np
    >>> X = np.array([[0.0], [1.0], [2.0], [3.0]])
    >>> y = np.array([1.0, 3.0, 5.0, 7.0])
    >>> KNeighborsRegressor(n_neighbors=2).fit(X, y).predict([[1.5]])
    array([4.])
    """

    def fit(self, X: ArrayLike, y: ArrayLike) -> KNeighborsRegressor:
        """Store the training data."""
        X, y = self._fit(X, y, y_numeric=True)
        self.y_train_ = y
        return self

    def predict(self, X: ArrayLike) -> NDArray[np.float64]:
        """Weighted average of neighbor targets."""
        dist, idx = self.kneighbors(X)
        w = self._neighbor_weights(dist)
        return (w * self.y_train_[idx]).sum(axis=1) / w.sum(axis=1)

    def score(self, X: ArrayLike, y: ArrayLike) -> float:
        """R^2 on ``(X, y)``."""
        return r2_score(y, self.predict(X))

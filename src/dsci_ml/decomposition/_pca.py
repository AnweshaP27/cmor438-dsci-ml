from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ..base import BaseModel, check_array


class PCA(BaseModel):
    """Principal component analysis via the singular value decomposition.

    For centered data ``Xc = U S V^T``, the rows of ``V^T`` are the principal
    directions: ``v_1`` maximizes the projected variance ``Var(Xc v)`` subject
    to ``||v|| = 1``, ``v_2`` does the same orthogonal to ``v_1``, and so on.
    The variance explained by component ``j`` is ``S_j^2 / (n - 1)``, which
    equals the ``j``-th eigenvalue of the sample covariance matrix.

    Parameters
    ----------
    n_components : int, float or None, default=None
        ``int``: number of components to keep. ``float`` in (0, 1): keep the
        fewest components whose cumulative explained variance ratio reaches
        this value. ``None``: keep ``min(n_samples, n_features)``.

    Attributes
    ----------
    components_ : ndarray of shape (n_components, n_features)
        Unit-length principal directions. The sign of each is fixed so its
        largest-magnitude loading is positive, making results deterministic.
    explained_variance_ : ndarray of shape (n_components,)
    explained_variance_ratio_ : ndarray of shape (n_components,)
    singular_values_ : ndarray of shape (n_components,)
    mean_ : ndarray of shape (n_features,)
    n_components_ : int
    n_features_in_ : int

    Examples
    --------
    Points on the line y = x have all their variance along (1, 1) / sqrt(2):

    >>> import numpy as np
    >>> X = np.array([[1.0, 1.0], [2.0, 2.0], [3.0, 3.0]])
    >>> pca = PCA(n_components=1).fit(X)
    >>> pca.components_.round(4)
    array([[0.7071, 0.7071]])
    >>> pca.explained_variance_ratio_.round(6)
    array([1.])
    """

    def __init__(self, n_components: int | float | None = None) -> None:
        self.n_components = n_components

    def fit(self, X: ArrayLike) -> PCA:
        """Compute the principal directions of ``X``."""
        X = check_array(X)
        n, p = X.shape
        if n < 2:
            raise ValueError("PCA needs at least 2 samples.")
        max_k = min(n, p)
        self.n_features_in_ = p
        self.mean_ = X.mean(axis=0)
        _, S, Vt = np.linalg.svd(X - self.mean_, full_matrices=False)

        # Deterministic sign: largest |loading| in each component is positive.
        signs = np.sign(Vt[np.arange(len(Vt)), np.argmax(np.abs(Vt), axis=1)])
        Vt = Vt * signs[:, None]

        var = S**2 / (n - 1)
        total = var.sum()
        ratio = var / total if total > 0 else np.zeros_like(var)

        k = self.n_components
        if k is None:
            k = max_k
        elif isinstance(k, float) and not isinstance(k, bool):
            if not 0 < k < 1:
                raise ValueError("A float n_components must be in (0, 1).")
            k = int(np.searchsorted(np.cumsum(ratio), k) + 1)
        elif isinstance(k, (int, np.integer)) and not isinstance(k, bool):
            if not 1 <= k <= max_k:
                raise ValueError(f"n_components must be in [1, {max_k}], got {k}.")
        else:
            raise TypeError("n_components must be an int, a float or None.")

        k = min(int(k), max_k)
        self.n_components_ = k
        self.components_ = Vt[:k]
        self.singular_values_ = S[:k]
        self.explained_variance_ = var[:k]
        self.explained_variance_ratio_ = ratio[:k]
        return self

    def transform(self, X: ArrayLike) -> NDArray[np.float64]:
        """Project ``X`` onto the principal directions (the "scores")."""
        self._check_is_fitted("components_")
        X = self._validate_predict_X(X)
        return (X - self.mean_) @ self.components_.T

    def fit_transform(self, X: ArrayLike) -> NDArray[np.float64]:
        """Fit and return the scores of ``X``."""
        return self.fit(X).transform(X)

    def inverse_transform(self, Z: ArrayLike) -> NDArray[np.float64]:
        """Map scores back to feature space (exact if all components kept)."""
        self._check_is_fitted("components_")
        Z = check_array(Z, name="Z")
        if Z.shape[1] != self.n_components_:
            raise ValueError(f"Z must have {self.n_components_} columns.")
        return Z @ self.components_ + self.mean_

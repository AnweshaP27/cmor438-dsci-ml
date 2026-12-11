"""Feature scaling."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .base import BaseModel, check_array

__all__ = ["StandardScaler"]


class StandardScaler(BaseModel):
    """Standardize features to zero mean and unit variance.

    ``z = (x - mean) / std`` with mean and std estimated on the data passed to
    ``fit``. Fit on the training split only so test information does not leak
    into preprocessing.

    Parameters
    ----------
    with_mean : bool, default=True
        Subtract the mean.
    with_std : bool, default=True
        Divide by the standard deviation. Constant features keep scale 1.

    Attributes
    ----------
    mean_ : ndarray of shape (n_features,)
    scale_ : ndarray of shape (n_features,)
    n_features_in_ : int

    Examples
    --------
    >>> import numpy as np
    >>> scaler = StandardScaler().fit(np.array([[1.0], [3.0]]))
    >>> print(scaler.mean_, scaler.scale_)
    [2.] [1.]
    >>> scaler.transform([[3.0]])
    array([[1.]])
    """

    def __init__(self, with_mean: bool = True, with_std: bool = True) -> None:
        self.with_mean = with_mean
        self.with_std = with_std

    def fit(self, X: ArrayLike) -> StandardScaler:
        """Estimate the mean and standard deviation of each feature."""
        X = check_array(X)
        self.n_features_in_ = X.shape[1]
        self.mean_ = X.mean(axis=0) if self.with_mean else np.zeros(X.shape[1])
        if self.with_std:
            std = X.std(axis=0)
            self.scale_ = np.where(std > 0, std, 1.0)
        else:
            self.scale_ = np.ones(X.shape[1])
        return self

    def transform(self, X: ArrayLike) -> NDArray[np.float64]:
        """Apply the fitted standardization."""
        self._check_is_fitted("mean_")
        X = self._validate_predict_X(X)
        return (X - self.mean_) / self.scale_

    def fit_transform(self, X: ArrayLike) -> NDArray[np.float64]:
        """Fit to ``X`` and return the standardized ``X``."""
        return self.fit(X).transform(X)

    def inverse_transform(self, Z: ArrayLike) -> NDArray[np.float64]:
        """Map standardized values back to the original units."""
        self._check_is_fitted("mean_")
        Z = self._validate_predict_X(Z)
        return Z * self.scale_ + self.mean_

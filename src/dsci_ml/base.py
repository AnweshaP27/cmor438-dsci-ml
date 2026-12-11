"""Base class, exceptions and input validation shared by every model."""

from __future__ import annotations

import inspect
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

__all__ = [
    "BaseModel",
    "NotFittedError",
    "check_array",
    "check_random_state",
    "check_X_y",
]


class NotFittedError(ValueError, AttributeError):
    """Raised when ``predict``/``transform`` is called before ``fit``."""


def check_array(
    X: ArrayLike, *, name: str = "X", ensure_2d: bool = True
) -> NDArray[np.float64]:
    """Convert ``X`` to a finite float array and check its shape.

    Parameters
    ----------
    X : array-like
        Input data.
    name : str, default="X"
        Name used in error messages.
    ensure_2d : bool, default=True
        If True, require shape ``(n_samples, n_features)``.

    Returns
    -------
    ndarray of float64

    Raises
    ------
    TypeError
        If ``X`` cannot be converted to floats.
    ValueError
        If ``X`` has the wrong number of dimensions, is empty, or contains
        NaN/inf values.
    """
    try:
        arr = np.asarray(X, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise TypeError(f"{name} must contain only numeric values.") from exc

    if ensure_2d:
        if arr.ndim == 1:
            raise ValueError(
                f"{name} must be 2-D with shape (n_samples, n_features), got a 1-D "
                "array. Use X.reshape(-1, 1) if you have a single feature."
            )
        if arr.ndim != 2:
            raise ValueError(f"{name} must be 2-D, got {arr.ndim} dimensions.")
        if arr.shape[1] == 0:
            raise ValueError(f"{name} has 0 features.")
    if arr.shape[0] == 0:
        raise ValueError(f"{name} has 0 samples.")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains NaN or infinite values.")
    return arr


def check_X_y(
    X: ArrayLike, y: ArrayLike, *, y_numeric: bool = False
) -> tuple[NDArray[np.float64], NDArray[Any]]:
    """Validate a feature matrix and target vector together.

    Parameters
    ----------
    X : array-like of shape (n_samples, n_features)
    y : array-like of shape (n_samples,)
    y_numeric : bool, default=False
        If True, ``y`` is converted to float and checked for NaN/inf
        (use for regression targets).

    Returns
    -------
    X : ndarray of shape (n_samples, n_features)
    y : ndarray of shape (n_samples,)
    """
    X = check_array(X)
    y = np.asarray(y)
    if y.ndim == 2 and y.shape[1] == 1:
        y = y.ravel()
    if y.ndim != 1:
        raise ValueError(f"y must be 1-D, got shape {y.shape}.")
    if y.shape[0] != X.shape[0]:
        raise ValueError(
            f"X and y have inconsistent lengths: {X.shape[0]} vs {y.shape[0]}."
        )
    if y_numeric:
        y = check_array(y, name="y", ensure_2d=False)
    return X, y


def check_random_state(seed: int | np.random.Generator | None) -> np.random.Generator:
    """Turn ``seed`` into a :class:`numpy.random.Generator`.

    An integer seed always produces the same stream, which is what makes the
    stochastic models in this package reproducible.
    """
    if seed is None or isinstance(seed, (int, np.integer)):
        return np.random.default_rng(seed)
    if isinstance(seed, np.random.Generator):
        return seed
    raise TypeError(f"random_state must be None, an int or a Generator, got {seed!r}.")


class BaseModel:
    """Minimal estimator base class.

    Subclasses store hyperparameters in ``__init__`` and learned values in
    attributes ending with an underscore (e.g. ``coef_``), set by ``fit``.
    """

    def get_params(self) -> dict[str, Any]:
        """Return the hyperparameters passed to ``__init__``."""
        sig = inspect.signature(type(self).__init__)
        return {p: getattr(self, p) for p in sig.parameters if p != "self"}

    def __repr__(self) -> str:
        params = ", ".join(f"{k}={v!r}" for k, v in self.get_params().items())
        return f"{type(self).__name__}({params})"

    def _check_is_fitted(self, *attributes: str) -> None:
        if not all(hasattr(self, a) for a in attributes):
            raise NotFittedError(
                f"This {type(self).__name__} instance is not fitted yet. "
                "Call 'fit' before using this method."
            )

    def _validate_predict_X(self, X: ArrayLike) -> NDArray[np.float64]:
        X = check_array(X)
        if X.shape[1] != self.n_features_in_:
            raise ValueError(
                f"X has {X.shape[1]} features, but {type(self).__name__} was "
                f"fitted with {self.n_features_in_} features."
            )
        return X


def _check_positive_int(value: Any, name: str, minimum: int = 1) -> None:
    if not isinstance(value, (int, np.integer)) or isinstance(value, bool):
        raise TypeError(f"{name} must be an integer, got {value!r}.")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}.")


def _check_positive_float(value: Any, name: str, allow_zero: bool = False) -> None:
    if not isinstance(value, (int, float, np.number)) or isinstance(value, bool):
        raise TypeError(f"{name} must be a number, got {value!r}.")
    if value < 0 or (value == 0 and not allow_zero):
        bound = ">= 0" if allow_zero else "> 0"
        raise ValueError(f"{name} must be {bound}, got {value}.")

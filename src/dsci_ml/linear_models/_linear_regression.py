from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ..base import BaseModel, _check_positive_float, _check_positive_int, check_X_y
from ..metrics import r2_score


class LinearRegression(BaseModel):
    """Ordinary least squares with optional ridge (L2) penalty.

    Minimizes

        L(w, b) = (1 / 2n) * ||y - Xw - b||^2 + (alpha / 2n) * ||w||^2

    The intercept ``b`` is never penalized.

    Parameters
    ----------
    alpha : float, default=0.0
        Ridge penalty strength. ``0`` gives ordinary least squares.
    fit_intercept : bool, default=True
        Whether to learn an intercept.
    solver : {"lstsq", "gd"}, default="lstsq"
        ``"lstsq"`` solves the normal equations
        ``(X^T X + alpha I) w = X^T y`` with a numerically stable least-squares
        routine. ``"gd"`` uses batch gradient descent; scale features first.
    learning_rate : float, default=0.01
        Step size for ``solver="gd"``.
    max_iter : int, default=10_000
        Maximum gradient descent iterations.
    tol : float, default=1e-10
        Stop gradient descent when the loss improves by less than ``tol``.

    Attributes
    ----------
    coef_ : ndarray of shape (n_features,)
    intercept_ : float
    n_features_in_ : int
    n_iter_ : int
        Iterations used (1 for ``"lstsq"``).
    loss_history_ : list of float
        Training loss per iteration (``"gd"`` only, otherwise empty).

    Examples
    --------
    >>> import numpy as np
    >>> X = np.array([[0.0], [1.0], [2.0], [3.0]])
    >>> y = 1 + 2 * X.ravel()
    >>> model = LinearRegression().fit(X, y)
    >>> print(model.coef_.round(6), round(model.intercept_, 6))
    [2.] 1.0
    >>> model.predict([[4.0]])
    array([9.])
    """

    def __init__(
        self,
        alpha: float = 0.0,
        fit_intercept: bool = True,
        solver: str = "lstsq",
        learning_rate: float = 0.01,
        max_iter: int = 10_000,
        tol: float = 1e-10,
    ) -> None:
        self.alpha = alpha
        self.fit_intercept = fit_intercept
        self.solver = solver
        self.learning_rate = learning_rate
        self.max_iter = max_iter
        self.tol = tol

    def fit(self, X: ArrayLike, y: ArrayLike) -> LinearRegression:
        """Estimate ``coef_`` and ``intercept_`` from training data."""
        _check_positive_float(self.alpha, "alpha", allow_zero=True)
        if self.solver not in ("lstsq", "gd"):
            raise ValueError(f"solver must be 'lstsq' or 'gd', got {self.solver!r}.")
        X, y = check_X_y(X, y, y_numeric=True)
        n, p = X.shape
        self.n_features_in_ = p

        # Centering X and y removes the intercept from the optimization; it is
        # recovered afterwards as b = mean(y) - mean(X) @ w.
        x_mean = X.mean(axis=0) if self.fit_intercept else np.zeros(p)
        y_mean = y.mean() if self.fit_intercept else 0.0
        Xc, yc = X - x_mean, y - y_mean

        self.loss_history_: list[float] = []
        if self.solver == "lstsq":
            if self.alpha > 0:
                # Ridge as an augmented least-squares problem:
                # [X; sqrt(alpha) I] w ~ [y; 0]
                Xc = np.vstack([Xc, np.sqrt(self.alpha) * np.eye(p)])
                yc = np.concatenate([yc, np.zeros(p)])
            w, *_ = np.linalg.lstsq(Xc, yc, rcond=None)
            self.n_iter_ = 1
        else:
            _check_positive_float(self.learning_rate, "learning_rate")
            _check_positive_int(self.max_iter, "max_iter")
            w = np.zeros(p)
            prev = np.inf
            for it in range(1, self.max_iter + 1):
                resid = Xc @ w - yc
                loss = (resid @ resid + self.alpha * w @ w) / (2 * n)
                self.loss_history_.append(float(loss))
                # For a convex quadratic, a rising loss means the step is too
                # large and the iterates are diverging.
                if not np.isfinite(loss) or loss > prev * (1 + 1e-9):
                    raise FloatingPointError(
                        "Gradient descent diverged; lower learning_rate or "
                        "standardize the features."
                    )
                if prev - loss < self.tol:
                    break
                prev = loss
                grad = (Xc.T @ resid + self.alpha * w) / n
                w -= self.learning_rate * grad
            self.n_iter_ = it

        self.coef_ = w
        self.intercept_ = float(y_mean - x_mean @ w)
        return self

    def predict(self, X: ArrayLike) -> NDArray[np.float64]:
        """Return ``X @ coef_ + intercept_``."""
        self._check_is_fitted("coef_")
        X = self._validate_predict_X(X)
        return X @ self.coef_ + self.intercept_

    def score(self, X: ArrayLike, y: ArrayLike) -> float:
        """R^2 of the predictions on ``(X, y)``."""
        return r2_score(y, self.predict(X))

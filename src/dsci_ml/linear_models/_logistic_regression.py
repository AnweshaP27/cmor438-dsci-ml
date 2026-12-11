from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ..base import BaseModel, _check_positive_float, _check_positive_int, check_X_y
from ..metrics import accuracy_score


def sigmoid(z: ArrayLike) -> NDArray[np.float64]:
    """Logistic function ``1 / (1 + exp(-z))``, computed without overflow."""
    z = np.asarray(z, dtype=float)
    return 0.5 * (1.0 + np.tanh(0.5 * z))


class LogisticRegression(BaseModel):
    """Binary logistic regression trained by gradient descent.

    Models ``P(y = 1 | x) = sigmoid(w . x + b)`` and minimizes the weighted
    mean cross-entropy plus an L2 penalty:

        L(w, b) = -(1/n) sum_i c_i [y_i log p_i + (1 - y_i) log(1 - p_i)]
                  + (alpha / 2) ||w||^2

    The gradient is ``X^T (c * (p - y)) / n + alpha * w``.

    Parameters
    ----------
    alpha : float, default=0.0
        L2 penalty strength (intercept not penalized).
    learning_rate : float, default=0.1
        Gradient descent step size. Standardize features first.
    max_iter : int, default=10_000
        Maximum iterations.
    tol : float, default=1e-8
        Stop when the gradient norm falls below ``tol``.
    class_weight : {None, "balanced"}, default=None
        ``"balanced"`` weights each class by ``n / (2 * n_class)`` so the
        minority class counts as much as the majority class in the loss.
    fit_intercept : bool, default=True

    Attributes
    ----------
    classes_ : ndarray of shape (2,)
        Original labels; ``classes_[1]`` is the positive class.
    coef_ : ndarray of shape (n_features,)
    intercept_ : float
    n_features_in_ : int
    n_iter_ : int
    loss_history_ : list of float

    Examples
    --------
    >>> import numpy as np
    >>> X = np.array([[0.0], [1.0], [2.0], [3.0], [4.0], [5.0]])
    >>> y = np.array([0, 0, 0, 1, 1, 1])
    >>> model = LogisticRegression().fit(X, y)
    >>> model.predict([[0.0], [5.0]])
    array([0, 1])
    """

    def __init__(
        self,
        alpha: float = 0.0,
        learning_rate: float = 0.1,
        max_iter: int = 10_000,
        tol: float = 1e-8,
        class_weight: str | None = None,
        fit_intercept: bool = True,
    ) -> None:
        self.alpha = alpha
        self.learning_rate = learning_rate
        self.max_iter = max_iter
        self.tol = tol
        self.class_weight = class_weight
        self.fit_intercept = fit_intercept

    def fit(self, X: ArrayLike, y: ArrayLike) -> LogisticRegression:
        """Fit the weights by full-batch gradient descent."""
        _check_positive_float(self.alpha, "alpha", allow_zero=True)
        _check_positive_float(self.learning_rate, "learning_rate")
        _check_positive_int(self.max_iter, "max_iter")
        if self.class_weight not in (None, "balanced"):
            raise ValueError("class_weight must be None or 'balanced'.")
        X, y = check_X_y(X, y)
        self.classes_ = np.unique(y)
        if len(self.classes_) != 2:
            raise ValueError(
                f"LogisticRegression is binary; y has {len(self.classes_)} classes."
            )
        t = (y == self.classes_[1]).astype(float)
        n, p = X.shape
        self.n_features_in_ = p

        if self.class_weight == "balanced":
            counts = np.array([np.sum(t == 0), np.sum(t == 1)])
            c = (n / (2 * counts))[t.astype(int)]
        else:
            c = np.ones(n)

        w, b = np.zeros(p), 0.0
        self.loss_history_: list[float] = []
        for it in range(1, self.max_iter + 1):
            prob = sigmoid(X @ w + b)
            self.loss_history_.append(self._loss(prob, t, c, w))
            err = c * (prob - t)
            grad_w = X.T @ err / n + self.alpha * w
            grad_b = err.mean() if self.fit_intercept else 0.0
            if np.sqrt(grad_w @ grad_w + grad_b**2) < self.tol:
                break
            w -= self.learning_rate * grad_w
            b -= self.learning_rate * grad_b
        self.n_iter_ = it
        self.coef_, self.intercept_ = w, float(b)
        return self

    def _loss(self, prob, t, c, w) -> float:
        prob = np.clip(prob, 1e-15, 1 - 1e-15)
        ce = -np.mean(c * (t * np.log(prob) + (1 - t) * np.log(1 - prob)))
        return float(ce + 0.5 * self.alpha * w @ w)

    def decision_function(self, X: ArrayLike) -> NDArray[np.float64]:
        """Log-odds ``w . x + b`` for each sample."""
        self._check_is_fitted("coef_")
        X = self._validate_predict_X(X)
        return X @ self.coef_ + self.intercept_

    def predict_proba(self, X: ArrayLike) -> NDArray[np.float64]:
        """Class probabilities, shape ``(n_samples, 2)`` ordered as ``classes_``."""
        p1 = sigmoid(self.decision_function(X))
        return np.column_stack([1 - p1, p1])

    def predict(self, X: ArrayLike, threshold: float = 0.5) -> NDArray:
        """Predict ``classes_[1]`` when ``P(class 1) >= threshold``."""
        if not 0 < threshold < 1:
            raise ValueError("threshold must be in (0, 1).")
        p1 = self.predict_proba(X)[:, 1]
        return np.where(p1 >= threshold, self.classes_[1], self.classes_[0])

    def score(self, X: ArrayLike, y: ArrayLike) -> float:
        """Accuracy on ``(X, y)``."""
        return accuracy_score(y, self.predict(X))

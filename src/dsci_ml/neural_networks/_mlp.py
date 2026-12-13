from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ..base import (
    BaseModel,
    _check_positive_float,
    _check_positive_int,
    check_random_state,
    check_X_y,
)
from ..metrics import accuracy_score


def _sigmoid(z: NDArray) -> NDArray[np.float64]:
    """Logistic function 1 / (1 + e^-z), written to avoid overflow in exp."""
    e = np.exp(-np.abs(z))
    return np.where(z >= 0, 1.0 / (1.0 + e), e / (1.0 + e))


def _sigmoid_prime(z: NDArray) -> NDArray[np.float64]:
    s = _sigmoid(z)
    return s * (1.0 - s)


_ACTIVATIONS = {
    "relu": (lambda z: np.maximum(z, 0.0), lambda z: (z > 0).astype(float)),
    "tanh": (np.tanh, lambda z: 1.0 - np.tanh(z) ** 2),
    "sigmoid": (_sigmoid, _sigmoid_prime),
}


def softmax(Z: NDArray) -> NDArray[np.float64]:
    """Row-wise softmax. Subtracting the row max avoids overflow."""
    Z = Z - Z.max(axis=1, keepdims=True)
    E = np.exp(Z)
    return E / E.sum(axis=1, keepdims=True)


class MLPClassifier(BaseModel):
    """Fully connected feed-forward network for multi-class classification.

    Architecture: ``input -> [dense + activation] * L -> dense -> softmax``.
    Training minimizes mean cross-entropy plus an L2 penalty on the weights,

        J = -(1/n) sum_i log p_{i, y_i} + (alpha / 2) sum_l ||W_l||^2

    using mini-batch Adam. Gradients come from backpropagation: for the
    softmax/cross-entropy output the error is ``delta_L = (P - Y) / n``, and it
    is pushed back through each layer with
    ``delta_l = (delta_{l+1} W_{l+1}^T) * act'(Z_l)``.

    Parameters
    ----------
    hidden_layer_sizes : tuple of int, default=(32,)
        Width of each hidden layer.
    activation : {"relu", "tanh", "sigmoid"}, default="relu"
        Hidden-layer activation. Sigmoid ``1 / (1 + e^-z)`` has derivative
        ``s(z)(1 - s(z))``, which is at most 0.25, so gradients shrink as they
        pass back through many sigmoid layers.
    alpha : float, default=1e-4
        L2 penalty strength.
    learning_rate : float, default=1e-3
        Adam step size.
    batch_size : int, default=32
    max_epochs : int, default=300
    tol : float, default=1e-5
        Minimum training-loss improvement that counts as progress.
    n_iter_no_change : int, default=15
        Stop after this many epochs without progress.
    random_state : int, optional
        Seeds weight initialization and batch shuffling.

    Attributes
    ----------
    classes_ : ndarray
    coefs_ : list of ndarray
        Weight matrices; ``coefs_[l]`` has shape (n_in, n_out).
    intercepts_ : list of ndarray
    loss_curve_ : list of float
        Training loss after each epoch.
    n_epochs_ : int
    n_features_in_ : int

    Examples
    --------
    XOR cannot be separated by a line, so it needs the hidden layer:

    >>> import numpy as np
    >>> X = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
    >>> y = np.array([0, 1, 1, 0])
    >>> net = MLPClassifier(hidden_layer_sizes=(8,), learning_rate=0.05,
    ...                     batch_size=4, max_epochs=2000, random_state=0)
    >>> net.fit(X, y).predict(X)
    array([0, 1, 1, 0])
    """

    def __init__(
        self,
        hidden_layer_sizes: tuple[int, ...] = (32,),
        activation: str = "relu",
        alpha: float = 1e-4,
        learning_rate: float = 1e-3,
        batch_size: int = 32,
        max_epochs: int = 300,
        tol: float = 1e-5,
        n_iter_no_change: int = 15,
        random_state: int | None = None,
    ) -> None:
        self.hidden_layer_sizes = hidden_layer_sizes
        self.activation = activation
        self.alpha = alpha
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.max_epochs = max_epochs
        self.tol = tol
        self.n_iter_no_change = n_iter_no_change
        self.random_state = random_state

    # ----------------------------------------------------------- core maths
    def _forward(self, X: NDArray) -> tuple[list[NDArray], list[NDArray]]:
        """Return pre-activations ``Z`` and activations ``A`` for every layer."""
        act, _ = _ACTIVATIONS[self.activation]
        A, Zs = [X], []
        for i, (W, b) in enumerate(zip(self.coefs_, self.intercepts_, strict=True)):
            Z = A[-1] @ W + b
            Zs.append(Z)
            last = i == len(self.coefs_) - 1
            A.append(softmax(Z) if last else act(Z))
        return Zs, A

    def _loss_and_grads(
        self, X: NDArray, Y: NDArray
    ) -> tuple[float, list[NDArray], list[NDArray]]:
        """Penalized cross-entropy and its gradients for one batch.

        ``Y`` is the one-hot target matrix of shape (n, n_classes).
        """
        _, dact = _ACTIVATIONS[self.activation]
        n = X.shape[0]
        Zs, A = self._forward(X)
        P = np.clip(A[-1], 1e-15, 1.0)
        loss = -np.sum(Y * np.log(P)) / n
        loss += 0.5 * self.alpha * sum(np.sum(W * W) for W in self.coefs_)

        grads_W = [np.empty_like(W) for W in self.coefs_]
        grads_b = [np.empty_like(b) for b in self.intercepts_]
        delta = (A[-1] - Y) / n
        for layer in range(len(self.coefs_) - 1, -1, -1):
            grads_W[layer] = A[layer].T @ delta + self.alpha * self.coefs_[layer]
            grads_b[layer] = delta.sum(axis=0)
            if layer > 0:
                delta = (delta @ self.coefs_[layer].T) * dact(Zs[layer - 1])
        return float(loss), grads_W, grads_b

    # --------------------------------------------------------------- public
    def fit(self, X: ArrayLike, y: ArrayLike) -> MLPClassifier:
        """Train the network with mini-batch Adam."""
        if self.activation not in _ACTIVATIONS:
            raise ValueError(f"activation must be one of {list(_ACTIVATIONS)}.")
        if not self.hidden_layer_sizes:
            raise ValueError("hidden_layer_sizes must contain at least one layer.")
        for h in self.hidden_layer_sizes:
            _check_positive_int(h, "hidden layer size")
        _check_positive_float(self.alpha, "alpha", allow_zero=True)
        _check_positive_float(self.learning_rate, "learning_rate")
        _check_positive_int(self.batch_size, "batch_size")
        _check_positive_int(self.max_epochs, "max_epochs")

        X, y = check_X_y(X, y)
        self.classes_, y_idx = np.unique(y, return_inverse=True)
        if len(self.classes_) < 2:
            raise ValueError("y must contain at least two classes.")
        n, p = X.shape
        self.n_features_in_ = p
        Y = np.eye(len(self.classes_))[y_idx]
        rng = check_random_state(self.random_state)

        # He initialization keeps activation variance stable for ReLU layers.
        sizes = [p, *self.hidden_layer_sizes, len(self.classes_)]
        self.coefs_ = [
            rng.normal(0, np.sqrt(2.0 / a), size=(a, b))
            for a, b in zip(sizes[:-1], sizes[1:], strict=True)
        ]
        self.intercepts_ = [np.zeros(b) for b in sizes[1:]]

        params = self.coefs_ + self.intercepts_
        m = [np.zeros_like(q) for q in params]
        v = [np.zeros_like(q) for q in params]
        beta1, beta2, eps, step = 0.9, 0.999, 1e-8, 0

        self.loss_curve_: list[float] = []
        best, stall = np.inf, 0
        for _epoch in range(self.max_epochs):
            order = rng.permutation(n)
            for start in range(0, n, self.batch_size):
                batch = order[start : start + self.batch_size]
                _, gW, gb = self._loss_and_grads(X[batch], Y[batch])
                step += 1
                for q, g, mq, vq in zip(params, gW + gb, m, v, strict=True):
                    mq *= beta1
                    mq += (1 - beta1) * g
                    vq *= beta2
                    vq += (1 - beta2) * g * g
                    m_hat = mq / (1 - beta1**step)
                    v_hat = vq / (1 - beta2**step)
                    q -= self.learning_rate * m_hat / (np.sqrt(v_hat) + eps)
            loss, _, _ = self._loss_and_grads(X, Y)
            self.loss_curve_.append(loss)
            if loss < best - self.tol:
                best, stall = loss, 0
            else:
                stall += 1
                if stall >= self.n_iter_no_change:
                    break
        self.n_epochs_ = len(self.loss_curve_)
        return self

    def predict_proba(self, X: ArrayLike) -> NDArray[np.float64]:
        """Softmax class probabilities, columns ordered as ``classes_``."""
        self._check_is_fitted("coefs_")
        X = self._validate_predict_X(X)
        return self._forward(X)[1][-1]

    def predict(self, X: ArrayLike) -> NDArray:
        """Most probable class."""
        proba = self.predict_proba(X)  # raises NotFittedError if needed
        return self.classes_[np.argmax(proba, axis=1)]

    def score(self, X: ArrayLike, y: ArrayLike) -> float:
        """Accuracy on ``(X, y)``."""
        return accuracy_score(y, self.predict(X))

from __future__ import annotations

from collections.abc import Iterator

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ..base import (
    BaseModel,
    _check_positive_float,
    _check_positive_int,
    check_random_state,
    check_X_y,
)
from ..metrics import accuracy_score, r2_score
from ..neural_networks import softmax
from ..trees import DecisionTreeRegressor


class _BaseGradientBoosting(BaseModel):
    def __init__(
        self,
        n_estimators: int,
        learning_rate: float,
        max_depth: int,
        min_samples_leaf: int,
        subsample: float,
        random_state: int | None,
    ) -> None:
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.subsample = subsample
        self.random_state = random_state

    def _check_gb_params(self) -> None:
        _check_positive_int(self.n_estimators, "n_estimators")
        _check_positive_float(self.learning_rate, "learning_rate")
        _check_positive_int(self.max_depth, "max_depth")
        if not 0 < self.subsample <= 1:
            raise ValueError("subsample must be in (0, 1].")

    def _rows(self, n: int, rng: np.random.Generator) -> NDArray[np.intp]:
        if self.subsample >= 1:
            return np.arange(n)
        return np.sort(
            rng.choice(n, size=max(1, int(self.subsample * n)), replace=False)
        )

    def _new_tree(self, rng: np.random.Generator) -> DecisionTreeRegressor:
        return DecisionTreeRegressor(
            max_depth=self.max_depth,
            min_samples_leaf=self.min_samples_leaf,
            random_state=int(rng.integers(2**31 - 1)),
        )


class GradientBoostingRegressor(_BaseGradientBoosting):
    """Gradient boosting with squared-error loss.

    Starts from the constant ``F_0 = mean(y)`` and adds shallow regression
    trees one at a time. Tree ``m`` is fitted to the current residuals
    ``r_i = y_i - F_{m-1}(x_i)`` (the negative gradient of the squared error),
    and the model is updated as ``F_m = F_{m-1} + learning_rate * h_m``.

    Parameters
    ----------
    n_estimators : int, default=100
        Number of boosting rounds.
    learning_rate : float, default=0.1
        Shrinkage applied to each tree.
    max_depth : int, default=3
    min_samples_leaf : int, default=1
    subsample : float, default=1.0
        Fraction of rows used per round (< 1 gives stochastic boosting).
    random_state : int, optional

    Attributes
    ----------
    init_ : float
    estimators_ : list of DecisionTreeRegressor
    train_score_ : ndarray of shape (n_estimators,)
        Training MSE after each round.
    n_features_in_ : int

    Examples
    --------
    >>> import numpy as np
    >>> X = np.array([[0.0], [1.0], [2.0], [3.0]])
    >>> y = np.array([1.0, 3.0, 5.0, 7.0])
    >>> model = GradientBoostingRegressor(n_estimators=50).fit(X, y)
    >>> model.predict([[0.0], [3.0]]).round(2)
    array([1.02, 6.98])
    """

    def __init__(
        self,
        n_estimators: int = 100,
        learning_rate: float = 0.1,
        max_depth: int = 3,
        min_samples_leaf: int = 1,
        subsample: float = 1.0,
        random_state: int | None = None,
    ) -> None:
        super().__init__(
            n_estimators,
            learning_rate,
            max_depth,
            min_samples_leaf,
            subsample,
            random_state,
        )

    def fit(self, X: ArrayLike, y: ArrayLike) -> GradientBoostingRegressor:
        """Run ``n_estimators`` boosting rounds."""
        self._check_gb_params()
        X, y = check_X_y(X, y, y_numeric=True)
        self.n_features_in_ = X.shape[1]
        rng = check_random_state(self.random_state)
        self.init_ = float(y.mean())
        F = np.full(len(y), self.init_)
        self.estimators_: list[DecisionTreeRegressor] = []
        scores = []
        for _ in range(self.n_estimators):
            rows = self._rows(len(y), rng)
            tree = self._new_tree(rng).fit(X[rows], (y - F)[rows])
            F += self.learning_rate * tree.predict(X)
            self.estimators_.append(tree)
            scores.append(np.mean((y - F) ** 2))
        self.train_score_ = np.array(scores)
        return self

    def staged_predict(self, X: ArrayLike) -> Iterator[NDArray[np.float64]]:
        """Yield predictions after each boosting round."""
        self._check_is_fitted("estimators_")
        X = self._validate_predict_X(X)
        F = np.full(X.shape[0], self.init_)
        for tree in self.estimators_:
            F = F + self.learning_rate * tree.predict(X)
            yield F

    def predict(self, X: ArrayLike) -> NDArray[np.float64]:
        """Prediction of the full ensemble."""
        *_, last = self.staged_predict(X)
        return last

    def score(self, X: ArrayLike, y: ArrayLike) -> float:
        """R^2 on ``(X, y)``."""
        return r2_score(y, self.predict(X))


class GradientBoostingClassifier(_BaseGradientBoosting):
    """Multi-class gradient boosting with the softmax (multinomial) loss.

    The model keeps one score ``F_k(x)`` per class and predicts
    ``p_k = softmax(F)_k``. Each round fits, for every class, a regression
    tree to the negative gradient of the cross-entropy, ``r_ik = y_ik - p_ik``.
    Leaf values are then replaced by a one-step Newton estimate
    (Friedman, 2001, Algorithm 6):

        gamma = (K - 1) / K * sum r_ik / sum |r_ik| (1 - |r_ik|)

    and ``F_k += learning_rate * gamma``. ``F`` starts at the log class priors.

    Parameters
    ----------
    n_estimators : int, default=100
    learning_rate : float, default=0.1
    max_depth : int, default=3
    min_samples_leaf : int, default=1
    subsample : float, default=1.0
    random_state : int, optional

    Attributes
    ----------
    classes_ : ndarray
    init_ : ndarray of shape (n_classes,)
        Log prior of each class.
    estimators_ : list of list of DecisionTreeRegressor
        ``estimators_[m][k]`` is the round-``m`` tree for class ``k``.
    train_score_ : ndarray of shape (n_estimators,)
        Training cross-entropy after each round.
    n_features_in_ : int

    Examples
    --------
    >>> import numpy as np
    >>> X = np.array([[0.0], [1.0], [2.0], [3.0], [4.0], [5.0]])
    >>> y = np.array([0, 0, 0, 1, 1, 1])
    >>> model = GradientBoostingClassifier(n_estimators=20, random_state=0).fit(X, y)
    >>> model.predict([[0.0], [5.0]])
    array([0, 1])
    """

    def __init__(
        self,
        n_estimators: int = 100,
        learning_rate: float = 0.1,
        max_depth: int = 3,
        min_samples_leaf: int = 1,
        subsample: float = 1.0,
        random_state: int | None = None,
    ) -> None:
        super().__init__(
            n_estimators,
            learning_rate,
            max_depth,
            min_samples_leaf,
            subsample,
            random_state,
        )

    def fit(self, X: ArrayLike, y: ArrayLike) -> GradientBoostingClassifier:
        """Run ``n_estimators`` boosting rounds (``n_classes`` trees each)."""
        self._check_gb_params()
        X, y = check_X_y(X, y)
        self.classes_, y_idx = np.unique(y, return_inverse=True)
        K = len(self.classes_)
        if K < 2:
            raise ValueError("y must contain at least two classes.")
        n = X.shape[0]
        self.n_features_in_ = X.shape[1]
        rng = check_random_state(self.random_state)
        Y = np.eye(K)[y_idx]

        self.init_ = np.log(Y.mean(axis=0))
        F = np.tile(self.init_, (n, 1))
        self.estimators_: list[list[DecisionTreeRegressor]] = []
        scores = []
        for _ in range(self.n_estimators):
            P = softmax(F)
            rows = self._rows(n, rng)
            round_trees = []
            for k in range(K):
                r = Y[:, k] - P[:, k]
                tree = self._new_tree(rng).fit(X[rows], r[rows])
                # Newton step per leaf, computed on the rows used for fitting.
                leaves = tree.tree_.apply(X[rows])
                rr = r[rows]
                for leaf in np.unique(leaves):
                    in_leaf = leaves == leaf
                    num = rr[in_leaf].sum()
                    den = np.sum(np.abs(rr[in_leaf]) * (1 - np.abs(rr[in_leaf])))
                    gamma = 0.0 if den < 1e-12 else (K - 1) / K * num / den
                    tree.tree_.value[leaf, 0] = gamma
                F[:, k] += self.learning_rate * tree.predict(X)
                round_trees.append(tree)
            self.estimators_.append(round_trees)
            P = np.clip(softmax(F), 1e-15, 1)
            scores.append(-np.mean(np.log(P[np.arange(n), y_idx])))
        self.train_score_ = np.array(scores)
        return self

    def staged_predict_proba(self, X: ArrayLike) -> Iterator[NDArray[np.float64]]:
        """Yield class probabilities after each boosting round."""
        self._check_is_fitted("estimators_")
        X = self._validate_predict_X(X)
        F = np.tile(self.init_, (X.shape[0], 1))
        for round_trees in self.estimators_:
            F = F.copy()
            for k, tree in enumerate(round_trees):
                F[:, k] += self.learning_rate * tree.predict(X)
            yield softmax(F)

    def predict_proba(self, X: ArrayLike) -> NDArray[np.float64]:
        """Class probabilities of the full ensemble."""
        *_, last = self.staged_predict_proba(X)
        return last

    def predict(self, X: ArrayLike) -> NDArray:
        """Most probable class."""
        proba = self.predict_proba(X)  # raises NotFittedError if needed
        return self.classes_[np.argmax(proba, axis=1)]

    def score(self, X: ArrayLike, y: ArrayLike) -> float:
        """Accuracy on ``(X, y)``."""
        return accuracy_score(y, self.predict(X))

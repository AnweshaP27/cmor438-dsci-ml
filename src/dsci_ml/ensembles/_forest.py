from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ..base import BaseModel, _check_positive_int, check_random_state, check_X_y
from ..metrics import accuracy_score, r2_score
from ..trees import DecisionTreeClassifier, DecisionTreeRegressor


class _BaseForest(BaseModel):
    def __init__(
        self,
        n_estimators: int,
        max_depth: int | None,
        min_samples_leaf: int,
        max_features: int | float | str | None,
        bootstrap: bool,
        oob_score: bool,
        random_state: int | None,
    ) -> None:
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.bootstrap = bootstrap
        self.oob_score = oob_score
        self.random_state = random_state

    def _sample_indices(self, n: int, rng: np.random.Generator) -> NDArray[np.intp]:
        if self.bootstrap:
            return rng.integers(0, n, n)
        return np.arange(n)

    def _check_forest_params(self) -> None:
        _check_positive_int(self.n_estimators, "n_estimators")
        if self.oob_score and not self.bootstrap:
            raise ValueError("oob_score=True requires bootstrap=True.")

    def _make_tree(self, seed: int):
        return self._tree_cls(
            max_depth=self.max_depth,
            min_samples_leaf=self.min_samples_leaf,
            max_features=self.max_features,
            random_state=seed,
        )

    @property
    def feature_importances_(self) -> NDArray[np.float64]:
        """Mean impurity-based importance across trees."""
        self._check_is_fitted("estimators_")
        return np.mean([t.feature_importances_ for t in self.estimators_], axis=0)


class RandomForestClassifier(_BaseForest):
    """Random forest: bagged CART classifiers with random feature subsets.

    Each tree is grown on a bootstrap sample (drawn with replacement) and
    considers only ``max_features`` randomly chosen features per split. Both
    sources of randomness decorrelate the trees, so averaging their predicted
    probabilities reduces variance compared with a single deep tree.

    Parameters
    ----------
    n_estimators : int, default=100
    max_depth : int, optional
    min_samples_leaf : int, default=1
    max_features : int, float, {"sqrt", "log2"} or None, default="sqrt"
    bootstrap : bool, default=True
    oob_score : bool, default=False
        Estimate accuracy on the out-of-bag samples (those left out of each
        tree's bootstrap) - a free validation estimate.
    random_state : int, optional

    Attributes
    ----------
    classes_ : ndarray
    estimators_ : list of DecisionTreeClassifier
    oob_score_ : float
        Only when ``oob_score=True``.
    oob_decision_function_ : ndarray of shape (n_samples, n_classes)
        Only when ``oob_score=True``.
    feature_importances_ : ndarray of shape (n_features,)
    n_features_in_ : int

    Examples
    --------
    >>> import numpy as np
    >>> X = np.array([[0.0], [1.0], [2.0], [3.0], [4.0], [5.0]])
    >>> y = np.array([0, 0, 0, 1, 1, 1])
    >>> forest = RandomForestClassifier(n_estimators=20, random_state=0).fit(X, y)
    >>> forest.predict([[0.0], [5.0]])
    array([0, 1])
    """

    _tree_cls = DecisionTreeClassifier

    def __init__(
        self,
        n_estimators: int = 100,
        max_depth: int | None = None,
        min_samples_leaf: int = 1,
        max_features: int | float | str | None = "sqrt",
        bootstrap: bool = True,
        oob_score: bool = False,
        random_state: int | None = None,
    ) -> None:
        super().__init__(
            n_estimators,
            max_depth,
            min_samples_leaf,
            max_features,
            bootstrap,
            oob_score,
            random_state,
        )

    def fit(self, X: ArrayLike, y: ArrayLike) -> RandomForestClassifier:
        """Grow ``n_estimators`` trees on bootstrap samples."""
        self._check_forest_params()
        X, y = check_X_y(X, y)
        self.classes_, y_idx = np.unique(y, return_inverse=True)
        n, k = X.shape[0], len(self.classes_)
        self.n_features_in_ = X.shape[1]
        rng = check_random_state(self.random_state)

        self.estimators_: list[DecisionTreeClassifier] = []
        oob_votes = np.zeros((n, k))
        for _ in range(self.n_estimators):
            idx = self._sample_indices(n, rng)
            tree = self._make_tree(int(rng.integers(2**31 - 1)))
            tree._fit_encoded(X[idx], y_idx[idx], self.classes_)
            self.estimators_.append(tree)
            if self.oob_score:
                oob = np.setdiff1d(np.arange(n), idx)
                oob_votes[oob] += tree.predict_proba(X[oob])

        if self.oob_score:
            seen = oob_votes.sum(axis=1) > 0
            self.oob_decision_function_ = np.full((n, k), np.nan)
            self.oob_decision_function_[seen] = oob_votes[seen] / oob_votes[seen].sum(
                axis=1, keepdims=True
            )
            pred = np.argmax(oob_votes[seen], axis=1)
            self.oob_score_ = float(np.mean(pred == y_idx[seen]))
        return self

    def predict_proba(self, X: ArrayLike) -> NDArray[np.float64]:
        """Average of the trees' leaf class proportions."""
        self._check_is_fitted("estimators_")
        X = self._validate_predict_X(X)
        return np.mean([t.predict_proba(X) for t in self.estimators_], axis=0)

    def predict(self, X: ArrayLike) -> NDArray:
        """Class with the highest average probability."""
        proba = self.predict_proba(X)  # raises NotFittedError if needed
        return self.classes_[np.argmax(proba, axis=1)]

    def score(self, X: ArrayLike, y: ArrayLike) -> float:
        """Accuracy on ``(X, y)``."""
        return accuracy_score(y, self.predict(X))


class RandomForestRegressor(_BaseForest):
    """Random forest for regression: the average of bagged regression trees.

    Parameters
    ----------
    n_estimators : int, default=100
    max_depth : int, optional
    min_samples_leaf : int, default=1
    max_features : int, float, {"sqrt", "log2"} or None, default=1.0
    bootstrap : bool, default=True
    oob_score : bool, default=False
        Compute the out-of-bag R^2.
    random_state : int, optional

    Attributes
    ----------
    estimators_ : list of DecisionTreeRegressor
    oob_score_ : float
    oob_prediction_ : ndarray of shape (n_samples,)
    feature_importances_ : ndarray of shape (n_features,)
    n_features_in_ : int

    Examples
    --------
    >>> import numpy as np
    >>> X = np.array([[0.0], [1.0], [2.0], [3.0]])
    >>> y = np.array([1.0, 3.0, 5.0, 7.0])
    >>> forest = RandomForestRegressor(n_estimators=20, random_state=0).fit(X, y)
    >>> forest.predict([[0.0], [3.0]]).round(2)
    array([2.2, 5.8])
    """

    _tree_cls = DecisionTreeRegressor

    def __init__(
        self,
        n_estimators: int = 100,
        max_depth: int | None = None,
        min_samples_leaf: int = 1,
        max_features: int | float | str | None = 1.0,
        bootstrap: bool = True,
        oob_score: bool = False,
        random_state: int | None = None,
    ) -> None:
        super().__init__(
            n_estimators,
            max_depth,
            min_samples_leaf,
            max_features,
            bootstrap,
            oob_score,
            random_state,
        )

    def fit(self, X: ArrayLike, y: ArrayLike) -> RandomForestRegressor:
        """Grow ``n_estimators`` regression trees on bootstrap samples."""
        self._check_forest_params()
        X, y = check_X_y(X, y, y_numeric=True)
        n = X.shape[0]
        self.n_features_in_ = X.shape[1]
        rng = check_random_state(self.random_state)

        self.estimators_: list[DecisionTreeRegressor] = []
        oob_sum, oob_count = np.zeros(n), np.zeros(n)
        for _ in range(self.n_estimators):
            idx = self._sample_indices(n, rng)
            tree = self._make_tree(int(rng.integers(2**31 - 1)))
            tree.fit(X[idx], y[idx])
            self.estimators_.append(tree)
            if self.oob_score:
                oob = np.setdiff1d(np.arange(n), idx)
                oob_sum[oob] += tree.predict(X[oob])
                oob_count[oob] += 1

        if self.oob_score:
            seen = oob_count > 0
            self.oob_prediction_ = np.full(n, np.nan)
            self.oob_prediction_[seen] = oob_sum[seen] / oob_count[seen]
            self.oob_score_ = r2_score(y[seen], self.oob_prediction_[seen])
        return self

    def predict(self, X: ArrayLike) -> NDArray[np.float64]:
        """Average of the trees' predictions."""
        self._check_is_fitted("estimators_")
        X = self._validate_predict_X(X)
        return np.mean([t.predict(X) for t in self.estimators_], axis=0)

    def score(self, X: ArrayLike, y: ArrayLike) -> float:
        """R^2 on ``(X, y)``."""
        return r2_score(y, self.predict(X))

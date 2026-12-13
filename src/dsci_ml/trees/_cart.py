"""CART decision trees (Breiman et al., 1984) built with greedy binary splits."""

from __future__ import annotations

from dataclasses import dataclass, field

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

LEAF = -1


@dataclass
class Tree:
    """Flat array representation of a fitted binary tree.

    Node ``i`` splits on ``feature[i] <= threshold[i]``; samples that satisfy
    the test go to ``left[i]``, the rest to ``right[i]``. Leaves have
    ``left[i] == right[i] == -1``. ``value[i]`` holds class proportions
    (classification) or the mean target (regression, one column).
    """

    feature: list[int] = field(default_factory=list)
    threshold: list[float] = field(default_factory=list)
    left: list[int] = field(default_factory=list)
    right: list[int] = field(default_factory=list)
    value: list[NDArray] = field(default_factory=list)
    impurity: list[float] = field(default_factory=list)
    n_node_samples: list[int] = field(default_factory=list)

    def finalize(self) -> None:
        self.feature = np.asarray(self.feature, dtype=np.intp)
        self.threshold = np.asarray(self.threshold, dtype=float)
        self.left = np.asarray(self.left, dtype=np.intp)
        self.right = np.asarray(self.right, dtype=np.intp)
        self.value = np.vstack(self.value)
        self.impurity = np.asarray(self.impurity)
        self.n_node_samples = np.asarray(self.n_node_samples)

    @property
    def node_count(self) -> int:
        return len(self.feature)

    def apply(self, X: NDArray) -> NDArray[np.intp]:
        """Index of the leaf each row of ``X`` lands in (vectorized descent)."""
        node = np.zeros(X.shape[0], dtype=np.intp)
        active = self.left[node] != LEAF
        while active.any():
            rows = np.flatnonzero(active)
            n = node[rows]
            go_left = X[rows, self.feature[n]] <= self.threshold[n]
            node[rows] = np.where(go_left, self.left[n], self.right[n])
            active = self.left[node] != LEAF
        return node

    def depth(self) -> int:
        def _d(i: int) -> int:
            if self.left[i] == LEAF:
                return 0
            return 1 + max(_d(self.left[i]), _d(self.right[i]))

        return _d(0)


# ------------------------------------------------------------- impurities
def _gini(counts: NDArray, n: NDArray) -> NDArray:
    p = counts / n[..., None]
    return 1.0 - np.sum(p * p, axis=-1)


def _entropy(counts: NDArray, n: NDArray) -> NDArray:
    p = counts / n[..., None]
    with np.errstate(divide="ignore", invalid="ignore"):
        logs = np.where(p > 0, np.log2(np.where(p > 0, p, 1.0)), 0.0)
    return -np.sum(p * logs, axis=-1)


_CLF_CRITERIA = {"gini": _gini, "entropy": _entropy}


# --------------------------------------------- cost-complexity pruning
def _subtree_stats(tree: Tree) -> tuple[NDArray, NDArray, NDArray]:
    """Total leaf risk R(T_t) and leaf count |T_t| below every node.

    Risk is the node impurity weighted by its share of the training samples,
    so the risk of the whole tree is the weighted impurity of its leaves.
    """
    n = tree.node_count
    risk = tree.impurity * tree.n_node_samples / tree.n_node_samples[0]
    sub_risk, n_leaves = risk.copy(), np.ones(n, dtype=np.intp)
    # Children always have larger indices than their parent, so a reverse
    # sweep visits every child before its parent.
    for i in range(n - 1, -1, -1):
        if tree.left[i] != LEAF:
            lc, rc = tree.left[i], tree.right[i]
            sub_risk[i] = sub_risk[lc] + sub_risk[rc]
            n_leaves[i] = n_leaves[lc] + n_leaves[rc]
    return risk, sub_risk, n_leaves


def _weakest_links(tree: Tree):
    """Yield ``(alpha, node)`` in the order weakest-link pruning collapses nodes.

    Collapsing the subtree at ``t`` into a leaf raises the risk by
    ``R(t) - R(T_t)`` and removes ``|T_t| - 1`` leaves. The cost-complexity
    criterion ``R(T) + alpha |T|`` therefore prefers the collapsed tree once
    ``alpha >= g(t) = (R(t) - R(T_t)) / (|T_t| - 1)``. Each step collapses the
    node with the smallest ``g`` (Breiman et al., 1984, ch. 3). The tree is
    modified in place.
    """
    while tree.left[0] != LEAF:
        risk, sub_risk, n_leaves = _subtree_stats(tree)
        internal = tree.left != LEAF
        reachable = np.zeros(tree.node_count, dtype=bool)
        stack = [0]
        while stack:
            i = stack.pop()
            reachable[i] = True
            if internal[i]:
                stack += [tree.left[i], tree.right[i]]
        g = np.full(tree.node_count, np.inf)
        ok = internal & reachable
        g[ok] = (risk[ok] - sub_risk[ok]) / (n_leaves[ok] - 1)
        node = int(np.argmin(g))
        yield max(float(g[node]), 0.0), node
        tree.left[node] = tree.right[node] = LEAF


def _compact(tree: Tree) -> Tree:
    """Copy of ``tree`` without the nodes cut off by pruning."""
    keep: list[int] = []
    stack = [0]
    while stack:
        i = stack.pop()
        keep.append(i)
        if tree.left[i] != LEAF:
            stack += [tree.right[i], tree.left[i]]
    keep_arr = np.array(keep)
    new_id = np.full(tree.node_count, LEAF, dtype=np.intp)
    new_id[keep_arr] = np.arange(len(keep_arr))
    leaf = tree.left[keep_arr] == LEAF
    out = Tree()
    out.feature = np.where(leaf, LEAF, tree.feature[keep_arr])
    out.threshold = np.where(leaf, np.nan, tree.threshold[keep_arr])
    out.left = np.where(leaf, LEAF, new_id[tree.left[keep_arr]])
    out.right = np.where(leaf, LEAF, new_id[tree.right[keep_arr]])
    out.value = tree.value[keep_arr]
    out.impurity = tree.impurity[keep_arr]
    out.n_node_samples = tree.n_node_samples[keep_arr]
    return out


def _impurity_importances(tree: Tree, n_features: int) -> NDArray:
    """Unnormalized impurity decrease credited to each feature."""
    imp = np.zeros(n_features)
    w = tree.impurity * tree.n_node_samples
    for i in np.flatnonzero(tree.left != LEAF):
        imp[tree.feature[i]] += w[i] - w[tree.left[i]] - w[tree.right[i]]
    return imp


class _BaseDecisionTree(BaseModel):
    _is_classifier = False

    def __init__(
        self,
        criterion: str,
        max_depth: int | None = None,
        min_samples_split: int = 2,
        min_samples_leaf: int = 1,
        max_features: int | float | str | None = None,
        min_impurity_decrease: float = 0.0,
        ccp_alpha: float = 0.0,
        random_state: int | None = None,
    ) -> None:
        self.criterion = criterion
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.min_impurity_decrease = min_impurity_decrease
        self.ccp_alpha = ccp_alpha
        self.random_state = random_state

    # ----------------------------------------------------- validation
    def _check_params(self, n_features: int) -> int:
        if self.max_depth is not None:
            _check_positive_int(self.max_depth, "max_depth")
        _check_positive_int(self.min_samples_split, "min_samples_split", minimum=2)
        _check_positive_int(self.min_samples_leaf, "min_samples_leaf")
        _check_positive_float(
            self.min_impurity_decrease, "min_impurity_decrease", allow_zero=True
        )
        _check_positive_float(self.ccp_alpha, "ccp_alpha", allow_zero=True)
        mf = self.max_features
        if mf is None:
            return n_features
        if mf == "sqrt":
            return max(1, int(np.sqrt(n_features)))
        if mf == "log2":
            return max(1, int(np.log2(n_features)))
        if isinstance(mf, (int, np.integer)) and not isinstance(mf, bool):
            if not 1 <= mf <= n_features:
                raise ValueError(f"max_features must be in [1, {n_features}].")
            return int(mf)
        if isinstance(mf, float):
            if not 0 < mf <= 1:
                raise ValueError("A float max_features must be in (0, 1].")
            return max(1, int(mf * n_features))
        raise ValueError(f"Invalid max_features: {mf!r}.")

    # ---------------------------------------------------------- impurity
    def _node_impurity(self, target: NDArray) -> float:
        if self._is_classifier:
            counts = target.sum(axis=0)
            return float(_CLF_CRITERIA[self.criterion](counts, np.array(len(target))))
        return float(target.var())

    def _node_value(self, target: NDArray) -> NDArray:
        if self._is_classifier:
            return target.mean(axis=0)
        return np.array([target.mean()])

    def _best_split_on_feature(self, x: NDArray, target: NDArray, parent: float):
        """Best threshold for one feature. Returns ``(gain, threshold)``.

        Sorting once and taking cumulative sums gives the child statistics for
        every candidate threshold in O(m log m).
        """
        m = len(x)
        order = np.argsort(x, kind="stable")
        xs = x[order]
        pos = np.arange(1, m)  # left child = first `pos` sorted samples
        valid = (xs[1:] > xs[:-1]) & (pos >= self.min_samples_leaf)
        valid &= (m - pos) >= self.min_samples_leaf
        if not valid.any():
            return -np.inf, None
        n_left = pos.astype(float)
        n_right = m - n_left

        if self._is_classifier:
            cum = np.cumsum(target[order], axis=0)[:-1]
            total = cum[-1] + target[order][-1]
            imp_fn = _CLF_CRITERIA[self.criterion]
            child = (
                n_left * imp_fn(cum, n_left) + n_right * imp_fn(total - cum, n_right)
            ) / m
        else:
            t = target[order]
            s, s2 = np.cumsum(t)[:-1], np.cumsum(t * t)[:-1]
            S, S2 = s[-1] + t[-1], s2[-1] + t[-1] ** 2
            sse_left = s2 - s * s / n_left
            sse_right = (S2 - s2) - (S - s) ** 2 / n_right
            child = (sse_left + sse_right) / m

        gain = np.where(valid, parent - child, -np.inf)
        best = int(np.argmax(gain))
        return float(gain[best]), float((xs[best] + xs[best + 1]) / 2)

    # -------------------------------------------------------------- build
    def _build(self, X: NDArray, target: NDArray, rng: np.random.Generator) -> None:
        n_total, n_features = X.shape
        k = self._check_params(n_features)
        tree = Tree()
        importances = np.zeros(n_features)

        def grow(idx: NDArray, depth: int) -> int:
            node_target = target[idx]
            node = tree.node_count
            impurity = self._node_impurity(node_target)
            tree.feature.append(LEAF)
            tree.threshold.append(np.nan)
            tree.left.append(LEAF)
            tree.right.append(LEAF)
            tree.value.append(self._node_value(node_target))
            tree.impurity.append(impurity)
            tree.n_node_samples.append(len(idx))

            if (
                (self.max_depth is not None and depth >= self.max_depth)
                or len(idx) < self.min_samples_split
                or len(idx) < 2 * self.min_samples_leaf
                or impurity <= 1e-12
            ):
                return node

            # Visit features in random order; stop after k non-constant ones
            # (random forests rely on this feature subsampling).
            best_gain, best_feat, best_thr, seen = -np.inf, -1, 0.0, 0
            for f in rng.permutation(n_features):
                x = X[idx, f]
                if x.min() == x.max():
                    continue
                gain, thr = self._best_split_on_feature(x, node_target, impurity)
                seen += 1
                if thr is not None and gain > best_gain:
                    best_gain, best_feat, best_thr = gain, int(f), thr
                if seen >= k and best_feat >= 0:
                    break

            weighted_gain = best_gain * len(idx) / n_total
            # Zero-gain splits are allowed (as in CART) because a split that
            # looks useless alone can enable good splits below it (e.g. XOR).
            if best_feat < 0 or weighted_gain + 1e-12 < self.min_impurity_decrease:
                return node

            importances[best_feat] += best_gain * len(idx)
            mask = X[idx, best_feat] <= best_thr
            tree.feature[node], tree.threshold[node] = best_feat, best_thr
            tree.left[node] = grow(idx[mask], depth + 1)
            tree.right[node] = grow(idx[~mask], depth + 1)
            return node

        grow(np.arange(n_total), 0)
        tree.finalize()
        if self.ccp_alpha > 0:
            for alpha, node in _weakest_links(tree):
                if alpha > self.ccp_alpha:
                    break
                tree.left[node] = tree.right[node] = LEAF
            tree = _compact(tree)
            importances = _impurity_importances(tree, n_features)
        self.tree_ = tree
        total = importances.sum()
        self.feature_importances_ = importances / total if total > 0 else importances

    # ------------------------------------------------------------- public
    def apply(self, X: ArrayLike) -> NDArray[np.intp]:
        """Leaf index for each sample."""
        self._check_is_fitted("tree_")
        return self.tree_.apply(self._validate_predict_X(X))

    def get_depth(self) -> int:
        """Depth of the fitted tree (a single leaf has depth 0)."""
        self._check_is_fitted("tree_")
        return self.tree_.depth()

    def get_n_leaves(self) -> int:
        """Number of leaves."""
        self._check_is_fitted("tree_")
        return int(np.sum(self.tree_.left == LEAF))

    def export_text(self, feature_names: list[str] | None = None, decimals: int = 3):
        """Readable if/else listing of the fitted tree."""
        self._check_is_fitted("tree_")
        t = self.tree_
        names = feature_names or [f"x{i}" for i in range(self.n_features_in_)]
        lines: list[str] = []

        def leaf_text(i: int) -> str:
            if self._is_classifier:
                return f"class: {self.classes_[int(np.argmax(t.value[i]))]}"
            return f"value: {t.value[i][0]:.{decimals}f}"

        def walk(i: int, indent: str) -> None:
            if t.left[i] == LEAF:
                lines.append(f"{indent}|--- {leaf_text(i)} (n={t.n_node_samples[i]})")
                return
            rule = f"{names[t.feature[i]]} <= {t.threshold[i]:.{decimals}f}"
            lines.append(f"{indent}|--- {rule}")
            walk(t.left[i], indent + "|   ")
            lines.append(f"{indent}|--- not ({rule})")
            walk(t.right[i], indent + "|   ")

        walk(0, "")
        return "\n".join(lines)


class DecisionTreeClassifier(_BaseDecisionTree):
    """CART classification tree.

    Each split chooses the feature and threshold that maximize the impurity
    decrease ``I(parent) - (n_L I(left) + n_R I(right)) / n``, where ``I`` is
    Gini impurity ``1 - sum_k p_k^2`` or entropy ``-sum_k p_k log2 p_k``.

    Parameters
    ----------
    criterion : {"gini", "entropy"}, default="gini"
    max_depth : int, optional
        Maximum depth; ``None`` grows until leaves are pure or too small.
    min_samples_split : int, default=2
    min_samples_leaf : int, default=1
    max_features : int, float, {"sqrt", "log2"} or None, default=None
        Number of features to consider per split (None = all).
    min_impurity_decrease : float, default=0.0
        Minimum weighted impurity decrease required to split.
    ccp_alpha : float, default=0.0
        Cost-complexity pruning strength. After growing, subtrees are
        collapsed (weakest link first) while that lowers
        ``R(T) + ccp_alpha * n_leaves``, where ``R(T)`` is the sample-weighted
        impurity of the leaves. 0 means no pruning.
    random_state : int, optional
        Controls the random feature order (matters for ties and
        ``max_features``).

    Attributes
    ----------
    classes_ : ndarray
    tree_ : Tree
    feature_importances_ : ndarray of shape (n_features,)
    n_features_in_ : int

    Examples
    --------
    >>> import numpy as np
    >>> X = np.array([[0.0], [1.0], [2.0], [3.0], [4.0], [5.0]])
    >>> y = np.array([0, 0, 0, 1, 1, 1])
    >>> tree = DecisionTreeClassifier(max_depth=1).fit(X, y)
    >>> print(tree.export_text())
    |--- x0 <= 2.500
    |   |--- class: 0 (n=3)
    |--- not (x0 <= 2.500)
    |   |--- class: 1 (n=3)
    """

    _is_classifier = True

    def __init__(
        self,
        criterion: str = "gini",
        max_depth: int | None = None,
        min_samples_split: int = 2,
        min_samples_leaf: int = 1,
        max_features: int | float | str | None = None,
        min_impurity_decrease: float = 0.0,
        ccp_alpha: float = 0.0,
        random_state: int | None = None,
    ) -> None:
        super().__init__(
            criterion,
            max_depth,
            min_samples_split,
            min_samples_leaf,
            max_features,
            min_impurity_decrease,
            ccp_alpha,
            random_state,
        )

    def fit(self, X: ArrayLike, y: ArrayLike) -> DecisionTreeClassifier:
        """Grow the tree on ``(X, y)``."""
        X, y = check_X_y(X, y)
        classes, y_idx = np.unique(y, return_inverse=True)
        return self._fit_encoded(X, y_idx, classes)

    def _fit_encoded(
        self, X: NDArray, y_idx: NDArray, classes: NDArray
    ) -> DecisionTreeClassifier:
        """Fit on integer-encoded labels (used by ensembles so every tree
        knows about all classes, even ones missing from its bootstrap)."""
        if self.criterion not in _CLF_CRITERIA:
            raise ValueError(f"criterion must be one of {list(_CLF_CRITERIA)}.")
        self.classes_ = classes
        self.n_features_in_ = X.shape[1]
        onehot = np.eye(len(classes))[y_idx]
        self._build(X, onehot, check_random_state(self.random_state))
        return self

    def predict_proba(self, X: ArrayLike) -> NDArray[np.float64]:
        """Class proportions in the leaf each sample falls into."""
        leaves = self.apply(X)  # raises NotFittedError if needed
        return self.tree_.value[leaves]

    def predict(self, X: ArrayLike) -> NDArray:
        """Majority class of the leaf."""
        proba = self.predict_proba(X)  # raises NotFittedError if needed
        return self.classes_[np.argmax(proba, axis=1)]

    def score(self, X: ArrayLike, y: ArrayLike) -> float:
        """Accuracy on ``(X, y)``."""
        return accuracy_score(y, self.predict(X))


class DecisionTreeRegressor(_BaseDecisionTree):
    """CART regression tree.

    Splits minimize the summed squared error of the two children; each leaf
    predicts the mean target of its training samples.

    Parameters
    ----------
    criterion : {"squared_error"}, default="squared_error"
    max_depth, min_samples_split, min_samples_leaf, max_features,
    min_impurity_decrease, ccp_alpha, random_state
        As in :class:`DecisionTreeClassifier`.

    Attributes
    ----------
    tree_ : Tree
    feature_importances_ : ndarray of shape (n_features,)
    n_features_in_ : int

    Examples
    --------
    A stump splits the four points in half and predicts each half's mean:

    >>> import numpy as np
    >>> X = np.array([[0.0], [1.0], [2.0], [3.0]])
    >>> y = np.array([1.0, 3.0, 5.0, 7.0])
    >>> DecisionTreeRegressor(max_depth=1).fit(X, y).predict([[0.0], [3.0]])
    array([2., 6.])
    """

    def __init__(
        self,
        criterion: str = "squared_error",
        max_depth: int | None = None,
        min_samples_split: int = 2,
        min_samples_leaf: int = 1,
        max_features: int | float | str | None = None,
        min_impurity_decrease: float = 0.0,
        ccp_alpha: float = 0.0,
        random_state: int | None = None,
    ) -> None:
        super().__init__(
            criterion,
            max_depth,
            min_samples_split,
            min_samples_leaf,
            max_features,
            min_impurity_decrease,
            ccp_alpha,
            random_state,
        )

    def fit(self, X: ArrayLike, y: ArrayLike) -> DecisionTreeRegressor:
        """Grow the tree on ``(X, y)``."""
        if self.criterion != "squared_error":
            raise ValueError("criterion must be 'squared_error'.")
        X, y = check_X_y(X, y, y_numeric=True)
        self.n_features_in_ = X.shape[1]
        self._build(X, y, check_random_state(self.random_state))
        return self

    def predict(self, X: ArrayLike) -> NDArray[np.float64]:
        """Mean training target of the leaf each sample falls into."""
        leaves = self.apply(X)  # raises NotFittedError if needed
        return self.tree_.value[leaves, 0]

    def score(self, X: ArrayLike, y: ArrayLike) -> float:
        """R^2 on ``(X, y)``."""
        return r2_score(y, self.predict(X))

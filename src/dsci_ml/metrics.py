"""Evaluation metrics for regression, classification and clustering."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .base import check_array, check_random_state

__all__ = [
    "accuracy_score",
    "adjusted_rand_score",
    "balanced_accuracy_score",
    "bootstrap_ci",
    "confusion_matrix",
    "f1_score",
    "log_loss",
    "mean_absolute_error",
    "mean_squared_error",
    "precision_score",
    "r2_score",
    "recall_score",
    "roc_auc_score",
    "root_mean_squared_error",
    "silhouette_score",
]


def _pair(y_true: ArrayLike, y_pred: ArrayLike) -> tuple[NDArray, NDArray]:
    a, b = np.asarray(y_true), np.asarray(y_pred)
    if a.shape[0] != b.shape[0]:
        raise ValueError(f"Length mismatch: {a.shape[0]} vs {b.shape[0]}.")
    if a.shape[0] == 0:
        raise ValueError("Empty input.")
    return a, b


# ---------------------------------------------------------------- regression
def mean_squared_error(y_true: ArrayLike, y_pred: ArrayLike) -> float:
    """Mean of squared residuals, ``mean((y - y_hat)^2)``."""
    a, b = _pair(y_true, y_pred)
    return float(np.mean((a.astype(float) - b.astype(float)) ** 2))


def root_mean_squared_error(y_true: ArrayLike, y_pred: ArrayLike) -> float:
    """Square root of the MSE, in the units of the target."""
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def mean_absolute_error(y_true: ArrayLike, y_pred: ArrayLike) -> float:
    """Mean of absolute residuals."""
    a, b = _pair(y_true, y_pred)
    return float(np.mean(np.abs(a.astype(float) - b.astype(float))))


def r2_score(y_true: ArrayLike, y_pred: ArrayLike) -> float:
    """Coefficient of determination, ``1 - SS_res / SS_tot``.

    1 is a perfect fit, 0 matches always predicting the mean of ``y_true``,
    and negative values are worse than that baseline.
    """
    a, b = _pair(y_true, y_pred)
    a, b = a.astype(float), b.astype(float)
    ss_res = np.sum((a - b) ** 2)
    ss_tot = np.sum((a - a.mean()) ** 2)
    if ss_tot == 0:
        return 1.0 if ss_res == 0 else 0.0
    return float(1 - ss_res / ss_tot)


# ------------------------------------------------------------ classification
def accuracy_score(y_true: ArrayLike, y_pred: ArrayLike) -> float:
    """Fraction of exact label matches."""
    a, b = _pair(y_true, y_pred)
    return float(np.mean(a == b))


def confusion_matrix(
    y_true: ArrayLike, y_pred: ArrayLike, labels: ArrayLike | None = None
) -> NDArray[np.int64]:
    """Counts ``C[i, j]`` of samples with true label ``i`` predicted as ``j``.

    Rows and columns follow ``labels`` (default: sorted union of labels).
    """
    a, b = _pair(y_true, y_pred)
    labels = np.unique(np.concatenate([a, b])) if labels is None else np.asarray(labels)
    index = {lab: i for i, lab in enumerate(labels)}
    cm = np.zeros((len(labels), len(labels)), dtype=np.int64)
    for t, p in zip(a, b, strict=True):
        if t in index and p in index:
            cm[index[t], index[p]] += 1
    return cm


def _prf(y_true, y_pred, pos_label, average):
    a, b = _pair(y_true, y_pred)
    if average == "binary":
        classes = [pos_label]
    elif average == "macro":
        classes = list(np.unique(np.concatenate([a, b])))
    else:
        raise ValueError("average must be 'binary' or 'macro'.")
    out = []
    for c in classes:
        tp = np.sum((a == c) & (b == c))
        fp = np.sum((a != c) & (b == c))
        fn = np.sum((a == c) & (b != c))
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = (
            2 * precision * recall / (precision + recall) if precision + recall else 0.0
        )
        out.append((precision, recall, f1))
    return np.mean(out, axis=0)


def precision_score(y_true, y_pred, pos_label=1, average: str = "binary") -> float:
    """Precision ``TP / (TP + FP)``; ``average='macro'`` averages over classes."""
    return float(_prf(y_true, y_pred, pos_label, average)[0])


def recall_score(y_true, y_pred, pos_label=1, average: str = "binary") -> float:
    """Recall ``TP / (TP + FN)``; ``average='macro'`` averages over classes."""
    return float(_prf(y_true, y_pred, pos_label, average)[1])


def f1_score(y_true, y_pred, pos_label=1, average: str = "binary") -> float:
    """Harmonic mean of precision and recall."""
    return float(_prf(y_true, y_pred, pos_label, average)[2])


def balanced_accuracy_score(y_true: ArrayLike, y_pred: ArrayLike) -> float:
    """Mean per-class recall. Robust to class imbalance."""
    a, _ = _pair(y_true, y_pred)
    classes = np.unique(a)
    return float(np.mean([np.mean(np.asarray(y_pred)[a == c] == c) for c in classes]))


def log_loss(y_true: ArrayLike, proba: ArrayLike, eps: float = 1e-15) -> float:
    """Mean cross-entropy.

    Parameters
    ----------
    y_true : array-like of shape (n_samples,)
        Integer class indices ``0..K-1``.
    proba : array-like of shape (n_samples, K) or (n_samples,)
        Predicted probabilities. A 1-D input is read as P(class 1).
    """
    y = np.asarray(y_true).astype(int)
    p = np.asarray(proba, dtype=float)
    if p.ndim == 1:
        p = np.column_stack([1 - p, p])
    if p.shape[0] != y.shape[0]:
        raise ValueError("Length mismatch between y_true and proba.")
    p = np.clip(p, eps, 1 - eps)
    return float(-np.mean(np.log(p[np.arange(len(y)), y])))


def roc_auc_score(y_true: ArrayLike, scores: ArrayLike) -> float:
    """Area under the ROC curve for binary labels in ``{0, 1}``.

    Uses the rank (Mann-Whitney) form: the probability that a random positive
    scores higher than a random negative, with ties counted as one half.
    """
    y, s = _pair(y_true, scores)
    y = y.astype(int)
    if set(np.unique(y)) != {0, 1}:
        raise ValueError("roc_auc_score needs both classes 0 and 1 in y_true.")
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s))
    s_sorted = s[order]
    i = 0
    while i < len(s):  # average ranks over ties
        j = i
        while j + 1 < len(s) and s_sorted[j + 1] == s_sorted[i]:
            j += 1
        ranks[order[i : j + 1]] = (i + j) / 2 + 1
        i = j + 1
    n_pos, n_neg = y.sum(), len(y) - y.sum()
    return float((ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


# ---------------------------------------------------------------- clustering
def silhouette_score(X: ArrayLike, labels: ArrayLike) -> float:
    """Mean silhouette coefficient ``(b - a) / max(a, b)`` over all samples.

    ``a`` is the mean distance to the sample's own cluster and ``b`` the mean
    distance to the nearest other cluster. Samples labelled ``-1`` (DBSCAN
    noise) are excluded.
    """
    X = check_array(X)
    labels = np.asarray(labels)
    keep = labels != -1
    X, labels = X[keep], labels[keep]
    clusters = np.unique(labels)
    if not 2 <= len(clusters) <= len(X) - 1:
        raise ValueError("silhouette_score needs 2 <= n_clusters <= n_samples - 1.")
    D = np.sqrt(np.maximum(((X[:, None, :] - X[None, :, :]) ** 2).sum(-1), 0))
    sil = np.zeros(len(X))
    for i in range(len(X)):
        own = labels == labels[i]
        if own.sum() == 1:
            continue  # silhouette of a singleton is defined as 0
        a = D[i, own].sum() / (own.sum() - 1)
        b = min(D[i, labels == c].mean() for c in clusters if c != labels[i])
        sil[i] = (b - a) / max(a, b)
    return float(sil.mean())


def adjusted_rand_score(labels_true: ArrayLike, labels_pred: ArrayLike) -> float:
    """Rand index corrected for chance agreement between two partitions.

    1 means identical clusterings (up to relabelling); about 0 means no more
    agreement than random labels.
    """
    a, b = _pair(labels_true, labels_pred)
    _, ai = np.unique(a, return_inverse=True)
    _, bi = np.unique(b, return_inverse=True)
    table = np.zeros((ai.max() + 1, bi.max() + 1))
    np.add.at(table, (ai, bi), 1)

    def comb2(x):
        return x * (x - 1) / 2

    sum_ij = comb2(table).sum()
    sum_a = comb2(table.sum(axis=1)).sum()
    sum_b = comb2(table.sum(axis=0)).sum()
    expected = sum_a * sum_b / comb2(len(a))
    max_index = (sum_a + sum_b) / 2
    if max_index == expected:
        return 1.0
    return float((sum_ij - expected) / (max_index - expected))


# --------------------------------------------------------------- uncertainty
def bootstrap_ci(
    metric: Callable[[NDArray, NDArray], float],
    y_true: ArrayLike,
    y_pred: ArrayLike,
    n_boot: int = 1000,
    alpha: float = 0.05,
    random_state: int | None = None,
) -> tuple[float, float, float]:
    """Point estimate and percentile bootstrap interval for a metric.

    Test samples are resampled with replacement ``n_boot`` times and the
    metric is recomputed each time.

    Returns
    -------
    estimate, lower, upper : float
    """
    a, b = _pair(y_true, y_pred)
    rng = check_random_state(random_state)
    stats = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(a), len(a))
        try:
            stats.append(metric(a[idx], b[idx]))
        except ValueError:
            continue  # e.g. a resample containing a single class
    lo, hi = np.percentile(stats, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(metric(a, b)), float(lo), float(hi)

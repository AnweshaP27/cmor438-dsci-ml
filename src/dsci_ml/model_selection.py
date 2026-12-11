"""Data splitting utilities, including splits that keep groups together."""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .base import check_random_state

__all__ = ["group_kfold", "group_train_test_split", "train_test_split"]


def _check_test_size(test_size: float) -> None:
    if not 0 < test_size < 1:
        raise ValueError(f"test_size must be in (0, 1), got {test_size}.")


def train_test_split(
    *arrays: ArrayLike,
    test_size: float = 0.25,
    stratify: ArrayLike | None = None,
    random_state: int | None = None,
) -> list[NDArray]:
    """Randomly split arrays into train and test parts.

    Parameters
    ----------
    *arrays : array-like
        Arrays with the same first dimension.
    test_size : float, default=0.25
        Fraction of samples placed in the test set.
    stratify : array-like, optional
        Class labels. If given, each class is split in the same proportion.
    random_state : int, optional
        Seed for reproducibility.

    Returns
    -------
    list
        ``[a_train, a_test, b_train, b_test, ...]``.
    """
    if not arrays:
        raise ValueError("At least one array is required.")
    _check_test_size(test_size)
    arrays_np = [np.asarray(a) for a in arrays]
    n = arrays_np[0].shape[0]
    if any(a.shape[0] != n for a in arrays_np):
        raise ValueError("All arrays must have the same number of samples.")
    rng = check_random_state(random_state)

    if stratify is None:
        perm = rng.permutation(n)
        n_test = max(1, int(round(test_size * n)))
        test_idx = perm[:n_test]
    else:
        labels = np.asarray(stratify)
        test_parts = []
        for cls in np.unique(labels):
            idx = rng.permutation(np.flatnonzero(labels == cls))
            test_parts.append(idx[: int(round(test_size * len(idx)))])
        test_idx = np.concatenate(test_parts)

    mask = np.zeros(n, dtype=bool)
    mask[test_idx] = True
    out: list[NDArray] = []
    for a in arrays_np:
        out.extend([a[~mask], a[mask]])
    return out


def _groups_by_class(
    groups: NDArray, stratify: ArrayLike | None
) -> dict[object, NDArray]:
    """Map each class to its distinct groups (one class if not stratified)."""
    if stratify is None:
        return {None: np.unique(groups)}
    labels = np.asarray(stratify)
    if labels.shape[0] != groups.shape[0]:
        raise ValueError("stratify must have one label per sample.")
    out: dict[object, NDArray] = {}
    for g in np.unique(groups):
        g_labels = np.unique(labels[groups == g])
        if len(g_labels) != 1:
            raise ValueError(
                f"Group {g!r} has several stratify labels; stratified group "
                "splitting needs each group to belong to a single class."
            )
        out.setdefault(g_labels[0], []).append(g)
    return {k: np.array(v) for k, v in out.items()}


def group_train_test_split(
    groups: ArrayLike,
    test_size: float = 0.25,
    stratify: ArrayLike | None = None,
    random_state: int | None = None,
) -> tuple[NDArray[np.intp], NDArray[np.intp]]:
    """Split sample indices so that no group appears in both parts.

    Use this when samples from the same source (e.g. the same dancer) are
    correlated; a plain random split would let the model "recognize the
    person" and overstate test performance.

    Parameters
    ----------
    groups : array-like of shape (n_samples,)
        Group label of each sample.
    test_size : float, default=0.25
        Fraction of groups assigned to the test set (per class if stratified).
    stratify : array-like of shape (n_samples,), optional
        Class of each sample. Every group must belong to one class; test groups
        are then drawn separately within each class so all classes appear in
        both parts.
    random_state : int, optional

    Returns
    -------
    train_idx, test_idx : ndarray of int
    """
    _check_test_size(test_size)
    groups = np.asarray(groups)
    rng = check_random_state(random_state)
    test_groups = []
    for class_groups in _groups_by_class(groups, stratify).values():
        if len(class_groups) < 2:
            raise ValueError("Need at least two distinct groups (per class) to split.")
        n_test = min(
            len(class_groups) - 1, max(1, int(round(test_size * len(class_groups))))
        )
        test_groups.extend(rng.choice(class_groups, size=n_test, replace=False))
    test_mask = np.isin(groups, test_groups)
    return np.flatnonzero(~test_mask), np.flatnonzero(test_mask)


def group_kfold(
    groups: ArrayLike,
    n_splits: int = 5,
    stratify: ArrayLike | None = None,
    random_state: int | None = None,
) -> Iterator[tuple[NDArray[np.intp], NDArray[np.intp]]]:
    """Yield ``(train_idx, test_idx)`` for K folds over whole groups.

    Groups are shuffled (within each class when ``stratify`` is given) and
    dealt round-robin into ``n_splits`` folds, so every group is used as test
    data exactly once.
    """
    groups = np.asarray(groups)
    by_class = _groups_by_class(groups, stratify)
    smallest = min(len(g) for g in by_class.values())
    if not 2 <= n_splits <= smallest:
        raise ValueError(
            f"n_splits must be between 2 and the number of groups per class "
            f"({smallest})."
        )
    rng = check_random_state(random_state)
    folds: list[list] = [[] for _ in range(n_splits)]
    for class_groups in by_class.values():
        for i, g in enumerate(rng.permutation(class_groups)):
            folds[i % n_splits].append(g)
    for fold in folds:
        test_mask = np.isin(groups, fold)
        yield np.flatnonzero(~test_mask), np.flatnonzero(test_mask)

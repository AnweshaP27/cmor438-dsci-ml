import numpy as np
import pytest

from dsci_ml.model_selection import (
    group_kfold,
    group_train_test_split,
    train_test_split,
)
from dsci_ml.preprocessing import StandardScaler


def test_standard_scaler_hand_example():
    X = np.array([[1.0, 10.0], [3.0, 10.0]])
    Z = StandardScaler().fit_transform(X)
    # Column 0: mean 2, std 1. Column 1 is constant, so its scale stays 1.
    np.testing.assert_allclose(Z, [[-1.0, 0.0], [1.0, 0.0]])


def test_standard_scaler_inverse_roundtrip(rng):
    X = rng.normal(5, 3, size=(50, 4))
    scaler = StandardScaler().fit(X)
    np.testing.assert_allclose(scaler.inverse_transform(scaler.transform(X)), X)


def test_standard_scaler_uses_training_statistics_only(rng):
    train, test = rng.normal(size=(30, 2)), rng.normal(10, 1, size=(5, 2))
    scaler = StandardScaler().fit(train)
    np.testing.assert_allclose(scaler.mean_, train.mean(axis=0))
    assert scaler.transform(test).mean() > 5  # test shift is preserved, not removed


def test_train_test_split_sizes_and_disjointness():
    X = np.arange(100).reshape(50, 2)
    y = np.arange(50)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=0)
    assert len(y_te) == 10 and len(y_tr) == 40
    assert set(y_tr).isdisjoint(y_te)


def test_train_test_split_stratified_keeps_proportions():
    y = np.array([0] * 80 + [1] * 20)
    _, y_te = train_test_split(y, test_size=0.25, stratify=y, random_state=1)
    assert np.sum(y_te == 1) == 5 and np.sum(y_te == 0) == 20


def test_train_test_split_deterministic():
    a = train_test_split(np.arange(30), random_state=3)
    b = train_test_split(np.arange(30), random_state=3)
    np.testing.assert_array_equal(a[1], b[1])


@pytest.mark.parametrize("size", [0, 1, 1.5, -0.1])
def test_train_test_split_rejects_bad_size(size):
    with pytest.raises(ValueError):
        train_test_split(np.arange(10), test_size=size)


def test_group_split_never_shares_groups():
    groups = np.repeat(["d01", "d02", "d03", "d04", "d05"], 7)
    tr, te = group_train_test_split(groups, test_size=0.4, random_state=0)
    assert set(groups[tr]).isdisjoint(groups[te])
    assert len(tr) + len(te) == len(groups)
    assert len(set(groups[te])) == 2


def test_group_split_needs_two_groups():
    with pytest.raises(ValueError):
        group_train_test_split(["a", "a", "a"])


def test_group_kfold_covers_each_group_once():
    groups = np.repeat(np.arange(6), 3)
    seen = []
    for tr, te in group_kfold(groups, n_splits=3, random_state=0):
        assert set(groups[tr]).isdisjoint(groups[te])
        seen.extend(np.unique(groups[te]))
    assert sorted(seen) == list(range(6))


def test_stratified_group_split_keeps_every_class():
    groups = np.repeat([f"d{i}" for i in range(6)], 4)
    genre = np.repeat(["pop", "pop", "pop", "jazz", "jazz", "jazz"], 4)
    tr, te = group_train_test_split(
        groups, test_size=0.34, stratify=genre, random_state=0
    )
    assert set(genre[te]) == set(genre[tr]) == {"pop", "jazz"}
    assert set(groups[tr]).isdisjoint(groups[te])
    assert len(set(groups[te])) == 2  # one dancer per genre


def test_stratified_group_split_rejects_mixed_groups():
    with pytest.raises(ValueError, match="single class"):
        group_train_test_split(["a", "a", "b", "b"], stratify=[0, 1, 0, 0])


def test_stratified_group_kfold_one_group_per_class_per_fold():
    groups = np.repeat(np.arange(6), 2)
    labels = np.repeat([0, 0, 0, 1, 1, 1], 2)
    for tr, te in group_kfold(groups, n_splits=3, stratify=labels, random_state=0):
        assert sorted(set(labels[te])) == [0, 1]
        assert len(np.unique(groups[te])) == 2

import numpy as np
import pytest
from sklearn import metrics as skm

from dsci_ml import metrics as m


def test_regression_metrics_hand_example():
    y, yhat = np.array([1.0, 2.0, 3.0]), np.array([1.0, 2.0, 5.0])
    assert m.mean_squared_error(y, yhat) == pytest.approx(4 / 3)
    assert m.root_mean_squared_error(y, yhat) == pytest.approx(np.sqrt(4 / 3))
    assert m.mean_absolute_error(y, yhat) == pytest.approx(2 / 3)
    assert m.r2_score(y, yhat) == pytest.approx(1 - 4 / 2)
    assert m.r2_score(y, y) == 1.0


def test_classification_metrics_match_sklearn(rng):
    y = rng.integers(0, 2, 200)
    yhat = np.where(rng.random(200) < 0.8, y, 1 - y)
    assert m.accuracy_score(y, yhat) == pytest.approx(skm.accuracy_score(y, yhat))
    assert m.precision_score(y, yhat) == pytest.approx(skm.precision_score(y, yhat))
    assert m.recall_score(y, yhat) == pytest.approx(skm.recall_score(y, yhat))
    assert m.f1_score(y, yhat) == pytest.approx(skm.f1_score(y, yhat))
    assert m.balanced_accuracy_score(y, yhat) == pytest.approx(
        skm.balanced_accuracy_score(y, yhat)
    )
    np.testing.assert_array_equal(
        m.confusion_matrix(y, yhat), skm.confusion_matrix(y, yhat)
    )


def test_macro_f1_matches_sklearn(rng):
    y = rng.integers(0, 4, 300)
    yhat = np.where(rng.random(300) < 0.6, y, rng.integers(0, 4, 300))
    assert m.f1_score(y, yhat, average="macro") == pytest.approx(
        skm.f1_score(y, yhat, average="macro")
    )


def test_log_loss_and_auc_match_sklearn(rng):
    y = rng.integers(0, 2, 150)
    p = np.clip(0.3 * y + 0.7 * rng.random(150), 0.01, 0.99)
    assert m.log_loss(y, p) == pytest.approx(skm.log_loss(y, p))
    scores = np.round(p, 1)  # introduces ties
    assert m.roc_auc_score(y, scores) == pytest.approx(skm.roc_auc_score(y, scores))


def test_auc_perfect_and_reversed():
    y = np.array([0, 0, 1, 1])
    assert m.roc_auc_score(y, [0.1, 0.2, 0.8, 0.9]) == 1.0
    assert m.roc_auc_score(y, [0.9, 0.8, 0.2, 0.1]) == 0.0


def test_clustering_metrics_match_sklearn(rng):
    X = np.vstack([rng.normal(0, 1, (30, 2)), rng.normal(5, 1, (30, 2))])
    labels = np.repeat([0, 1], 30)
    assert m.silhouette_score(X, labels) == pytest.approx(
        skm.silhouette_score(X, labels)
    )
    other = rng.integers(0, 3, 60)
    assert m.adjusted_rand_score(labels, other) == pytest.approx(
        skm.adjusted_rand_score(labels, other)
    )
    assert m.adjusted_rand_score([0, 0, 1, 1], [5, 5, 9, 9]) == 1.0


def test_bootstrap_ci_contains_estimate(rng):
    y = rng.integers(0, 2, 100)
    est, lo, hi = m.bootstrap_ci(m.accuracy_score, y, y, n_boot=200, random_state=0)
    assert est == lo == hi == 1.0
    yhat = rng.integers(0, 2, 100)
    est, lo, hi = m.bootstrap_ci(m.accuracy_score, y, yhat, n_boot=200, random_state=0)
    assert lo <= est <= hi and hi - lo > 0


def test_length_mismatch_raises():
    with pytest.raises(ValueError):
        m.accuracy_score([1, 2], [1])

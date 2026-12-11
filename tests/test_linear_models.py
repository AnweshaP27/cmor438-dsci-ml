import inspect

import numpy as np
import pytest
from sklearn import linear_model as sk

from dsci_ml.linear_models import LinearRegression, LogisticRegression, sigmoid


def test_linear_regression_exact_line():
    # y = 1 + 2x exactly; least squares must recover it.
    X = np.array([[0.0], [1.0], [2.0], [3.0]])
    model = LinearRegression().fit(X, 1 + 2 * X.ravel())
    assert model.intercept_ == pytest.approx(1.0)
    np.testing.assert_allclose(model.coef_, [2.0])
    assert model.score(X, 1 + 2 * X.ravel()) == pytest.approx(1.0)


def test_linear_regression_matches_sklearn(regression_data):
    X, y = regression_data
    ours = LinearRegression().fit(X, y)
    ref = sk.LinearRegression().fit(X, y)
    np.testing.assert_allclose(ours.coef_, ref.coef_, atol=1e-10)
    assert ours.intercept_ == pytest.approx(ref.intercept_)


def test_ridge_matches_sklearn(regression_data):
    X, y = regression_data
    ours = LinearRegression(alpha=5.0).fit(X, y)
    ref = sk.Ridge(alpha=5.0).fit(X, y)
    np.testing.assert_allclose(ours.coef_, ref.coef_, atol=1e-10)


def test_ridge_shrinks_coefficients(regression_data):
    X, y = regression_data
    norms = [
        np.linalg.norm(LinearRegression(alpha=a).fit(X, y).coef_) for a in (0, 10, 1000)
    ]
    assert norms[0] > norms[1] > norms[2]


def test_gradient_descent_agrees_with_lstsq(regression_data):
    X, y = regression_data
    gd = LinearRegression(solver="gd", learning_rate=0.1, tol=1e-14).fit(X, y)
    exact = LinearRegression().fit(X, y)
    np.testing.assert_allclose(gd.coef_, exact.coef_, atol=1e-4)
    # The loss must never increase for a small enough step size.
    assert np.all(np.diff(gd.loss_history_) <= 1e-12)


def test_gradient_descent_divergence_is_reported(regression_data):
    X, y = regression_data
    with pytest.raises(FloatingPointError):
        LinearRegression(solver="gd", learning_rate=50.0, max_iter=500).fit(X * 100, y)


def test_linear_regression_invalid_params():
    X, y = np.zeros((5, 1)), np.zeros(5)
    with pytest.raises(ValueError):
        LinearRegression(alpha=-1).fit(X, y)
    with pytest.raises(ValueError):
        LinearRegression(solver="newton").fit(X, y)


def test_sigmoid_values_and_stability():
    assert sigmoid(0.0) == pytest.approx(0.5)
    np.testing.assert_allclose(sigmoid([-1000.0, 1000.0]), [0.0, 1.0])
    assert sigmoid(2.0) + sigmoid(-2.0) == pytest.approx(1.0)


def _sklearn_logistic(alpha_ours: float, n: int):
    """sklearn's logistic objective is sum-loss based; convert the penalty."""
    params = inspect.signature(sk.LogisticRegression).parameters
    if "alpha" in params:  # scikit-learn >= 1.10
        return sk.LogisticRegression(alpha=alpha_ours * n, tol=1e-10, max_iter=10_000)
    return sk.LogisticRegression(C=1 / (alpha_ours * n), tol=1e-10, max_iter=10_000)


def test_logistic_matches_sklearn(binary_data):
    X, y = binary_data
    ours = LogisticRegression(alpha=0.05, learning_rate=0.5, tol=1e-10).fit(X, y)
    ref = _sklearn_logistic(0.05, len(y)).fit(X, y)
    np.testing.assert_allclose(ours.coef_, ref.coef_.ravel(), atol=1e-5)
    assert ours.intercept_ == pytest.approx(ref.intercept_[0], abs=1e-5)
    np.testing.assert_allclose(ours.predict_proba(X), ref.predict_proba(X), atol=1e-5)


def test_logistic_output_contract(binary_data):
    X, y = binary_data
    model = LogisticRegression().fit(X, y)
    proba = model.predict_proba(X)
    assert proba.shape == (len(y), 2)
    np.testing.assert_allclose(proba.sum(axis=1), 1.0)
    assert set(model.predict(X)) <= set(model.classes_)
    assert model.score(X, y) > 0.85


def test_logistic_balanced_weights_raise_minority_recall(rng):
    X = np.vstack([rng.normal(0, 1, (190, 2)), rng.normal(1.2, 1, (10, 2))])
    y = np.array([0] * 190 + [1] * 10)
    plain = LogisticRegression().fit(X, y).predict(X)
    balanced = LogisticRegression(class_weight="balanced").fit(X, y).predict(X)
    assert np.mean(balanced[y == 1] == 1) > np.mean(plain[y == 1] == 1)


def test_logistic_rejects_multiclass(multiclass_data):
    with pytest.raises(ValueError, match="binary"):
        LogisticRegression().fit(*multiclass_data)


def test_logistic_threshold_validation(binary_data):
    model = LogisticRegression().fit(*binary_data)
    with pytest.raises(ValueError):
        model.predict(binary_data[0], threshold=1.5)

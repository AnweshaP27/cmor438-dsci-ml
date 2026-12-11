"""Checks every estimator in the package satisfies the same basic contract."""

import numpy as np
import pytest

from dsci_ml import NotFittedError
from dsci_ml.clustering import KMeans
from dsci_ml.decomposition import PCA
from dsci_ml.ensembles import (
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from dsci_ml.linear_models import LinearRegression, LogisticRegression
from dsci_ml.neighbors import KNeighborsClassifier, KNeighborsRegressor
from dsci_ml.neural_networks import MLPClassifier
from dsci_ml.preprocessing import StandardScaler
from dsci_ml.trees import DecisionTreeClassifier, DecisionTreeRegressor

SUPERVISED = [
    (LinearRegression, {}, "reg"),
    (LogisticRegression, {}, "bin"),
    (MLPClassifier, {"max_epochs": 5, "random_state": 0}, "clf"),
    (KNeighborsClassifier, {}, "clf"),
    (KNeighborsRegressor, {}, "reg"),
    (DecisionTreeClassifier, {"random_state": 0}, "clf"),
    (DecisionTreeRegressor, {"random_state": 0}, "reg"),
    (RandomForestClassifier, {"n_estimators": 5, "random_state": 0}, "clf"),
    (RandomForestRegressor, {"n_estimators": 5, "random_state": 0}, "reg"),
    (GradientBoostingClassifier, {"n_estimators": 5, "random_state": 0}, "clf"),
    (GradientBoostingRegressor, {"n_estimators": 5, "random_state": 0}, "reg"),
]
UNSUPERVISED = [
    (PCA, {"n_components": 2}),
    (KMeans, {"n_clusters": 3, "random_state": 0}),
    (StandardScaler, {}),
]


def _data(kind):
    rng = np.random.default_rng(42)
    X = rng.normal(size=(60, 4))
    if kind == "reg":
        return X, X[:, 0] - 2 * X[:, 1] + rng.normal(scale=0.1, size=60)
    if kind == "bin":
        return X, (X[:, 0] > 0).astype(int)
    return X, np.digitize(X[:, 0], [-0.5, 0.5])


def _apply(model):
    for name in ("predict", "transform"):
        if hasattr(model, name):
            return getattr(model, name)
    raise AssertionError


@pytest.mark.parametrize("cls, kwargs, kind", SUPERVISED)
def test_supervised_contract(cls, kwargs, kind):
    X, y = _data(kind)
    with pytest.raises(NotFittedError):
        cls(**kwargs).predict(X)
    model = cls(**kwargs)
    assert model.fit(X, y) is model
    assert model.n_features_in_ == 4
    pred = model.predict(X)
    assert pred.shape == (60,)
    with pytest.raises(ValueError, match="features"):
        model.predict(X[:, :3])
    with pytest.raises(ValueError):
        model.fit(np.where(X > 2, np.nan, X), y)
    with pytest.raises(ValueError):
        model.fit(X, y[:-1])
    np.testing.assert_array_equal(cls(**kwargs).fit(X, y).predict(X), pred)
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X)
        assert proba.shape == (60, len(model.classes_))
        np.testing.assert_allclose(proba.sum(axis=1), 1.0)


@pytest.mark.parametrize("cls, kwargs", UNSUPERVISED)
def test_unsupervised_contract(cls, kwargs):
    X, _ = _data("reg")
    with pytest.raises(NotFittedError):
        _apply(cls(**kwargs))(X)
    model = cls(**kwargs)
    assert model.fit(X) is model
    out = _apply(model)(X)
    assert out.shape[0] == 60
    with pytest.raises(ValueError):
        _apply(model)(X[:, :2])
    np.testing.assert_array_equal(_apply(cls(**kwargs).fit(X))(X), out)

import numpy as np
import pytest
from sklearn import ensemble as sk

from dsci_ml.ensembles import (
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from dsci_ml.trees import DecisionTreeRegressor


def test_forest_beats_single_tree_on_noisy_data(rng):
    X = rng.uniform(-3, 3, size=(400, 2))
    y = np.sin(X[:, 0]) + rng.normal(scale=0.5, size=400)
    Xte = rng.uniform(-3, 3, size=(400, 2))
    yte = np.sin(Xte[:, 0])
    tree = DecisionTreeRegressor(random_state=0).fit(X, y)
    forest = RandomForestRegressor(n_estimators=50, random_state=0).fit(X, y)
    assert forest.score(Xte, yte) > tree.score(Xte, yte)


def test_forest_classifier_contract_and_oob(multiclass_data):
    X, y = multiclass_data
    rf = RandomForestClassifier(n_estimators=30, oob_score=True, random_state=0).fit(
        X, y
    )
    proba = rf.predict_proba(X)
    assert proba.shape == (len(y), 3)
    np.testing.assert_allclose(proba.sum(axis=1), 1.0)
    assert len(rf.estimators_) == 30
    assert 0.9 < rf.oob_score_ <= 1.0
    assert rf.feature_importances_.sum() == pytest.approx(1.0)


def test_forest_is_deterministic(multiclass_data):
    X, y = multiclass_data
    a = (
        RandomForestClassifier(n_estimators=10, random_state=5)
        .fit(X, y)
        .predict_proba(X)
    )
    b = (
        RandomForestClassifier(n_estimators=10, random_state=5)
        .fit(X, y)
        .predict_proba(X)
    )
    np.testing.assert_array_equal(a, b)


def test_forest_regressor_oob(regression_data):
    X, y = regression_data
    rf = RandomForestRegressor(n_estimators=40, oob_score=True, random_state=0).fit(
        X, y
    )
    assert rf.oob_score_ > 0.8


def test_oob_requires_bootstrap(multiclass_data):
    with pytest.raises(ValueError):
        RandomForestClassifier(bootstrap=False, oob_score=True).fit(*multiclass_data)


def test_gb_regressor_matches_sklearn(regression_data):
    X, y = regression_data
    ours = GradientBoostingRegressor(n_estimators=30, max_depth=2).fit(X, y)
    ref = sk.GradientBoostingRegressor(n_estimators=30, max_depth=2, random_state=0)
    np.testing.assert_allclose(ours.predict(X), ref.fit(X, y).predict(X), atol=1e-8)


def test_gb_regressor_single_round_is_shrunk_tree():
    X = np.array([[0.0], [1.0], [2.0], [3.0]])
    y = np.array([0.0, 0.0, 4.0, 4.0])
    gb = GradientBoostingRegressor(n_estimators=1, learning_rate=0.5, max_depth=1)
    # F0 = 2; residuals -2, -2, 2, 2; one stump fits them exactly; F1 = 2 + 0.5 r
    np.testing.assert_allclose(gb.fit(X, y).predict(X), [1.0, 1.0, 3.0, 3.0])


def test_gb_classifier_matches_sklearn(multiclass_data, rng):
    X, y = multiclass_data
    X = X + rng.normal(scale=1.5, size=X.shape)  # make it harder
    ours = GradientBoostingClassifier(n_estimators=20, max_depth=2).fit(X, y)
    ref = sk.GradientBoostingClassifier(n_estimators=20, max_depth=2, random_state=0)
    np.testing.assert_allclose(
        ours.predict_proba(X), ref.fit(X, y).predict_proba(X), atol=1e-6
    )


def test_gb_training_loss_decreases(multiclass_data):
    gb = GradientBoostingClassifier(n_estimators=25).fit(*multiclass_data)
    assert np.all(np.diff(gb.train_score_) <= 1e-12)


def test_gb_staged_predictions_end_at_final(binary_data):
    X, y = binary_data
    gb = GradientBoostingClassifier(n_estimators=10, random_state=0).fit(X, y)
    stages = list(gb.staged_predict_proba(X))
    assert len(stages) == 10
    np.testing.assert_allclose(stages[-1], gb.predict_proba(X))


def test_gb_invalid_params(binary_data):
    with pytest.raises(ValueError):
        GradientBoostingClassifier(subsample=0).fit(*binary_data)
    with pytest.raises(ValueError):
        GradientBoostingClassifier(learning_rate=-0.1).fit(*binary_data)

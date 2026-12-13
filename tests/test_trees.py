import numpy as np
import pytest
from sklearn import tree as sk
from sklearn.datasets import load_iris

from dsci_ml.trees import DecisionTreeClassifier, DecisionTreeRegressor
from dsci_ml.trees._cart import _entropy, _gini


def test_impurity_hand_values():
    assert _gini(np.array([5.0, 5.0]), np.array(10.0)) == pytest.approx(0.5)
    assert _gini(np.array([10.0, 0.0]), np.array(10.0)) == pytest.approx(0.0)
    assert _entropy(np.array([5.0, 5.0]), np.array(10.0)) == pytest.approx(1.0)
    assert _entropy(np.array([4.0, 0.0]), np.array(4.0)) == pytest.approx(0.0)


def test_stump_finds_midpoint_threshold():
    X = np.array([[1.0], [2.0], [3.0], [10.0], [11.0], [12.0]])
    y = [0, 0, 0, 1, 1, 1]
    tree = DecisionTreeClassifier(max_depth=1).fit(X, y)
    assert tree.tree_.threshold[0] == pytest.approx(6.5)
    assert tree.get_n_leaves() == 2


def test_regression_stump_leaf_means():
    X = np.array([[0.0], [1.0], [2.0], [3.0]])
    y = np.array([1.0, 1.0, 5.0, 5.0])
    tree = DecisionTreeRegressor(max_depth=1).fit(X, y)
    np.testing.assert_allclose(tree.predict(X), y)


def test_xor_needs_depth_two():
    X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
    y = [0, 1, 1, 0]
    tree = DecisionTreeClassifier(random_state=0).fit(X, y)
    assert tree.score(X, y) == 1.0 and tree.get_depth() == 2


@pytest.mark.parametrize("criterion", ["gini", "entropy"])
def test_classifier_matches_sklearn_predictions(criterion):
    X, y = load_iris(return_X_y=True)
    ours = DecisionTreeClassifier(criterion=criterion, max_depth=3).fit(X, y)
    ref = sk.DecisionTreeClassifier(criterion=criterion, max_depth=3, random_state=0)
    np.testing.assert_allclose(ours.predict_proba(X), ref.fit(X, y).predict_proba(X))


def test_regressor_matches_sklearn(regression_data):
    X, y = regression_data
    ours = DecisionTreeRegressor(max_depth=4, min_samples_leaf=3).fit(X, y)
    ref = sk.DecisionTreeRegressor(max_depth=4, min_samples_leaf=3, random_state=0)
    np.testing.assert_allclose(ours.predict(X), ref.fit(X, y).predict(X), atol=1e-10)


def test_hyperparameters_are_respected(regression_data):
    X, y = regression_data
    tree = DecisionTreeRegressor(max_depth=3, min_samples_leaf=10).fit(X, y)
    assert tree.get_depth() <= 3
    leaves = tree.tree_.left == -1
    assert tree.tree_.n_node_samples[leaves].min() >= 10


def test_unlimited_tree_memorizes_training_data(multiclass_data):
    X, y = multiclass_data
    assert DecisionTreeClassifier().fit(X, y).score(X, y) == 1.0


def test_feature_importances_point_to_signal(rng):
    X = rng.normal(size=(300, 3))
    y = (X[:, 1] > 0).astype(int)  # only feature 1 matters
    imp = DecisionTreeClassifier(max_depth=2).fit(X, y).feature_importances_
    assert imp.sum() == pytest.approx(1.0)
    assert np.argmax(imp) == 1


def test_export_text_mentions_feature_names():
    X = np.array([[1.0], [2.0], [10.0], [11.0]])
    text = DecisionTreeClassifier().fit(X, ["a", "a", "b", "b"]).export_text(["speed"])
    assert "speed <=" in text and "class: b" in text


@pytest.mark.parametrize(
    "kwargs",
    [
        {"max_depth": 0},
        {"min_samples_split": 1},
        {"min_samples_leaf": 0},
        {"max_features": 10},
        {"max_features": "half"},
        {"criterion": "mse"},
    ],
)
def test_invalid_hyperparameters(multiclass_data, kwargs):
    with pytest.raises(ValueError):
        DecisionTreeClassifier(**kwargs).fit(*multiclass_data)


@pytest.mark.parametrize("alpha", [0.005, 0.02, 0.1])
def test_ccp_pruning_matches_sklearn(alpha):
    X, y = load_iris(return_X_y=True)
    ours = DecisionTreeClassifier(ccp_alpha=alpha).fit(X, y)
    ref = sk.DecisionTreeClassifier(ccp_alpha=alpha, random_state=0).fit(X, y)
    assert ours.get_n_leaves() == ref.get_n_leaves()
    np.testing.assert_allclose(ours.predict_proba(X), ref.predict_proba(X))


def test_pruning_shrinks_tree_and_keeps_it_consistent(regression_data):
    X, y = regression_data
    full = DecisionTreeRegressor(random_state=0).fit(X, y)
    pruned = DecisionTreeRegressor(ccp_alpha=0.05, random_state=0).fit(X, y)
    assert 1 < pruned.get_n_leaves() < full.get_n_leaves()
    t = pruned.tree_
    assert t.node_count == 2 * pruned.get_n_leaves() - 1  # no orphaned nodes
    assert pruned.feature_importances_.sum() == pytest.approx(1.0)
    # A huge alpha collapses everything into the root.
    stump = DecisionTreeRegressor(ccp_alpha=1e9).fit(X, y)
    assert stump.get_n_leaves() == 1
    np.testing.assert_allclose(stump.predict(X), y.mean())


def test_negative_ccp_alpha_rejected():
    with pytest.raises(ValueError):
        DecisionTreeClassifier(ccp_alpha=-0.1).fit([[0.0], [1.0]], [0, 1])

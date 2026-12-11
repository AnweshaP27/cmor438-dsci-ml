import numpy as np
import pytest
from sklearn import neighbors as sk

from dsci_ml.neighbors import KNeighborsClassifier, KNeighborsRegressor


def test_one_nearest_neighbor_hand_example():
    X = np.array([[0.0], [10.0]])
    model = KNeighborsClassifier(n_neighbors=1).fit(X, ["low", "high"])
    np.testing.assert_array_equal(model.predict([[1.0], [9.0]]), ["low", "high"])


def test_regressor_average_hand_example():
    X = np.array([[0.0], [1.0], [2.0], [10.0]])
    y = np.array([1.0, 2.0, 3.0, 100.0])
    pred = KNeighborsRegressor(n_neighbors=3).fit(X, y).predict([[1.0]])
    assert pred[0] == pytest.approx(2.0)


@pytest.mark.parametrize("weights", ["uniform", "distance"])
def test_classifier_matches_sklearn(multiclass_data, rng, weights):
    X, y = multiclass_data
    Xq = rng.normal(3, 3, size=(40, 2))
    ours = KNeighborsClassifier(7, weights=weights).fit(X, y)
    ref = sk.KNeighborsClassifier(7, weights=weights).fit(X, y)
    np.testing.assert_allclose(ours.predict_proba(Xq), ref.predict_proba(Xq))


@pytest.mark.parametrize("weights", ["uniform", "distance"])
def test_regressor_matches_sklearn(regression_data, weights):
    X, y = regression_data
    ours = KNeighborsRegressor(5, weights=weights).fit(X[:150], y[:150])
    ref = sk.KNeighborsRegressor(5, weights=weights).fit(X[:150], y[:150])
    np.testing.assert_allclose(ours.predict(X[150:]), ref.predict(X[150:]))


def test_distance_weights_exact_match_takes_all_weight():
    X = np.array([[0.0], [1.0], [2.0]])
    model = KNeighborsRegressor(3, weights="distance").fit(X, [5.0, 7.0, 9.0])
    assert model.predict([[1.0]])[0] == pytest.approx(7.0)


def test_kneighbors_shapes(multiclass_data):
    X, y = multiclass_data
    dist, idx = KNeighborsClassifier(4).fit(X, y).kneighbors(X[:10])
    assert dist.shape == idx.shape == (10, 4)
    assert np.all(np.diff(dist, axis=1) >= 0)
    np.testing.assert_allclose(
        dist[:, 0], 0.0, atol=1e-6
    )  # each point is its own neighbor


def test_invalid_k(multiclass_data):
    X, y = multiclass_data
    with pytest.raises(ValueError):
        KNeighborsClassifier(n_neighbors=0).fit(X, y)
    with pytest.raises(ValueError):
        KNeighborsClassifier(n_neighbors=len(y) + 1).fit(X, y)
    with pytest.raises(ValueError):
        KNeighborsClassifier(weights="gaussian").fit(X, y)

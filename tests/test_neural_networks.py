import numpy as np
import pytest

from dsci_ml.neural_networks import MLPClassifier, softmax


def test_softmax_rows_sum_to_one_and_are_stable():
    Z = np.array([[1000.0, 1000.0], [0.0, np.log(3.0)]])
    P = softmax(Z)
    np.testing.assert_allclose(P.sum(axis=1), 1.0)
    np.testing.assert_allclose(P, [[0.5, 0.5], [0.25, 0.75]])


@pytest.mark.parametrize("activation", ["relu", "tanh", "sigmoid"])
def test_backprop_matches_finite_differences(multiclass_data, activation):
    """Analytic gradients from backpropagation must equal numerical ones."""
    X, y = multiclass_data
    X = X[::10] / 6
    net = MLPClassifier(
        hidden_layer_sizes=(5, 4),
        activation=activation,
        alpha=0.01,
        max_epochs=1,
        random_state=0,
    ).fit(X, y[::10])
    Y = np.eye(3)[y[::10]]
    _, gW, gb = net._loss_and_grads(X, Y)
    eps = 1e-6
    for params, grads in ((net.coefs_, gW), (net.intercepts_, gb)):
        for P, G in zip(params, grads, strict=True):
            for idx in [(0,) * P.ndim, tuple(s - 1 for s in P.shape)]:
                old = P[idx]
                P[idx] = old + eps
                up, _, _ = net._loss_and_grads(X, Y)
                P[idx] = old - eps
                down, _, _ = net._loss_and_grads(X, Y)
                P[idx] = old
                assert G[idx] == pytest.approx(
                    (up - down) / (2 * eps), rel=1e-4, abs=1e-7
                )


def test_mlp_learns_separable_classes(multiclass_data):
    X, y = multiclass_data
    net = MLPClassifier(hidden_layer_sizes=(16,), learning_rate=0.01, random_state=0)
    net.fit(X, y)
    assert net.score(X, y) > 0.97
    assert net.loss_curve_[-1] < net.loss_curve_[0]


def test_mlp_solves_xor():
    """XOR is not linearly separable; a hidden layer is required."""
    X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]] * 25, dtype=float)
    y = np.array([0, 1, 1, 0] * 25)
    net = MLPClassifier(
        hidden_layer_sizes=(8,),
        activation="tanh",
        learning_rate=0.05,
        max_epochs=500,
        random_state=1,
    ).fit(X, y)
    assert net.score(X, y) == 1.0


def test_mlp_shapes_and_determinism(multiclass_data):
    X, y = multiclass_data
    a = MLPClassifier(hidden_layer_sizes=(6, 3), max_epochs=20, random_state=3).fit(
        X, y
    )
    b = MLPClassifier(hidden_layer_sizes=(6, 3), max_epochs=20, random_state=3).fit(
        X, y
    )
    assert [W.shape for W in a.coefs_] == [(2, 6), (6, 3), (3, 3)]
    assert a.predict_proba(X).shape == (len(y), 3)
    np.testing.assert_array_equal(a.predict_proba(X), b.predict_proba(X))


def test_mlp_invalid_params(multiclass_data):
    X, y = multiclass_data
    with pytest.raises(ValueError):
        MLPClassifier(activation="sign").fit(X, y)
    with pytest.raises(ValueError):
        MLPClassifier(hidden_layer_sizes=()).fit(X, y)
    with pytest.raises(ValueError):
        MLPClassifier().fit(X, np.zeros(len(y)))


def test_sigmoid_is_stable_for_large_inputs():
    from dsci_ml.neural_networks._mlp import _sigmoid, _sigmoid_prime

    z = np.array([-1000.0, -2.0, 0.0, 2.0, 1000.0])
    with np.errstate(over="raise"):
        s = _sigmoid(z)
    expected = [0.0, 1 / (1 + np.exp(2.0)), 0.5, 1 / (1 + np.exp(-2.0)), 1.0]
    np.testing.assert_allclose(s, expected, atol=1e-12)
    assert _sigmoid_prime(np.array([0.0]))[0] == pytest.approx(0.25)


def test_sigmoid_network_learns(multiclass_data):
    X, y = multiclass_data
    net = MLPClassifier(activation="sigmoid", learning_rate=0.01, random_state=0)
    assert net.fit(X, y).score(X, y) > 0.9

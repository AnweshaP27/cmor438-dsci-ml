import numpy as np
import pytest

from dsci_ml import NotFittedError
from dsci_ml.base import check_array, check_random_state, check_X_y
from dsci_ml.linear_models import LinearRegression


def test_check_array_converts_lists_to_float():
    out = check_array([[1, 2], [3, 4]])
    assert out.dtype == np.float64 and out.shape == (2, 2)


@pytest.mark.parametrize(
    "bad, err",
    [
        ([1.0, 2.0], ValueError),  # 1-D
        (np.zeros((2, 2, 2)), ValueError),  # 3-D
        (np.zeros((0, 3)), ValueError),  # no samples
        ([[1.0, np.nan]], ValueError),
        ([[1.0, np.inf]], ValueError),
        ([["a", "b"]], TypeError),
    ],
)
def test_check_array_rejects_bad_input(bad, err):
    with pytest.raises(err):
        check_array(bad)


def test_check_X_y_length_mismatch():
    with pytest.raises(ValueError, match="inconsistent lengths"):
        check_X_y(np.zeros((3, 2)), [1, 2])


def test_check_X_y_ravels_column_vector():
    _, y = check_X_y(np.zeros((3, 2)), np.ones((3, 1)))
    assert y.shape == (3,)


def test_check_random_state_reproducible():
    a = check_random_state(7).normal(size=5)
    b = check_random_state(7).normal(size=5)
    np.testing.assert_array_equal(a, b)
    gen = np.random.default_rng(1)
    assert check_random_state(gen) is gen
    with pytest.raises(TypeError):
        check_random_state("seed")


def test_get_params_and_repr():
    model = LinearRegression(alpha=2.0)
    assert model.get_params()["alpha"] == 2.0
    assert "alpha=2.0" in repr(model)


def test_not_fitted_error_is_value_error():
    with pytest.raises(NotFittedError, match="not fitted"):
        LinearRegression().predict([[1.0]])
    assert issubclass(NotFittedError, ValueError)

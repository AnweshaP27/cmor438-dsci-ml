import numpy as np
import pytest

from dsci_ml import NotFittedError
from dsci_ml.base import BaseModel, check_array, check_random_state, check_X_y


class _Toy(BaseModel):
    """Smallest possible model, used to test the base class on its own."""

    def __init__(self, alpha: float = 1.0) -> None:
        self.alpha = alpha

    def fit(self, X):
        self.mean_ = check_array(X).mean(axis=0)
        self.n_features_in_ = len(self.mean_)
        return self

    def predict(self, X):
        self._check_is_fitted("mean_")
        X = self._validate_predict_X(X)
        return np.full(len(X), self.mean_.sum())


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
    model = _Toy(alpha=2.0)
    assert model.get_params() == {"alpha": 2.0}
    assert repr(model) == "_Toy(alpha=2.0)"


def test_not_fitted_error_is_value_error():
    with pytest.raises(NotFittedError, match="not fitted"):
        _Toy().predict([[1.0]])
    assert issubclass(NotFittedError, ValueError)


def test_feature_count_is_checked_after_fit():
    model = _Toy().fit(np.ones((4, 3)))
    with pytest.raises(ValueError, match="3 features"):
        model.predict(np.ones((2, 2)))

"""Shared fixtures: small synthetic datasets with known structure."""

import numpy as np
import pytest


@pytest.fixture
def rng():
    return np.random.default_rng(0)


@pytest.fixture
def regression_data(rng):
    """y = 3 + 2 x0 - x1 + 0.5 x2 + small noise."""
    X = rng.normal(size=(200, 3))
    y = 3 + X @ np.array([2.0, -1.0, 0.5]) + rng.normal(scale=0.1, size=200)
    return X, y


@pytest.fixture
def binary_data(rng):
    """Two overlapping Gaussian blobs with string labels."""
    X = np.vstack([rng.normal(-1, 1, size=(100, 2)), rng.normal(1.5, 1, size=(100, 2))])
    y = np.array(["slow"] * 100 + ["fast"] * 100)
    return X, y


@pytest.fixture
def multiclass_data(rng):
    """Three well-separated blobs labelled 0, 1, 2."""
    centers = np.array([[0, 0], [6, 0], [0, 6]])
    X = np.vstack([rng.normal(c, 0.7, size=(60, 2)) for c in centers])
    y = np.repeat([0, 1, 2], 60)
    return X, y

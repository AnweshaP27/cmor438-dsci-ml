import numpy as np
import pytest
from sklearn import decomposition as sk

from dsci_ml.decomposition import PCA


def test_pca_on_a_line_has_one_component():
    # Points on the line y = x: all variance lies along (1, 1) / sqrt(2).
    t = np.linspace(-2, 2, 9)
    X = np.column_stack([t, t])
    pca = PCA().fit(X)
    np.testing.assert_allclose(pca.components_[0], [1 / np.sqrt(2)] * 2)
    np.testing.assert_allclose(pca.explained_variance_ratio_, [1.0, 0.0], atol=1e-12)


def test_pca_matches_sklearn(rng):
    X = rng.normal(size=(100, 5)) @ rng.normal(size=(5, 5))
    ours, ref = PCA(3).fit(X), sk.PCA(3).fit(X)
    np.testing.assert_allclose(ours.explained_variance_, ref.explained_variance_)
    # Components are unique up to sign.
    np.testing.assert_allclose(
        np.abs(ours.components_), np.abs(ref.components_), atol=1e-10
    )


def test_explained_variance_equals_covariance_eigenvalues(rng):
    X = rng.normal(size=(80, 4)) * [3, 2, 1, 0.5]
    eig = np.sort(np.linalg.eigvalsh(np.cov(X, rowvar=False)))[::-1]
    np.testing.assert_allclose(PCA().fit(X).explained_variance_, eig)


def test_components_are_orthonormal(rng):
    W = PCA().fit(rng.normal(size=(50, 6))).components_
    np.testing.assert_allclose(W @ W.T, np.eye(6), atol=1e-12)


def test_full_rank_inverse_transform_roundtrip(rng):
    X = rng.normal(size=(30, 4))
    pca = PCA().fit(X)
    np.testing.assert_allclose(pca.inverse_transform(pca.transform(X)), X)


def test_float_n_components_selects_by_variance(rng):
    X = rng.normal(size=(200, 4)) * [10, 5, 0.1, 0.1]
    pca = PCA(0.95).fit(X)
    assert pca.n_components_ == 2
    assert pca.explained_variance_ratio_.sum() >= 0.95


def test_sign_convention_is_deterministic(rng):
    X = rng.normal(size=(40, 3))
    W = PCA().fit(X).components_
    assert np.all(W[np.arange(3), np.argmax(np.abs(W), axis=1)] > 0)


@pytest.mark.parametrize("k", [0, 10, 1.5, "two"])
def test_invalid_n_components(rng, k):
    with pytest.raises((ValueError, TypeError)):
        PCA(k).fit(rng.normal(size=(20, 3)))

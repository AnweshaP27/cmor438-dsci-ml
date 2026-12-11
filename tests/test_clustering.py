import numpy as np
import pytest
from sklearn import cluster as sk
from sklearn.datasets import make_moons

from dsci_ml.clustering import DBSCAN, KMeans, k_distances
from dsci_ml.metrics import adjusted_rand_score


def test_kmeans_hand_example():
    X = np.array([[0.0, 0.0], [0.0, 1.0], [10.0, 0.0], [10.0, 1.0]])
    km = KMeans(n_clusters=2, random_state=0).fit(X)
    centers = km.cluster_centers_[np.argsort(km.cluster_centers_[:, 0])]
    np.testing.assert_allclose(centers, [[0.0, 0.5], [10.0, 0.5]])
    assert km.inertia_ == pytest.approx(1.0)  # four points, each 0.5 from center


def test_kmeans_matches_sklearn_inertia(multiclass_data):
    X, y = multiclass_data
    ours = KMeans(3, random_state=0).fit(X)
    ref = sk.KMeans(3, n_init=10, random_state=0).fit(X)
    assert ours.inertia_ == pytest.approx(ref.inertia_, rel=1e-6)
    assert adjusted_rand_score(y, ours.labels_) == 1.0


def test_kmeans_inertia_decreases_with_k(multiclass_data):
    X, _ = multiclass_data
    inertias = [KMeans(k, random_state=0).fit(X).inertia_ for k in (1, 2, 3, 4)]
    assert all(a >= b for a, b in zip(inertias, inertias[1:], strict=False))


def test_kmeans_predict_and_determinism(multiclass_data):
    X, _ = multiclass_data
    a = KMeans(3, random_state=4).fit(X)
    b = KMeans(3, random_state=4).fit(X)
    np.testing.assert_array_equal(a.labels_, b.labels_)
    np.testing.assert_array_equal(a.predict(X), a.labels_)


def test_kmeans_invalid(multiclass_data):
    X, _ = multiclass_data
    with pytest.raises(ValueError):
        KMeans(n_clusters=len(X) + 1).fit(X)
    with pytest.raises(ValueError):
        KMeans(init="farthest").fit(X)


def test_dbscan_hand_example():
    # Two tight groups of three plus one far-away point.
    X = np.array(
        [[0, 0], [0, 1], [1, 0], [10, 10], [10, 11], [11, 10], [50, 50]], float
    )
    labels = DBSCAN(eps=1.5, min_samples=3).fit_predict(X)
    np.testing.assert_array_equal(labels, [0, 0, 0, 1, 1, 1, -1])


def test_dbscan_finds_moons_and_matches_sklearn():
    X, y = make_moons(300, noise=0.05, random_state=0)
    ours = DBSCAN(eps=0.2, min_samples=5).fit(X)
    ref = sk.DBSCAN(eps=0.2, min_samples=5).fit(X)
    assert ours.n_clusters_ == 2
    assert adjusted_rand_score(ours.labels_, ref.labels_) == 1.0
    np.testing.assert_array_equal(ours.core_sample_indices_, ref.core_sample_indices_)
    # K-means cannot follow the curved shapes.
    km = KMeans(2, random_state=0).fit(X)
    assert adjusted_rand_score(y, ours.labels_) > adjusted_rand_score(y, km.labels_)


def test_dbscan_all_noise_when_eps_tiny(multiclass_data):
    X, _ = multiclass_data
    db = DBSCAN(eps=1e-9, min_samples=2).fit(X)
    assert db.n_clusters_ == 0 and np.all(db.labels_ == -1)


def test_k_distances_sorted_and_correct():
    X = np.array([[0.0], [1.0], [3.0]])
    # Nearest other point: 1, 1, 2.
    np.testing.assert_allclose(k_distances(X, 1), [1.0, 1.0, 2.0])
    with pytest.raises(ValueError):
        k_distances(X, 3)


def test_dbscan_invalid():
    with pytest.raises(ValueError):
        DBSCAN(eps=0).fit([[0.0], [1.0]])

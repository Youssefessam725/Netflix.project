import numpy as np
import pandas as pd
import pytest

from src.preprocessing import prepare_netflix_frame, build_feature_matrix
from src.clustering import valid_cluster_metrics, tune_kmeans, estimate_dbscan_eps


def sample_data():
    return pd.DataFrame({
        "show_id": [f"s{i}" for i in range(1, 7)],
        "type": ["Movie", "Movie", "TV Show", "Movie", "TV Show", "Movie"],
        "release_year": [2001, 2002, 2018, 2019, 2020, 2000],
        "rating": ["PG", "PG-13", "TV-MA", "PG-13", None, "PG"],
        "duration": ["90 min", "100 min", "2 Seasons", "110 min", "3 Seasons", "80 min"],
        "country": ["US, Canada", "US", "India", "UK", "India", "Canada"],
        "listed_in": ["Drama, Comedy", "Drama", "International TV", "Comedy", "International TV", "Drama"],
    })


def test_feature_matrix_is_finite_and_2d():
    clean, features, nums, cats, multi = prepare_netflix_frame(sample_data())
    X, _, names = build_feature_matrix(features, nums, cats, multi)
    assert X.ndim == 2 and X.shape[0] == len(clean) and X.shape[1] == len(names)
    assert np.isfinite(X).all()


def test_movie_minutes_and_tv_seasons_are_not_mixed():
    _, features, nums, _, _ = prepare_netflix_frame(sample_data())
    assert "movie_duration_minutes" in nums
    assert "tv_seasons" in nums
    assert features.loc[0, "movie_duration_minutes"] == 90
    assert pd.isna(features.loc[0, "tv_seasons"])
    assert features.loc[2, "tv_seasons"] == 2
    assert pd.isna(features.loc[2, "movie_duration_minutes"])


def test_kmeans_returns_valid_model():
    X = np.array([[0, 0], [0, 1], [10, 10], [10, 11], [20, 20], [20, 21]], dtype=float)
    rows, best_k, (model, labels) = tune_kmeans(X, range(2, 4), metric_sample_size=6)
    assert best_k in (2, 3)
    assert len(labels) == len(X)
    assert model.n_clusters == best_k
    assert rows


def test_metrics_handle_single_cluster():
    result = valid_cluster_metrics(np.array([[0, 0], [1, 1], [2, 2]]), np.array([0, 0, 0]))
    assert np.isnan(result["silhouette"])
    assert np.isnan(result["davies_bouldin"])


def test_metrics_reject_length_mismatch():
    with pytest.raises(ValueError):
        valid_cluster_metrics(np.zeros((3, 2)), np.array([0, 1]))


def test_preprocessing_rejects_empty_data():
    with pytest.raises(ValueError):
        prepare_netflix_frame(pd.DataFrame())


def test_dbscan_eps_is_positive_and_sorted():
    X = np.array([[0, 0], [0, 1], [10, 10], [10, 11]], dtype=float)
    eps, distances = estimate_dbscan_eps(X, min_samples=2)
    assert eps > 0
    assert np.all(np.diff(distances) >= 0)

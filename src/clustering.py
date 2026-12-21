"""Scalable clustering, reproducible model selection, and safe metrics."""
from __future__ import annotations

import numpy as np
from sklearn.cluster import DBSCAN, KMeans
from sklearn.metrics import silhouette_score, davies_bouldin_score
from sklearn.neighbors import NearestNeighbors


def valid_cluster_metrics(X, labels, ignore_noise=False, sample_size=2500, random_state=42):
    labels = np.asarray(labels)
    if len(labels) != len(X):
        raise ValueError("X and labels must have the same number of rows.")
    mask = labels != -1 if ignore_noise else np.ones(len(labels), dtype=bool)
    X_eval, y_eval = X[mask], labels[mask]
    unique = np.unique(y_eval)
    result = {"silhouette": np.nan, "davies_bouldin": np.nan,
              "evaluated_samples": int(mask.sum()), "clusters": int(len(unique))}
    if len(unique) < 2 or len(unique) >= len(y_eval):
        return result
    if len(y_eval) > sample_size:
        rng = np.random.default_rng(random_state)
        idx = rng.choice(len(y_eval), size=sample_size, replace=False)
        X_eval, y_eval = X_eval[idx], y_eval[idx]
        # A random sample can omit a small cluster; do not produce invalid scores.
        if len(np.unique(y_eval)) < 2 or len(np.unique(y_eval)) >= len(y_eval):
            return result
    result["silhouette"] = float(silhouette_score(X_eval, y_eval))
    result["davies_bouldin"] = float(davies_bouldin_score(X_eval, y_eval))
    result["metric_sample_size"] = int(len(y_eval))
    return result


def tune_kmeans(X, k_values=range(2, 9), random_state=42, metric_sample_size=2500):
    rows, models = [], {}
    for k in k_values:
        if k < 2 or k >= len(X):
            continue
        model = KMeans(n_clusters=int(k), random_state=random_state, n_init=20, algorithm="lloyd")
        labels = model.fit_predict(X)
        metrics = valid_cluster_metrics(X, labels, sample_size=metric_sample_size, random_state=random_state)
        rows.append({"k": int(k), "inertia": float(model.inertia_), **metrics})
        models[int(k)] = (model, labels)
    valid = [row for row in rows if np.isfinite(row["silhouette"]) and np.isfinite(row["davies_bouldin"])]
    if not valid:
        raise ValueError("No valid K-Means configuration produced evaluable clusters.")
    best_k = sorted(valid, key=lambda row: (-row["silhouette"], row["davies_bouldin"]))[0]["k"]
    return rows, best_k, models[best_k]


def estimate_dbscan_eps(X, min_samples=5, quantile=0.90):
    if len(X) < 2:
        raise ValueError("DBSCAN requires at least two samples.")
    neighbors = min(max(2, int(min_samples)), len(X))
    nn = NearestNeighbors(n_neighbors=neighbors, algorithm="auto", n_jobs=-1).fit(X)
    distances, _ = nn.kneighbors(X)
    kth = np.sort(distances[:, -1])
    return max(float(np.quantile(kth, quantile)), 1e-8), kth


def tune_dbscan(X, min_samples_values=(5, 8, 10), eps_quantiles=(0.70, 0.80, 0.90, 0.95),
                min_cluster_fraction=0.02, max_noise_ratio=0.95, metric_sample_size=2500):
    """Search a bounded candidate grid; returns None when no meaningful result exists."""
    candidates, fitted = [], []
    min_cluster_size = max(10, int(np.ceil(min_cluster_fraction * len(X))))
    for min_samples in min_samples_values:
        _, kth = estimate_dbscan_eps(X, min_samples=min_samples, quantile=0.90)
        for quantile in eps_quantiles:
            eps = max(float(np.quantile(kth, quantile)), 1e-8)
            labels = DBSCAN(eps=eps, min_samples=min_samples, n_jobs=-1).fit_predict(X)
            cluster_ids, counts = np.unique(labels[labels != -1], return_counts=True)
            noise_ratio = float(np.mean(labels == -1))
            metrics = valid_cluster_metrics(X, labels, ignore_noise=True,
                                            sample_size=metric_sample_size)
            row = {"eps": eps, "min_samples": int(min_samples), "quantile": float(quantile),
                   "noise_ratio": noise_ratio, "total_clusters": int(len(cluster_ids)),
                   "smallest_cluster": int(counts.min()) if len(counts) else 0,
                   **metrics}
            candidates.append(row)
            if (len(cluster_ids) >= 2 and noise_ratio <= max_noise_ratio
                    and len(counts) >= 2 and counts.min() >= min_cluster_size
                    and np.isfinite(metrics["silhouette"])):
                fitted.append((row, labels))
    if not fitted:
        return candidates, None
    row, labels = sorted(fitted, key=lambda item: (-item[0]["silhouette"],
                                                    item[0]["davies_bouldin"],
                                                    item[0]["noise_ratio"]))[0]
    model = DBSCAN(eps=row["eps"], min_samples=row["min_samples"], n_jobs=-1)
    return candidates, (model, labels, row)

"""Run the reproducible Netflix clustering pipeline from the command line."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.preprocessing import prepare_netflix_frame, build_feature_matrix
from src.clustering import tune_kmeans, tune_dbscan, valid_cluster_metrics, estimate_dbscan_eps
from src.visualization import save_pca_plot


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default=str(ROOT / "data/raw/netflix_titles.csv"))
    parser.add_argument("--dbscan-sample", type=int, default=3500,
                        help="DBSCAN tuning sample size (density search is expensive in high dimensions).")
    args = parser.parse_args()
    data_path = Path(args.data)
    if not data_path.exists():
        raise FileNotFoundError(f"Dataset not found: {data_path}")

    raw = pd.read_csv(data_path)
    clean, features, numeric, categorical, multi = prepare_netflix_frame(raw)
    X, _, feature_names = build_feature_matrix(features, numeric, categorical, multi, max_categories=30)

    reports = ROOT / "reports"
    figures = reports / "figures"
    processed = ROOT / "data/processed"
    for directory in (reports, figures, processed):
        directory.mkdir(parents=True, exist_ok=True)

    k_rows, best_k, (kmeans, k_labels) = tune_kmeans(X, range(2, 9), random_state=42)
    pd.DataFrame(k_rows).to_csv(reports / "kmeans_tuning.csv", index=False)
    import matplotlib.pyplot as plt
    tuning_frame = pd.DataFrame(k_rows)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(tuning_frame["k"], tuning_frame["inertia"], marker="o")
    axes[0].set(title="K-Means Elbow", xlabel="k", ylabel="Inertia")
    axes[1].plot(tuning_frame["k"], tuning_frame["silhouette"], marker="o")
    axes[1].set(title="Silhouette by k", xlabel="k", ylabel="Silhouette Score")
    for axis in axes: axis.grid(alpha=.25)
    fig.tight_layout(); fig.savefig(figures / "kmeans_tuning.png", dpi=160); plt.close(fig)
    sizes = pd.Series(k_labels).value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(8, 4))
    sizes.plot(kind="bar", ax=ax)
    ax.set(title="K-Means Cluster Sizes", xlabel="Cluster", ylabel="Number of titles")
    fig.tight_layout(); fig.savefig(figures / "kmeans_cluster_sizes.png", dpi=160); plt.close(fig)
    pd.DataFrame({"show_id": clean.get("show_id", pd.Series(np.arange(len(clean)))),
                  "title": clean.get("title", pd.Series(np.arange(len(clean)))),
                  "kmeans_cluster": k_labels}).to_csv(processed / "kmeans_assignments.csv", index=False)

    # Use a deterministic sample for DBSCAN search; K-Means is evaluated on the same rows.
    sample_n = min(max(500, args.dbscan_sample), len(X))
    rng = np.random.default_rng(42)
    sample_idx = np.sort(rng.choice(len(X), size=sample_n, replace=False))
    X_db = X[sample_idx]
    db_candidates, db_best = tune_dbscan(X_db)
    _, db_k_distances = estimate_dbscan_eps(X_db, min_samples=5, quantile=0.90)
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(db_k_distances)
    ax.set(title="DBSCAN k-distance curve (comparison sample)", xlabel="Samples sorted by distance", ylabel="Distance to 5th nearest neighbor")
    ax.grid(alpha=.25); fig.tight_layout()
    fig.savefig(figures / "dbscan_k_distance.png", dpi=160); plt.close(fig)
    pd.DataFrame(db_candidates).to_csv(reports / "dbscan_tuning_candidates.csv", index=False)

    k_sample_metrics = valid_cluster_metrics(X[sample_idx], k_labels[sample_idx], sample_size=sample_n)
    k_sample_metrics.update({"total_clusters": int(len(np.unique(k_labels[sample_idx]))), "noise_ratio": 0.0})
    comparison = [{"model": "K-Means", "fit_scope": "full dataset; metrics on DBSCAN comparison sample",
                   "selected_k": int(best_k), **k_sample_metrics}]

    save_pca_plot(X, k_labels, "K-Means clusters projected with PCA", figures / "kmeans_pca.png")
    dbscan_summary = {"status": "no_valid_solution", "sample_size": int(sample_n)}
    if db_best is not None:
        db_model, db_labels, db_metrics = db_best
        db_metrics = {**db_metrics, "total_clusters": int(len(set(db_labels)) - (1 if -1 in db_labels else 0))}
        comparison.append({"model": "DBSCAN", "fit_scope": f"deterministic sample of {sample_n} rows",
                           "selected_k": None, **db_metrics})
        save_pca_plot(X_db, db_labels, "DBSCAN clusters projected with PCA (sample)", figures / "dbscan_pca.png")
        dbscan_summary = {"status": "valid_solution", "sample_size": int(sample_n),
                          "eps": float(db_model.eps), "min_samples": int(db_model.min_samples), **db_metrics}
        pd.DataFrame({"row_index": sample_idx, "show_id": clean.iloc[sample_idx].get("show_id", pd.Series(sample_idx)).values,
                      "title": clean.iloc[sample_idx].get("title", pd.Series(sample_idx)).values,
                      "dbscan_cluster": db_labels}).to_csv(processed / "dbscan_sample_assignments.csv", index=False)
    else:
        # Save a plot of the best raw candidate, but explicitly label it as diagnostic only.
        if db_candidates:
            best_raw = sorted(db_candidates, key=lambda r: (r["noise_ratio"], -r["silhouette"] if np.isfinite(r["silhouette"]) else 1))[0]
            dbscan_summary.update({"best_diagnostic_candidate": best_raw})

    pd.DataFrame(comparison).to_csv(reports / "model_comparison.csv", index=False)
    profile = clean.copy()
    profile["kmeans_cluster"] = k_labels
    profile_cols = [c for c in ["type", "release_year", "rating", "country", "listed_in"] if c in profile]
    if profile_cols:
        profile.groupby("kmeans_cluster")[profile_cols].agg(
            lambda s: s.mode(dropna=True).iloc[0] if not s.mode(dropna=True).empty else np.nan
        ).to_csv(reports / "kmeans_cluster_profiles.csv")

    summary = {
        "dataset": str(data_path.name), "rows_after_deduplication": int(len(clean)),
        "feature_count": int(X.shape[1]), "feature_names": feature_names,
        "numeric_features": numeric, "categorical_features": categorical,
        "multi_value_features": multi, "kmeans_selected_k": int(best_k),
        "kmeans_cluster_sizes": {str(int(k)): int(v) for k, v in zip(*np.unique(k_labels, return_counts=True))},
        "dbscan": dbscan_summary,
        "accuracy": "Not applicable: this is unsupervised clustering with no ground-truth labels."
    }
    (reports / "run_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(json.dumps({k: v for k, v in summary.items() if k != "feature_names"}, indent=2, ensure_ascii=False))
    print("\nPipeline completed. Outputs saved under reports/ and data/processed/.")

if __name__ == "__main__":
    main()

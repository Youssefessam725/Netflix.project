
from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.decomposition import PCA

def save_pca_plot(X, labels, title, path):
    pca = PCA(n_components=2, random_state=42)
    coords = pca.fit_transform(X)
    fig, ax = plt.subplots(figsize=(9, 6))
    scatter = ax.scatter(coords[:, 0], coords[:, 1], c=labels, s=12, cmap="tab20", alpha=.75)
    ax.set(title=title, xlabel="Principal Component 1", ylabel="Principal Component 2")
    fig.colorbar(scatter, ax=ax, label="Cluster label (-1 = noise for DBSCAN)")
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return pca, coords

def save_metric_comparison(kmeans_metrics, dbscan_metrics, path):
    rows = []
    for name, metrics in [("K-Means", kmeans_metrics), ("DBSCAN", dbscan_metrics)]:
        rows.append({"model": name, **metrics})
    df = pd.DataFrame(rows)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return df

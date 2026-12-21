# Netflix Titles Clustering — K-Means vs DBSCAN

An end-to-end **Unsupervised Machine Learning** portfolio project that explores metadata-based groupings in Netflix Movies and TV Shows.

## What this project does
- Validates and cleans the Netflix titles dataset.
- Engineers separate movie-runtime and TV-season features (different units are never mixed).
- Encodes numeric, categorical, and multi-value metadata with a reproducible preprocessing pipeline.
- Tunes and fits K-Means on the full dataset.
- Searches DBSCAN parameters on a deterministic sample and transparently reports when no meaningful density solution is found.
- Evaluates clusters with Silhouette Score, Davies–Bouldin Index, cluster sizes, and DBSCAN noise ratio.
- Uses PCA only to visualize clusters in two dimensions.
- Saves cluster assignments, tuning tables, plots, and a machine-readable run summary.
- Includes automated unit tests and GitHub Actions CI.

> **Accuracy note:** Classification accuracy is not applicable. The dataset contains no ground-truth cluster labels. Do not describe an internal clustering metric as “accuracy.”

## Dataset
Use the Netflix Movies and TV Shows dataset distributed as `netflix_titles.csv`.

1. Download the dataset from its original provider.
2. Place the CSV at `data/raw/netflix_titles.csv`.
3. Dataset files are intentionally excluded from Git by `.gitignore`. Check the dataset provider's terms before redistributing it.

Expected columns include `type`, `title`, `release_year`, `rating`, `duration`, `country`, `date_added`, and `listed_in`. The preprocessing module tolerates optional columns but requires usable metadata features.

## Quick start (macOS/Linux)
```bash
git clone <your-repository-url>
cd netflix-clustering-portfolio
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
# Put netflix_titles.csv in data/raw/
python -m src.run_pipeline
pytest -q
jupyter lab
```

Open `notebooks/netflix_clustering.ipynb` and run all cells from top to bottom.

For a smaller/faster DBSCAN search:
```bash
python -m src.run_pipeline --dbscan-sample 1500
```

## Repository layout
```text
.
├── .github/workflows/tests.yml  # CI tests on push and pull requests
├── data/
│   ├── raw/                      # local dataset; not committed
│   └── processed/                # generated cluster assignments
├── docs/METHODOLOGY.md           # feature and metric definitions
├── notebooks/                    # full walkthrough
├── reports/                      # metrics, profiles, run summary, figures
├── src/
│   ├── preprocessing.py           # validation + feature engineering
│   ├── clustering.py              # K-Means, DBSCAN, metrics, tuning
│   ├── visualization.py           # PCA visualization and plots
│   └── run_pipeline.py            # reproducible command-line pipeline
├── tests/                         # automated tests
├── requirements.txt
└── README.md
```

## Methodology and evaluation
- Numeric values are median-imputed and standardized.
- `type` and `rating` are one-hot encoded.
- Frequent `country` and `listed_in` tokens become bounded multi-hot features.
- IDs and free-text fields (`show_id`, title, description, cast, director) are excluded from distance calculations.
- Movie runtime (minutes) and TV seasons are represented separately.
- K-Means is trained on all rows. Silhouette is estimated on a fixed-size deterministic sample for computational efficiency; inertia is computed on the full fit.
- DBSCAN tuning is run on a deterministic sample and outputs explicitly record this scope. Density clustering in high-dimensional mixed metadata may legitimately fail to find multiple meaningful clusters.
- PCA is a visualization-only projection; clustering and internal metrics use the preprocessed feature space.

See [`docs/METHODOLOGY.md`](docs/METHODOLOGY.md) and [`reports/VALIDATION_STATUS.md`](reports/VALIDATION_STATUS.md) for detailed decisions and the latest run results.

## Limitations
Internal metrics are not ground truth. The selected K-Means value of `k` is a metric-based heuristic. Review cluster profiles and representative titles before making semantic or business claims. Results depend on dataset version, feature choices, category caps, and random seed.

## Reproducibility
- Fixed random seed: `42`.
- Deterministic DBSCAN sample selection.
- Automated tests: `pytest -q`.
- Machine-readable results: `reports/run_summary.json`.

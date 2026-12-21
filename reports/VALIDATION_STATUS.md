# Validation status — real Netflix dataset

This report is generated from the uploaded `netflix_titles.csv` snapshot (8,807 source rows, 12 columns).

## Data and preprocessing
- Rows after duplicate removal: 8,807.
- Feature matrix: 8,807 rows × 84 features.
- All feature values finite: yes.
- Numeric features: `release_year`, `movie_duration_minutes`, `tv_seasons`, `date_added_year`, `date_added_month`.
- Categorical features: `type`, `rating`.
- Multi-value features: `country`, `listed_in`.
- Movie runtime (minutes) and TV seasons are handled separately.
- IDs and high-cardinality free-text fields are not used as distance features.

## K-Means
- Model fitted on all 8,807 rows.
- Candidate k values: 2 through 8.
- Selection rule: highest deterministic sample-based Silhouette Score; Davies–Bouldin breaks ties.
- Selected k: **5**.
- Silhouette Score on the 2,500-row comparison sample: **0.1269**.
- Davies–Bouldin Index on the same sample: **1.9626**.
- Full-data cluster sizes: `{0: 257, 1: 558, 2: 3349, 3: 2370, 4: 2273}`.
- The result is a modest internal separation score, not high accuracy or proof of semantic quality.

## DBSCAN
- Tuning sample: 2,500 rows selected deterministically (seed 42).
- Candidate grid: min_samples 5, 8, 10; eps derived from k-distance quantiles 0.70, 0.80, 0.90, 0.95.
- Result: **no candidate met the minimum meaningful-cluster constraints** (at least two clusters with each cluster >=2% of the sample, noise <=95%). The best diagnostic candidate collapsed 2,454 of 2,500 sample rows into one cluster (98.16%); its silhouette and Davies–Bouldin metrics are undefined.
- This is a valid negative finding, not a software failure. Do not claim DBSCAN produced a successful clustering solution.

## Accuracy and interpretation
Classification accuracy is **not applicable** because there are no ground-truth cluster labels. Silhouette and Davies–Bouldin are internal metrics only; they do not establish semantic correctness.

## Test and execution status
- Automated tests: **7 passed** (`pytest -q`).
- Full notebook: **executed successfully** from first cell to last against the real 8,807-row dataset.
- Command-line pipeline: **completed successfully** and saved reports/figures/assignments.
- The test suite covers feature matrix validity, duration-unit separation, K-Means output, degenerate metrics, input validation, and DBSCAN epsilon estimation.

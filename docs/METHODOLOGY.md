# Methodology and metric definitions

## Feature design
- `release_year`: original release year.
- `movie_duration_minutes`: movie runtime in minutes.
- `tv_seasons`: number of seasons for TV shows.
- `date_added_year` and `date_added_month`: catalog ingestion timing.
- `type` and `rating`: one-hot encoded categorical variables.
- `country` and `listed_in`: bounded multi-hot indicators for the most frequent tokens.

Identifiers and free-text fields (`show_id`, title, description, cast, director) are excluded from distance calculations. Movie minutes and TV seasons are never treated as the same unit.

## Algorithms
- K-Means is fitted on the full preprocessed dataset. Candidate values of k are compared using inertia and a deterministic sample-based Silhouette estimate.
- DBSCAN parameter search is performed on a deterministic sample because density search can be expensive in high-dimensional feature spaces. The sample size and fitted scope are recorded in outputs.
- PCA is only a visualization projection. It is not used as the training feature space.

## Metrics
- Silhouette Score: higher is generally better; requires at least two non-singleton clusters.
- Davies-Bouldin Index: lower is generally better.
- Noise ratio: fraction of DBSCAN samples assigned label `-1`.
- Cluster sizes: required to detect degenerate solutions dominated by one cluster or tiny groups.

No classification accuracy is reported because there are no ground-truth labels. Internal metrics are not proof of semantic quality. Review representative titles and domain meaning before making claims.

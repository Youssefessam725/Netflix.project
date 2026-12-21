"""Data validation and feature engineering for Netflix title clustering."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

REQUIRED_ANY = {"type", "release_year", "rating", "country", "listed_in", "duration"}


def _split_multi(value: object) -> list[str]:
    if pd.isna(value):
        return []
    return [token.strip().lower() for token in str(value).split(",") if token.strip()]


def prepare_netflix_frame(df: pd.DataFrame):
    """Return cleaned source rows and model features.

    Movie runtimes (minutes) and TV seasons are deliberately separated; they are
    different units and must never be combined into one numeric feature.
    """
    if not isinstance(df, pd.DataFrame) or df.empty:
        raise ValueError("Input dataset must be a non-empty pandas DataFrame.")

    data = df.copy()
    data.columns = [str(c).strip().lower().replace(" ", "_") for c in data.columns]
    if data.columns.duplicated().any():
        raise ValueError("Column names are duplicated after normalization.")

    data = data.drop_duplicates().reset_index(drop=True)
    if len(data) < 3:
        raise ValueError("At least three non-duplicate rows are required for clustering.")

    # Normalize key categorical values without mutating the original source.
    if "type" in data:
        data["type"] = data["type"].astype("string").str.strip().str.title()

    if "duration" in data:
        duration_text = data["duration"].astype("string")
        duration_num = pd.to_numeric(duration_text.str.extract(r"(\d+)", expand=False), errors="coerce")
        if "type" in data:
            is_movie = data["type"].eq("Movie")
            is_tv = data["type"].eq("Tv Show")
            data["movie_duration_minutes"] = duration_num.where(is_movie)
            data["tv_seasons"] = duration_num.where(is_tv)
        else:
            data["duration_value"] = duration_num

    if "date_added" in data:
        dates = pd.to_datetime(data["date_added"], errors="coerce")
        data["date_added_year"] = dates.dt.year
        data["date_added_month"] = dates.dt.month

    numeric_candidates = ["release_year", "movie_duration_minutes", "tv_seasons", "date_added_year", "date_added_month", "duration_value"]
    categorical_candidates = ["type", "rating"]
    multi_candidates = ["country", "listed_in"]
    numeric = [c for c in numeric_candidates if c in data.columns]
    categorical = [c for c in categorical_candidates if c in data.columns]
    multi = [c for c in multi_candidates if c in data.columns]

    feature_df = data[numeric + categorical + multi].copy()
    for col in numeric:
        feature_df[col] = pd.to_numeric(feature_df[col], errors="coerce")
    for col in categorical:
        feature_df[col] = feature_df[col].astype("object").where(feature_df[col].notna(), np.nan)
        feature_df[col] = feature_df[col].map(lambda value: str(value).strip().lower() if pd.notna(value) else np.nan)
    for col in multi:
        feature_df[col] = feature_df[col].apply(_split_multi)

    if not (numeric or categorical or multi):
        raise ValueError(f"No usable metadata features found. Expected some of: {sorted(REQUIRED_ANY)}")
    return data, feature_df, numeric, categorical, multi


def build_feature_matrix(feature_df, numeric, categorical, multi, max_categories=30):
    """Fit transformations and return a finite dense matrix and feature names."""
    if max_categories < 1:
        raise ValueError("max_categories must be >= 1")
    transformers = []
    if numeric:
        transformers.append(("numeric", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ]), numeric))
    if categorical:
        transformers.append(("categorical", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
        ]), categorical))

    scalar_cols = numeric + categorical
    if scalar_cols:
        transformer = ColumnTransformer(transformers, remainder="drop", verbose_feature_names_out=False)
        scalar = transformer.fit_transform(feature_df[scalar_cols])
        names = list(transformer.get_feature_names_out())
    else:
        transformer, scalar, names = None, np.empty((len(feature_df), 0)), []

    blocks = []
    for col in multi:
        counts: dict[str, int] = {}
        for values in feature_df[col]:
            for value in set(values):
                counts[value] = counts.get(value, 0) + 1
        selected = sorted(counts, key=lambda value: (-counts[value], value))[:max_categories]
        index = {value: idx for idx, value in enumerate(selected)}
        block = np.zeros((len(feature_df), len(selected)), dtype=np.float32)
        for row_idx, values in enumerate(feature_df[col]):
            for value in set(values):
                if value in index:
                    block[row_idx, index[value]] = 1.0
        blocks.append(block)
        names.extend([f"{col}__{value}" for value in selected])

    matrix = np.hstack([np.asarray(scalar, dtype=np.float32)] + blocks) if blocks else np.asarray(scalar, dtype=np.float32)
    if matrix.ndim != 2 or matrix.shape[1] == 0:
        raise ValueError("Preprocessing produced an empty feature matrix.")
    if not np.isfinite(matrix).all():
        raise ValueError("Preprocessing produced NaN or infinite values.")
    return matrix, transformer, names

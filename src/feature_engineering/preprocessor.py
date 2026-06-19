"""
Data cleaning, imputation, encoding, and scaling pipeline.

Design notes
------------
- remove_physically_impossible_values drops rows rather than capping because
  values like avg_rating=10 or return_rate=200 indicate data entry errors, not
  extreme-but-real observations.
- IQR capping (winsorisation) is applied only to right-skewed continuous
  features (price, units_sold_monthly) to preserve the distribution shape while
  limiting the leverage of extreme values on cluster centroids.
- brand_tier uses ordinal encoding because the tiers have a natural rank order.
- category uses one-hot encoding because the labels are nominal — assigning
  arbitrary integers would introduce false ordinal distances in Euclidean space.
"""

import logging
from typing import Tuple

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from src.configuration.settings import (
    BRAND_TIER_ORDINAL_MAP,
    CLUSTER_NUMERIC_FEATURES,
    NUMERIC_IMPUTATION_COLUMNS,
    OUTLIER_CLIP_COLUMNS,
    VALID_RANGES,
)

logger = logging.getLogger(__name__)


def identify_physically_impossible_values(df: pd.DataFrame) -> dict[str, int]:
    """Return the count of non-null values that violate physical constraints per column."""
    report: dict[str, int] = {}
    for col, (low, high) in VALID_RANGES.items():
        if col not in df.columns:
            continue
        # Exclude NaNs from the count — they are missing values, not impossible ones
        non_null = df[col].dropna()
        n = int(((non_null < low) | (non_null > high)).sum())
        report[col] = n
        if n:
            logger.warning("Column '%s': %d values outside valid range [%s, %s]", col, n, low, high)
    return report


def remove_physically_impossible_values(df: pd.DataFrame) -> pd.DataFrame:
    """
    Drop rows whose column values violate known physical constraints.

    NaN values are explicitly allowed here — they are handled downstream by
    imputation.  Using `(df[col] >= low)` on a NaN returns False, which would
    cause nulls to be incorrectly removed as "impossible"; the `isnull()` guard
    prevents that.
    """
    mask = pd.Series(True, index=df.index)
    for col, (low, high) in VALID_RANGES.items():
        if col not in df.columns:
            continue
        # NaN rows pass through; only non-null out-of-range values are flagged
        in_range = df[col].isnull() | ((df[col] >= low) & (df[col] <= high))
        n_removed = (~in_range).sum()
        if n_removed:
            logger.info(
                "Removing %d rows: '%s' outside [%.1f, %.1f]", n_removed, col, low, high
            )
        mask &= in_range
    cleaned = df[mask].reset_index(drop=True)
    logger.info(
        "Cleaned dataset: %d rows remain (removed %d)", len(cleaned), len(df) - len(cleaned)
    )
    return cleaned


def cap_outliers_with_iqr(df: pd.DataFrame, columns: list[str] | None = None) -> pd.DataFrame:
    """Winsorise specified columns at the 1.5×IQR fences."""
    if columns is None:
        columns = OUTLIER_CLIP_COLUMNS
    df = df.copy()
    for col in columns:
        if col not in df.columns:
            logger.warning("Column '%s' not found — skipping IQR capping", col)
            continue
        q1 = df[col].quantile(0.25)
        q3 = df[col].quantile(0.75)
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        n_clipped = int(((df[col] < lower) | (df[col] > upper)).sum())
        df[col] = df[col].clip(lower=lower, upper=upper)
        logger.info(
            "IQR-capped '%s': %d values clipped to [%.2f, %.2f]", col, n_clipped, lower, upper
        )
    return df


def impute_missing_values(
    df: pd.DataFrame, strategy: dict[str, str] | None = None
) -> pd.DataFrame:
    """Fill nulls using the per-column strategy in settings (default: median)."""
    if strategy is None:
        strategy = NUMERIC_IMPUTATION_COLUMNS
    df = df.copy()
    for col, method in strategy.items():
        if col not in df.columns:
            continue
        n_missing = int(df[col].isnull().sum())
        if n_missing == 0:
            continue
        fill_value = df[col].median() if method == "median" else df[col].mean()
        df[col] = df[col].fillna(fill_value)
        logger.info(
            "Imputed %d nulls in '%s' with %s (value=%.4f)",
            n_missing,
            col,
            method,
            fill_value,
        )
    return df


def encode_categorical_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Encode brand_tier (ordinal) and category (one-hot).

    Using LabelEncoder for a nominal feature like `category` is a methodological
    error — it implies Electronics is "between" Apparel and Grocery in Euclidean
    distance, which is arbitrary and biases cluster assignments.
    """
    df = df.copy()

    # Ordinal encoding: preserves Budget < Mid-range < Premium < Luxury rank
    df["brand_tier_enc"] = df["brand_tier"].map(BRAND_TIER_ORDINAL_MAP)
    unknown = int(df["brand_tier_enc"].isnull().sum())
    if unknown:
        logger.warning("%d rows have unrecognised brand_tier values", unknown)

    # One-hot encoding: drop_first removes one redundant dummy to reduce multicollinearity
    category_dummies = pd.get_dummies(
        df["category"], prefix="cat", drop_first=True, dtype=float
    )
    df = pd.concat([df, category_dummies], axis=1)

    logger.info(
        "Encoding complete — brand_tier (ordinal, 4 levels), category (one-hot: %d columns)",
        len(category_dummies.columns),
    )
    return df


def build_clustering_feature_matrix(df: pd.DataFrame) -> Tuple[pd.DataFrame, list[str]]:
    """Assemble the full feature matrix: numeric + ordinal + one-hot category columns."""
    cat_dummy_cols = sorted(c for c in df.columns if c.startswith("cat_"))
    feature_cols = CLUSTER_NUMERIC_FEATURES + cat_dummy_cols
    missing = [c for c in feature_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Feature columns missing from dataframe: {missing}")
    X = df[feature_cols].copy()
    logger.info("Feature matrix: %d rows × %d features", X.shape[0], X.shape[1])
    return X, feature_cols


def scale_clustering_features(X: pd.DataFrame) -> Tuple[np.ndarray, StandardScaler]:
    """StandardScale the feature matrix; returns (scaled_array, fitted_scaler)."""
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    logger.info("Scaled feature matrix to zero-mean, unit-variance: shape %s", X_scaled.shape)
    return X_scaled, scaler

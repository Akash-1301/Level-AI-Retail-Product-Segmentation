"""
Shared pytest fixtures for all test modules.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

# Ensure src/ is importable regardless of how pytest is invoked
sys.path.insert(0, str(Path(__file__).parents[1]))


@pytest.fixture()
def minimal_valid_dataframe() -> pd.DataFrame:
    """Smallest valid dataset with no missing values or outliers."""
    return pd.DataFrame(
        {
            "product_id": [f"P{i:03d}" for i in range(20)],
            "category": (["Electronics", "Apparel", "Grocery", "Home & Garden"] * 5),
            "brand_tier": (["Budget", "Mid-range", "Premium", "Luxury"] * 5),
            "price": [float(50 + i * 10) for i in range(20)],
            "units_sold_monthly": list(range(5, 25)),
            "avg_rating": [3.0 + (i % 5) * 0.4 for i in range(20)],
            "num_reviews": list(range(10, 30)),
            "return_rate_pct": [5.0 + i * 2 for i in range(20)],
            "discount_pct": [5.0 + i for i in range(20)],
            "days_in_inventory": list(range(30, 50)),
            "reorder_frequency_days": list(range(20, 40)),
            "profit_margin_pct": [15.0 + i for i in range(20)],
        }
    )


@pytest.fixture()
def dataframe_with_impossible_values(minimal_valid_dataframe: pd.DataFrame) -> pd.DataFrame:
    df = minimal_valid_dataframe.copy()
    df.loc[0, "return_rate_pct"] = -5.0    # impossible: negative
    df.loc[1, "return_rate_pct"] = 150.0   # impossible: >100
    df.loc[2, "avg_rating"] = 0.0          # impossible: <1
    df.loc[3, "avg_rating"] = 10.0         # impossible: >5
    return df


@pytest.fixture()
def dataframe_with_missing_values(minimal_valid_dataframe: pd.DataFrame) -> pd.DataFrame:
    df = minimal_valid_dataframe.copy()
    df.loc[0, "avg_rating"] = np.nan
    df.loc[1, "discount_pct"] = np.nan
    df.loc[2, "profit_margin_pct"] = np.nan
    return df


@pytest.fixture()
def dataframe_with_outliers(minimal_valid_dataframe: pd.DataFrame) -> pd.DataFrame:
    df = minimal_valid_dataframe.copy()
    df.loc[0, "price"] = 50_000.0
    df.loc[1, "units_sold_monthly"] = 20_000
    return df


@pytest.fixture()
def scaled_feature_matrix() -> np.ndarray:
    """Small, well-separated cluster matrix for metric tests."""
    rng = np.random.default_rng(42)
    cluster_a = rng.normal(loc=[0.0, 0.0], scale=0.3, size=(30, 2))
    cluster_b = rng.normal(loc=[5.0, 5.0], scale=0.3, size=(30, 2))
    cluster_c = rng.normal(loc=[10.0, 0.0], scale=0.3, size=(30, 2))
    return np.vstack([cluster_a, cluster_b, cluster_c])


@pytest.fixture()
def well_separated_labels() -> np.ndarray:
    return np.array([0] * 30 + [1] * 30 + [2] * 30)

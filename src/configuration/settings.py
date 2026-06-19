"""
Central configuration: valid ranges, feature lists, and algorithm constants.
All magic numbers live here so modules stay policy-free.
"""

VALID_RANGES: dict[str, tuple[float, float]] = {
    "return_rate_pct": (0.0, 100.0),
    "avg_rating": (1.0, 5.0),
    "discount_pct": (0.0, 100.0),
}

# Ordered lowest→highest so ordinal encoding is meaningful
BRAND_TIER_ORDINAL_MAP: dict[str, int] = {
    "Budget": 0,
    "Mid-range": 1,
    "Premium": 2,
    "Luxury": 3,
}

OUTLIER_CLIP_COLUMNS: list[str] = ["price", "units_sold_monthly"]

# Column → imputation strategy
NUMERIC_IMPUTATION_COLUMNS: dict[str, str] = {
    "avg_rating": "median",
    "discount_pct": "median",
    "profit_margin_pct": "median",
}

# Numeric + ordinal-encoded features (one-hot category columns added dynamically)
CLUSTER_NUMERIC_FEATURES: list[str] = [
    "price",
    "units_sold_monthly",
    "avg_rating",
    "num_reviews",
    "return_rate_pct",
    "discount_pct",
    "days_in_inventory",
    "reorder_frequency_days",
    "profit_margin_pct",
    "brand_tier_enc",
]

PROFILE_FEATURES: list[str] = [
    "price",
    "units_sold_monthly",
    "avg_rating",
    "return_rate_pct",
    "profit_margin_pct",
    "discount_pct",
    "days_in_inventory",
    "reorder_frequency_days",
]

K_RANGE: range = range(2, 11)
RANDOM_STATE: int = 42

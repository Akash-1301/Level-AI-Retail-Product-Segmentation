from pathlib import Path
import logging

import pandas as pd

logger = logging.getLogger(__name__)

REQUIRED_COLUMNS = {
    "product_id",
    "category",
    "brand_tier",
    "price",
    "units_sold_monthly",
    "avg_rating",
    "num_reviews",
    "return_rate_pct",
    "discount_pct",
    "days_in_inventory",
    "reorder_frequency_days",
    "profit_margin_pct",
}


def load_product_catalog_dataset(csv_path: str | Path) -> pd.DataFrame:
    """Load the product catalog CSV and validate its structure."""
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path.resolve()}")

    df = pd.read_csv(path)

    if df.empty:
        raise ValueError("Dataset loaded but contains no rows.")

    missing_columns = REQUIRED_COLUMNS - set(df.columns)
    if missing_columns:
        raise ValueError(f"Dataset missing required columns: {sorted(missing_columns)}")

    logger.info(
        "Loaded product catalog: %d rows × %d columns from '%s'",
        len(df),
        df.shape[1],
        path.name,
    )
    return df

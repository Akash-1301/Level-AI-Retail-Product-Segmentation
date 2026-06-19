"""Tests for src/data/loader.py"""

import pytest
import pandas as pd
from pathlib import Path

from src.data.loader import load_product_catalog_dataset, REQUIRED_COLUMNS


def test_loads_real_dataset_successfully():
    csv_path = Path(__file__).parents[1] / "data" / "product_catalog.csv"
    df = load_product_catalog_dataset(csv_path)
    assert isinstance(df, pd.DataFrame)
    assert len(df) > 0
    assert set(df.columns).issuperset(REQUIRED_COLUMNS)


def test_raises_file_not_found_for_missing_path():
    with pytest.raises(FileNotFoundError, match="not found"):
        load_product_catalog_dataset("/nonexistent/path/catalog.csv")


def test_raises_value_error_for_empty_csv(tmp_path: Path):
    empty_csv = tmp_path / "empty.csv"
    # Write header only — no rows
    empty_csv.write_text(",".join(sorted(REQUIRED_COLUMNS)) + "\n")
    with pytest.raises(ValueError, match="no rows"):
        load_product_catalog_dataset(empty_csv)


def test_raises_value_error_for_missing_columns(tmp_path: Path, minimal_valid_dataframe):
    broken_csv = tmp_path / "broken.csv"
    # Drop a required column
    minimal_valid_dataframe.drop(columns=["price"]).to_csv(broken_csv, index=False)
    with pytest.raises(ValueError, match="missing required columns"):
        load_product_catalog_dataset(broken_csv)


def test_real_dataset_has_expected_shape():
    csv_path = Path(__file__).parents[1] / "data" / "product_catalog.csv"
    df = load_product_catalog_dataset(csv_path)
    assert df.shape == (1200, 12)

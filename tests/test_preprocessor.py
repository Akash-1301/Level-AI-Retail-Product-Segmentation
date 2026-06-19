"""Tests for src/feature_engineering/preprocessor.py"""

import numpy as np
import pandas as pd
import pytest

from src.feature_engineering.preprocessor import (
    build_clustering_feature_matrix,
    cap_outliers_with_iqr,
    encode_categorical_features,
    identify_physically_impossible_values,
    impute_missing_values,
    remove_physically_impossible_values,
    scale_clustering_features,
)


class TestIdentifyPhysicallyImpossibleValues:
    def test_returns_zero_counts_for_clean_data(self, minimal_valid_dataframe):
        report = identify_physically_impossible_values(minimal_valid_dataframe)
        assert all(v == 0 for v in report.values())

    def test_counts_negative_return_rate(self, dataframe_with_impossible_values):
        report = identify_physically_impossible_values(dataframe_with_impossible_values)
        assert report["return_rate_pct"] >= 1

    def test_counts_out_of_range_avg_rating(self, dataframe_with_impossible_values):
        report = identify_physically_impossible_values(dataframe_with_impossible_values)
        assert report["avg_rating"] >= 1

    def test_ignores_columns_not_in_valid_ranges(self, minimal_valid_dataframe):
        report = identify_physically_impossible_values(minimal_valid_dataframe)
        assert "price" not in report  # price has no constrained range in settings


class TestRemovePhysicallyImpossibleValues:
    def test_removes_rows_with_bad_return_rate(self, dataframe_with_impossible_values):
        before = len(dataframe_with_impossible_values)
        cleaned = remove_physically_impossible_values(dataframe_with_impossible_values)
        assert len(cleaned) < before

    def test_does_not_remove_any_rows_for_clean_data(self, minimal_valid_dataframe):
        cleaned = remove_physically_impossible_values(minimal_valid_dataframe)
        assert len(cleaned) == len(minimal_valid_dataframe)

    def test_remaining_rows_satisfy_constraints(self, dataframe_with_impossible_values):
        cleaned = remove_physically_impossible_values(dataframe_with_impossible_values)
        assert (cleaned["return_rate_pct"] >= 0).all()
        assert (cleaned["return_rate_pct"] <= 100).all()
        assert (cleaned["avg_rating"] >= 1.0).all()
        assert (cleaned["avg_rating"] <= 5.0).all()

    def test_resets_index(self, dataframe_with_impossible_values):
        cleaned = remove_physically_impossible_values(dataframe_with_impossible_values)
        assert list(cleaned.index) == list(range(len(cleaned)))


class TestCapOutliersWithIqr:
    def test_clips_extreme_price(self, dataframe_with_outliers):
        capped = cap_outliers_with_iqr(dataframe_with_outliers, ["price"])
        assert capped["price"].max() < 50_000.0

    def test_clips_extreme_units_sold(self, dataframe_with_outliers):
        capped = cap_outliers_with_iqr(dataframe_with_outliers, ["units_sold_monthly"])
        assert capped["units_sold_monthly"].max() < 20_000

    def test_does_not_modify_original_dataframe(self, dataframe_with_outliers):
        original_max = dataframe_with_outliers["price"].max()
        cap_outliers_with_iqr(dataframe_with_outliers, ["price"])
        assert dataframe_with_outliers["price"].max() == original_max

    def test_skips_missing_column_without_error(self, minimal_valid_dataframe):
        result = cap_outliers_with_iqr(minimal_valid_dataframe, ["nonexistent_col"])
        assert "nonexistent_col" not in result.columns


class TestImputeMissingValues:
    def test_fills_all_nulls(self, dataframe_with_missing_values):
        imputed = impute_missing_values(dataframe_with_missing_values)
        assert imputed[["avg_rating", "discount_pct", "profit_margin_pct"]].isnull().sum().sum() == 0

    def test_fill_value_is_approx_median(self, dataframe_with_missing_values):
        col = "avg_rating"
        expected_median = dataframe_with_missing_values[col].median()
        imputed = impute_missing_values(dataframe_with_missing_values)
        # The imputed row should have the pre-imputation median
        assert abs(imputed.loc[0, col] - expected_median) < 0.01

    def test_does_not_change_rows_without_nulls(self, minimal_valid_dataframe):
        original = minimal_valid_dataframe["avg_rating"].tolist()
        imputed = impute_missing_values(minimal_valid_dataframe)
        assert imputed["avg_rating"].tolist() == original

    def test_does_not_modify_original_dataframe(self, dataframe_with_missing_values):
        missing_before = dataframe_with_missing_values["avg_rating"].isnull().sum()
        impute_missing_values(dataframe_with_missing_values)
        assert dataframe_with_missing_values["avg_rating"].isnull().sum() == missing_before


class TestEncodeCategoricalFeatures:
    def test_adds_brand_tier_enc_column(self, minimal_valid_dataframe):
        encoded = encode_categorical_features(minimal_valid_dataframe)
        assert "brand_tier_enc" in encoded.columns

    def test_brand_tier_ordinal_order(self, minimal_valid_dataframe):
        encoded = encode_categorical_features(minimal_valid_dataframe)
        tier_enc = encoded[["brand_tier", "brand_tier_enc"]].drop_duplicates().set_index("brand_tier")
        assert tier_enc.loc["Budget", "brand_tier_enc"] < tier_enc.loc["Mid-range", "brand_tier_enc"]
        assert tier_enc.loc["Mid-range", "brand_tier_enc"] < tier_enc.loc["Premium", "brand_tier_enc"]
        assert tier_enc.loc["Premium", "brand_tier_enc"] < tier_enc.loc["Luxury", "brand_tier_enc"]

    def test_adds_one_hot_category_columns(self, minimal_valid_dataframe):
        encoded = encode_categorical_features(minimal_valid_dataframe)
        cat_cols = [c for c in encoded.columns if c.startswith("cat_")]
        # 4 unique categories in fixture → drop_first → 3 one-hot columns
        assert len(cat_cols) == 3

    def test_one_hot_values_are_binary(self, minimal_valid_dataframe):
        encoded = encode_categorical_features(minimal_valid_dataframe)
        cat_cols = [c for c in encoded.columns if c.startswith("cat_")]
        for col in cat_cols:
            assert set(encoded[col].unique()).issubset({0.0, 1.0})

    def test_does_not_modify_original(self, minimal_valid_dataframe):
        encode_categorical_features(minimal_valid_dataframe)
        assert "brand_tier_enc" not in minimal_valid_dataframe.columns


class TestBuildClusteringFeatureMatrix:
    def test_returns_correct_shape(self, minimal_valid_dataframe):
        df = encode_categorical_features(minimal_valid_dataframe)
        X, feature_cols = build_clustering_feature_matrix(df)
        assert X.shape[0] == len(df)
        assert X.shape[1] == len(feature_cols)

    def test_raises_on_missing_feature_columns(self, minimal_valid_dataframe):
        # Not running encode first → brand_tier_enc is absent
        with pytest.raises(ValueError, match="Feature columns missing"):
            build_clustering_feature_matrix(minimal_valid_dataframe)

    def test_feature_matrix_has_no_nulls(self, minimal_valid_dataframe):
        df = encode_categorical_features(minimal_valid_dataframe)
        X, _ = build_clustering_feature_matrix(df)
        assert not X.isnull().any().any()


class TestScaleClusteringFeatures:
    def test_output_has_unit_variance(self, minimal_valid_dataframe):
        df = encode_categorical_features(minimal_valid_dataframe)
        X, _ = build_clustering_feature_matrix(df)
        X_scaled, _ = scale_clustering_features(X)
        col_stds = X_scaled.std(axis=0)
        assert np.allclose(col_stds, 1.0, atol=0.1)

    def test_output_has_zero_mean(self, minimal_valid_dataframe):
        df = encode_categorical_features(minimal_valid_dataframe)
        X, _ = build_clustering_feature_matrix(df)
        X_scaled, _ = scale_clustering_features(X)
        col_means = X_scaled.mean(axis=0)
        assert np.allclose(col_means, 0.0, atol=0.1)

    def test_returns_numpy_array(self, minimal_valid_dataframe):
        df = encode_categorical_features(minimal_valid_dataframe)
        X, _ = build_clustering_feature_matrix(df)
        X_scaled, scaler = scale_clustering_features(X)
        assert isinstance(X_scaled, np.ndarray)

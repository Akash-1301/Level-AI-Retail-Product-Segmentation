"""Tests for src/evaluation/metrics.py"""

import numpy as np
import pandas as pd
import pytest

from src.evaluation.metrics import (
    assign_cluster_business_names,
    build_cluster_mean_profile,
    calculate_clustering_quality_metrics,
    project_to_pca_space,
)


class TestCalculateClusteringQualityMetrics:
    def test_returns_three_metrics(self, scaled_feature_matrix, well_separated_labels):
        result = calculate_clustering_quality_metrics(scaled_feature_matrix, well_separated_labels)
        assert set(result.keys()) == {"silhouette", "davies_bouldin", "calinski_harabasz"}

    def test_silhouette_in_valid_range(self, scaled_feature_matrix, well_separated_labels):
        result = calculate_clustering_quality_metrics(scaled_feature_matrix, well_separated_labels)
        assert -1.0 <= result["silhouette"] <= 1.0

    def test_silhouette_high_for_well_separated_clusters(
        self, scaled_feature_matrix, well_separated_labels
    ):
        result = calculate_clustering_quality_metrics(scaled_feature_matrix, well_separated_labels)
        assert result["silhouette"] > 0.8

    def test_davies_bouldin_is_non_negative(self, scaled_feature_matrix, well_separated_labels):
        result = calculate_clustering_quality_metrics(scaled_feature_matrix, well_separated_labels)
        assert result["davies_bouldin"] >= 0.0

    def test_calinski_harabasz_is_positive(self, scaled_feature_matrix, well_separated_labels):
        result = calculate_clustering_quality_metrics(scaled_feature_matrix, well_separated_labels)
        assert result["calinski_harabasz"] > 0.0

    def test_all_metric_values_are_float(self, scaled_feature_matrix, well_separated_labels):
        result = calculate_clustering_quality_metrics(scaled_feature_matrix, well_separated_labels)
        for v in result.values():
            assert isinstance(v, float)


class TestBuildClusterMeanProfile:
    def test_one_row_per_cluster(self):
        df = pd.DataFrame(
            {
                "cluster": [0, 0, 1, 1, 2, 2],
                "price": [10.0, 20.0, 30.0, 40.0, 50.0, 60.0],
                "avg_rating": [3.0, 4.0, 4.0, 5.0, 2.0, 3.0],
            }
        )
        profile = build_cluster_mean_profile(df, ["price", "avg_rating"])
        assert len(profile) == 3

    def test_mean_values_correct(self):
        df = pd.DataFrame(
            {
                "cluster": [0, 0, 1, 1],
                "price": [10.0, 30.0, 50.0, 70.0],
            }
        )
        profile = build_cluster_mean_profile(df, ["price"])
        assert abs(profile.loc[0, "price"] - 20.0) < 0.01
        assert abs(profile.loc[1, "price"] - 60.0) < 0.01

    def test_values_rounded_to_two_decimals(self):
        df = pd.DataFrame(
            {
                "cluster": [0, 0],
                "price": [10.123456, 20.654321],
            }
        )
        profile = build_cluster_mean_profile(df, ["price"])
        # round(2) applied — check no more than 2 decimal places
        val = profile.loc[0, "price"]
        assert val == round(val, 2)


class TestAssignClusterBusinessNames:
    def _make_profile(self, data: dict) -> pd.DataFrame:
        return pd.DataFrame(data).set_index("cluster")

    def test_returns_name_for_every_cluster(self):
        profile = pd.DataFrame(
            {
                "price": [100.0, 500.0, 200.0],
                "units_sold_monthly": [50.0, 5.0, 20.0],
                "avg_rating": [4.5, 4.0, 3.5],
                "return_rate_pct": [5.0, 10.0, 20.0],
                "profit_margin_pct": [20.0, 45.0, 25.0],
                "discount_pct": [25.0, 5.0, 15.0],
                "days_in_inventory": [30.0, 60.0, 200.0],
                "reorder_frequency_days": [14.0, 30.0, 60.0],
            },
            index=pd.Index([0, 1, 2], name="cluster"),
        )
        names = assign_cluster_business_names(profile)
        assert set(names.keys()) == {0, 1, 2}
        assert all(isinstance(n, str) and len(n) > 0 for n in names.values())

    def test_names_are_strings(self):
        profile = pd.DataFrame(
            {
                "price": [100.0, 500.0],
                "units_sold_monthly": [50.0, 5.0],
                "avg_rating": [4.5, 4.0],
                "return_rate_pct": [5.0, 10.0],
                "profit_margin_pct": [20.0, 45.0],
                "discount_pct": [25.0, 5.0],
                "days_in_inventory": [30.0, 200.0],
                "reorder_frequency_days": [14.0, 60.0],
            },
            index=pd.Index([0, 1], name="cluster"),
        )
        names = assign_cluster_business_names(profile)
        for name in names.values():
            assert isinstance(name, str)


class TestProjectToPcaSpace:
    def test_output_shape_is_n_by_2(self, scaled_feature_matrix):
        X_pca, pca = project_to_pca_space(scaled_feature_matrix, n_components=2)
        assert X_pca.shape == (len(scaled_feature_matrix), 2)

    def test_explained_variance_ratio_sums_to_at_most_one(self, scaled_feature_matrix):
        _, pca = project_to_pca_space(scaled_feature_matrix, n_components=2)
        assert pca.explained_variance_ratio_.sum() <= 1.0 + 1e-9

    def test_uses_explained_variance_ratio_not_explained_variance(self, scaled_feature_matrix):
        _, pca = project_to_pca_space(scaled_feature_matrix, n_components=2)
        # explained_variance_ratio_ values must be between 0 and 1
        assert all(0.0 <= r <= 1.0 for r in pca.explained_variance_ratio_)
        # explained_variance_ (raw eigenvalues) can be much larger than 1 —
        # this assertion distinguishes the two attributes
        ratios = pca.explained_variance_ratio_
        raw_var = pca.explained_variance_
        assert not np.allclose(ratios, raw_var)

    def test_deterministic_with_same_random_state(self, scaled_feature_matrix):
        X1, _ = project_to_pca_space(scaled_feature_matrix, random_state=0)
        X2, _ = project_to_pca_space(scaled_feature_matrix, random_state=0)
        assert np.allclose(np.abs(X1), np.abs(X2))  # PCA is sign-invariant

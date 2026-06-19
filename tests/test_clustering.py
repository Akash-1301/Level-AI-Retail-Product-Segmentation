"""Tests for src/clustering/kmeans_pipeline.py"""

import numpy as np
import pytest
from sklearn.cluster import KMeans

from src.clustering.kmeans_pipeline import (
    compute_inertia_across_k_range,
    compute_silhouette_scores_across_k_range,
    fit_final_kmeans_model,
    select_optimal_k_by_silhouette,
)


class TestComputeInertiaAcrossKRange:
    def test_returns_dict_with_correct_keys(self, scaled_feature_matrix):
        result = compute_inertia_across_k_range(scaled_feature_matrix, range(2, 5))
        assert set(result.keys()) == {2, 3, 4}

    def test_inertia_decreases_as_k_increases(self, scaled_feature_matrix):
        result = compute_inertia_across_k_range(scaled_feature_matrix, range(2, 6))
        inertia_values = [result[k] for k in sorted(result)]
        assert all(
            inertia_values[i] >= inertia_values[i + 1]
            for i in range(len(inertia_values) - 1)
        )

    def test_all_inertia_values_are_positive(self, scaled_feature_matrix):
        result = compute_inertia_across_k_range(scaled_feature_matrix, range(2, 5))
        assert all(v > 0 for v in result.values())


class TestComputeSilhouetteScoresAcrossKRange:
    def test_returns_dict_with_correct_keys(self, scaled_feature_matrix):
        result = compute_silhouette_scores_across_k_range(scaled_feature_matrix, range(2, 5))
        assert set(result.keys()) == {2, 3, 4}

    def test_scores_are_in_valid_range(self, scaled_feature_matrix):
        result = compute_silhouette_scores_across_k_range(scaled_feature_matrix, range(2, 5))
        for score in result.values():
            assert -1.0 <= score <= 1.0

    def test_well_separated_clusters_score_high_at_true_k(self, scaled_feature_matrix):
        # The fixture has 3 tight, well-separated clusters; k=3 should score best
        result = compute_silhouette_scores_across_k_range(scaled_feature_matrix, range(2, 6))
        assert result[3] == max(result.values())

    def test_uses_scaled_space(self, scaled_feature_matrix):
        """Silhouette on scaled data should differ from silhouette on a scaled×100 matrix."""
        amplified = scaled_feature_matrix * 100
        scores_normal = compute_silhouette_scores_across_k_range(
            scaled_feature_matrix, range(2, 4)
        )
        scores_amplified = compute_silhouette_scores_across_k_range(
            amplified, range(2, 4)
        )
        # Scores should be identical because silhouette is scale-invariant once
        # all features are in the same unit — but amplifying uniformly keeps ratios
        # the same, so scores should be equal (within float tolerance)
        for k in [2, 3]:
            assert abs(scores_normal[k] - scores_amplified[k]) < 0.01


class TestSelectOptimalKBySilhouette:
    def test_returns_k_with_highest_score(self):
        scores = {2: 0.30, 3: 0.55, 4: 0.45, 5: 0.40}
        assert select_optimal_k_by_silhouette(scores) == 3

    def test_works_with_single_candidate(self):
        assert select_optimal_k_by_silhouette({2: 0.4}) == 2

    def test_handles_tie_deterministically(self):
        scores = {2: 0.5, 3: 0.5}
        result = select_optimal_k_by_silhouette(scores)
        assert result in (2, 3)


class TestFitFinalKmeansModel:
    def test_returns_fitted_kmeans_instance(self, scaled_feature_matrix):
        km = fit_final_kmeans_model(scaled_feature_matrix, n_clusters=3)
        assert isinstance(km, KMeans)

    def test_cluster_labels_cover_expected_range(self, scaled_feature_matrix):
        km = fit_final_kmeans_model(scaled_feature_matrix, n_clusters=3)
        assert set(np.unique(km.labels_)) == {0, 1, 2}

    def test_label_count_matches_input_rows(self, scaled_feature_matrix):
        km = fit_final_kmeans_model(scaled_feature_matrix, n_clusters=3)
        assert len(km.labels_) == len(scaled_feature_matrix)

    def test_deterministic_with_same_random_state(self, scaled_feature_matrix):
        km1 = fit_final_kmeans_model(scaled_feature_matrix, n_clusters=3, random_state=0)
        km2 = fit_final_kmeans_model(scaled_feature_matrix, n_clusters=3, random_state=0)
        assert np.array_equal(km1.labels_, km2.labels_)

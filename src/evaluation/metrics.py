"""
Cluster quality metrics, profiling, and business name assignment.
"""

import logging
from typing import Tuple

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.metrics import (
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)

logger = logging.getLogger(__name__)


def calculate_clustering_quality_metrics(
    X_scaled: np.ndarray, labels: np.ndarray
) -> dict[str, float]:
    """
    Return three complementary cluster quality metrics:
    - Silhouette:          higher is better, range [-1, 1]
    - Davies-Bouldin:      lower is better, range [0, ∞)
    - Calinski-Harabasz:   higher is better, range [0, ∞)
    """
    metrics = {
        "silhouette": float(silhouette_score(X_scaled, labels)),
        "davies_bouldin": float(davies_bouldin_score(X_scaled, labels)),
        "calinski_harabasz": float(calinski_harabasz_score(X_scaled, labels)),
    }
    logger.info(
        "Cluster quality — silhouette=%.4f  davies_bouldin=%.4f  calinski_harabasz=%.1f",
        metrics["silhouette"],
        metrics["davies_bouldin"],
        metrics["calinski_harabasz"],
    )
    return metrics


def build_cluster_mean_profile(
    df: pd.DataFrame, profile_features: list[str]
) -> pd.DataFrame:
    """Compute per-cluster mean for each profiling feature."""
    profile = df.groupby("cluster")[profile_features].mean().round(2)
    logger.info(
        "Cluster profile built: %d clusters × %d features",
        profile.shape[0],
        len(profile_features),
    )
    return profile


def assign_cluster_business_names(mean_profile: pd.DataFrame) -> dict[int, str]:
    """
    Assign interpretable business names using relative rankings across clusters.

    Relative (percentile) ranking is used instead of absolute thresholds so
    names are meaningful regardless of the scale of the input data.
    """

    def pct_rank(col: str) -> pd.Series:
        return mean_profile[col].rank(pct=True)

    names: dict[int, str] = {}
    for cluster_id in mean_profile.index:
        high_margin = pct_rank("profit_margin_pct").loc[cluster_id] >= 0.6
        high_price = pct_rank("price").loc[cluster_id] >= 0.6
        high_volume = pct_rank("units_sold_monthly").loc[cluster_id] >= 0.6
        high_rating = pct_rank("avg_rating").loc[cluster_id] >= 0.6
        high_return = pct_rank("return_rate_pct").loc[cluster_id] >= 0.6
        high_discount = pct_rank("discount_pct").loc[cluster_id] >= 0.6
        slow_mover = pct_rank("days_in_inventory").loc[cluster_id] >= 0.6

        if high_margin and high_price:
            name = "Premium High-Margin"
        elif high_volume and high_discount:
            name = "Promotional Bestsellers"
        elif high_volume and not high_price:
            name = "Value Volume Drivers"
        elif slow_mover and not high_volume:
            name = "Slow Movers / At-Risk"
        elif high_return:
            name = "High-Return Problem Products"
        elif high_rating and high_margin:
            name = "Trusted Profitable Niche"
        else:
            name = f"Mixed Segment {cluster_id}"

        names[cluster_id] = name
        logger.info("Cluster %d → '%s'", cluster_id, name)

    return names


def project_to_pca_space(
    X_scaled: np.ndarray,
    n_components: int = 2,
    random_state: int = 42,
) -> Tuple[np.ndarray, PCA]:
    """
    Reduce X_scaled to n_components via PCA for visualisation.

    Returns (X_pca, fitted_pca_object).
    Use pca.explained_variance_ratio_ (not pca.explained_variance_) to get the
    fraction of variance explained — the latter gives raw eigenvalues.
    """
    pca = PCA(n_components=n_components, random_state=random_state)
    X_pca = pca.fit_transform(X_scaled)
    ratios = pca.explained_variance_ratio_  # FIX: was explained_variance_
    logger.info(
        "PCA %dD: PC1=%.1f%%  PC2=%.1f%%  total=%.1f%% variance explained",
        n_components,
        ratios[0] * 100,
        ratios[1] * 100,
        ratios.sum() * 100,
    )
    return X_pca, pca

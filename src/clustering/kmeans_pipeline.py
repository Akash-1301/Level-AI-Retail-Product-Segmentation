import logging

import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

from src.configuration.settings import K_RANGE, RANDOM_STATE

logger = logging.getLogger(__name__)


def compute_inertia_across_k_range(
    X_scaled: np.ndarray,
    k_range: range = K_RANGE,
    random_state: int = RANDOM_STATE,
) -> dict[int, float]:
    """Fit KMeans for each k and return {k: inertia}."""
    inertia_by_k: dict[int, float] = {}
    for k in k_range:
        km = KMeans(n_clusters=k, random_state=random_state, n_init=10)
        km.fit(X_scaled)
        inertia_by_k[k] = float(km.inertia_)
        logger.debug("k=%d  inertia=%.2f", k, km.inertia_)
    logger.info("Computed inertia for k in %s", list(k_range))
    return inertia_by_k


def compute_silhouette_scores_across_k_range(
    X_scaled: np.ndarray,
    k_range: range = K_RANGE,
    random_state: int = RANDOM_STATE,
) -> dict[int, float]:
    """
    Fit KMeans for each k and return {k: silhouette_score}.

    IMPORTANT: silhouette_score MUST receive X_scaled (the same space used for
    clustering), not the raw unscaled X. Silhouette is based on Euclidean
    distances — using unscaled data lets high-magnitude features like
    units_sold_monthly dominate and produces misleading scores.
    """
    scores: dict[int, float] = {}
    for k in k_range:
        km = KMeans(n_clusters=k, random_state=random_state, n_init=10)
        labels = km.fit_predict(X_scaled)
        score = silhouette_score(X_scaled, labels)  # FIX: was silhouette_score(X, labels)
        scores[k] = float(score)
        logger.debug("k=%d  silhouette=%.4f", k, score)
    logger.info(
        "Silhouette scores: %s", {k: round(v, 4) for k, v in scores.items()}
    )
    return scores


def select_optimal_k_by_silhouette(scores: dict[int, float]) -> int:
    """Return the k with the highest silhouette score."""
    best_k = max(scores, key=scores.__getitem__)
    logger.info(
        "Optimal k by silhouette: %d (score=%.4f)", best_k, scores[best_k]
    )
    return best_k


def fit_final_kmeans_model(
    X_scaled: np.ndarray,
    n_clusters: int,
    random_state: int = RANDOM_STATE,
) -> KMeans:
    """Fit and return the final KMeans model with the chosen k."""
    km = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=10)
    km.fit(X_scaled)
    logger.info(
        "Final KMeans fitted: k=%d, inertia=%.2f", n_clusters, km.inertia_
    )
    return km

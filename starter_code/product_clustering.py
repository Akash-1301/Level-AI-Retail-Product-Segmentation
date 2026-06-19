"""
AI Analyst Exercise — Exercise 3
Task: Retail Product Segmentation (Clustering)
-----------------------------------------------
Complete, production-ready implementation covering:
  Part 1  — Exploratory Data Analysis
  Part 2  — Data Cleaning & Preprocessing
  Part 3  — Bug fixes to original starter code (documented inline)
  Part 4  — Clustering & Evaluation (Elbow, Silhouette, K-Means, PCA)
  Part 5  — Cluster Interpretation & Business Insights

Bug fixes applied
-----------------
BUG 1 (silhouette on unscaled data): silhouette_score was called with X
  (raw features) instead of X_scaled. Silhouette uses Euclidean distance, so
  high-magnitude features like price and units_sold_monthly dominated the metric
  on unscaled data. Fix: always pass X_scaled.

BUG 2 (misleading heatmap colour scale): vmin=0, vmax=100 was hardcoded on the
  cluster profile heatmap. This compresses price (range ~150–600) to a single
  colour and makes avg_rating differences (3.5–4.3) invisible. Fix: remove
  vmin/vmax and normalise each row of the heatmap to [-1, 1] so relative
  differences across clusters are visible for every feature.

BUG 3 (wrong PCA attribute): pca.explained_variance_ was printed/used instead
  of pca.explained_variance_ratio_. The former gives raw eigenvalues, not the
  fraction of total variance. Fix: use pca.explained_variance_ratio_ throughout.

BUG 4 (LabelEncoder on nominal category): LabelEncoder assigns arbitrary
  integers to categories (e.g. Apparel=0, Electronics=1). In Euclidean space
  this implies Electronics is "1 unit" from Apparel and "2 units" from Grocery,
  which is meaningless. Fix: one-hot encode `category`; ordinal-encode
  `brand_tier` (Budget < Mid-range < Premium < Luxury) which does have order.

BUG 5 (print instead of logging): All output used print(), giving no timestamps
  or severity levels. Fix: replace with the logging module throughout.
"""

import logging
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

# Make src/ importable when the script is run directly from starter_code/
sys.path.insert(0, str(Path(__file__).parents[1]))

from src.clustering.kmeans_pipeline import (
    compute_inertia_across_k_range,
    compute_silhouette_scores_across_k_range,
    fit_final_kmeans_model,
    select_optimal_k_by_silhouette,
)
from src.configuration.settings import K_RANGE, PROFILE_FEATURES, RANDOM_STATE
from src.data.loader import load_product_catalog_dataset
from src.evaluation.metrics import (
    assign_cluster_business_names,
    build_cluster_mean_profile,
    calculate_clustering_quality_metrics,
    project_to_pca_space,
)
from src.feature_engineering.preprocessor import (
    build_clustering_feature_matrix,
    cap_outliers_with_iqr,
    encode_categorical_features,
    identify_physically_impossible_values,
    impute_missing_values,
    remove_physically_impossible_values,
    scale_clustering_features,
)
from src.utilities.plotting import OUTPUT_DIR, save_and_close

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%H:%M:%S",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)

DATA_PATH = Path(__file__).parents[1] / "data" / "product_catalog.csv"


# ─────────────────────────────────────────────────────────────────────────────
# PART 1 — EXPLORATORY DATA ANALYSIS
# ─────────────────────────────────────────────────────────────────────────────

def run_exploratory_data_analysis(df: pd.DataFrame) -> None:
    logger.info("=" * 60)
    logger.info("PART 1 — EXPLORATORY DATA ANALYSIS")
    logger.info("=" * 60)

    logger.info("Dataset shape: %d rows × %d columns", *df.shape)
    logger.info("Data types:\n%s", df.dtypes.to_string())
    logger.info("Descriptive statistics:\n%s", df.describe().round(2).to_string())

    missing = df.isnull().sum()
    missing_pct = (missing / len(df) * 100).round(1)
    missing_report = pd.concat(
        [missing.rename("count"), missing_pct.rename("pct")], axis=1
    )
    logger.info("Missing values:\n%s", missing_report[missing_report["count"] > 0].to_string())

    # Category distribution — electronics dominates (~29%), toys are underrepresented (~6%)
    cat_counts = df["category"].value_counts()
    logger.info("Category distribution:\n%s", cat_counts.to_string())

    plt.figure(figsize=(9, 4))
    cat_counts.plot(kind="bar", color="darkorange", edgecolor="white")
    plt.title("Product Category Distribution")
    plt.xlabel("Category")
    plt.ylabel("Count")
    plt.xticks(rotation=30, ha="right")
    save_and_close("category_dist.png")
    logger.info("Saved category_dist.png")

    # Brand tier distribution — Budget/Mid-range dominate; Luxury is sparse (~6%)
    tier_counts = df["brand_tier"].value_counts()
    logger.info("Brand tier distribution:\n%s", tier_counts.to_string())

    plt.figure(figsize=(7, 4))
    tier_counts.plot(kind="bar", color="steelblue", edgecolor="white")
    plt.title("Brand Tier Distribution")
    plt.xlabel("Brand Tier")
    plt.ylabel("Count")
    plt.xticks(rotation=0)
    save_and_close("brand_tier_dist.png")
    logger.info("Saved brand_tier_dist.png")

    # Price distribution by category
    plt.figure(figsize=(9, 4))
    sns.boxplot(data=df, x="category", y="price", hue="category", palette="Set2", legend=False)
    plt.title("Price Distribution by Category")
    plt.xticks(rotation=30, ha="right")
    save_and_close("price_by_category.png")
    logger.info("Saved price_by_category.png")

    # Correlation heatmap for key commercial features (Part 1 Task 3)
    corr_cols = ["price", "profit_margin_pct", "avg_rating", "return_rate_pct",
                 "units_sold_monthly", "discount_pct", "num_reviews"]
    corr_matrix = df[corr_cols].corr()
    plt.figure(figsize=(8, 6))
    sns.heatmap(
        corr_matrix,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        center=0,
        vmin=-1,
        vmax=1,
        square=True,
    )
    plt.title("Feature Correlation Heatmap")
    save_and_close("correlation_heatmap.png")
    logger.info("Saved correlation_heatmap.png")

    # Outlier identification via boxplots (Part 1 Task 4)
    numeric_cols = ["price", "units_sold_monthly", "num_reviews",
                    "return_rate_pct", "avg_rating"]
    fig, axes = plt.subplots(1, len(numeric_cols), figsize=(14, 4))
    for ax, col in zip(axes, numeric_cols):
        ax.boxplot(df[col].dropna(), orientation="vertical", patch_artist=True,
                   boxprops=dict(facecolor="lightcoral", color="darkred"))
        ax.set_title(col, fontsize=9)
        ax.tick_params(axis="x", labelbottom=False)
    plt.suptitle("Outlier Overview (pre-cleaning)", y=1.02)
    save_and_close("outlier_overview.png")
    logger.info("Saved outlier_overview.png")


# ─────────────────────────────────────────────────────────────────────────────
# PART 2 — DATA CLEANING & PREPROCESSING
# ─────────────────────────────────────────────────────────────────────────────

def run_data_cleaning(df: pd.DataFrame) -> pd.DataFrame:
    logger.info("=" * 60)
    logger.info("PART 2 — DATA CLEANING & PREPROCESSING")
    logger.info("=" * 60)

    # Step 1: identify and report physically impossible values
    impossible_counts = identify_physically_impossible_values(df)
    logger.info("Physically impossible value counts: %s", impossible_counts)

    # Step 2: remove rows with impossible values
    df_clean = remove_physically_impossible_values(df)

    # Step 3: IQR capping on price and units_sold_monthly
    # Approach: winsorise at 1.5×IQR fences rather than removing outliers outright.
    # This preserves all rows (important for a 1200-row dataset) while limiting
    # the leverage of extreme values on centroid positions.
    # Trade-off: a $49k product is capped to ~$769, losing its premium signal.
    # Alternative considered: log-transform price — rejected because it changes
    # the unit and makes cluster profiles harder to interpret commercially.
    df_clean = cap_outliers_with_iqr(df_clean)

    # Step 4: impute missing values
    # avg_rating / discount_pct / profit_margin_pct: median chosen over mean
    # because all three columns have mild right skew and/or outliers that would
    # inflate the mean. Median is a more robust central tendency estimate.
    df_clean = impute_missing_values(df_clean)
    logger.info(
        "Nulls remaining after imputation: %d", df_clean.isnull().sum().sum()
    )

    # Step 5: encode categoricals
    # brand_tier → ordinal (Budget=0, Mid-range=1, Premium=2, Luxury=3)
    # category  → one-hot (drop_first=True to avoid multicollinearity)
    df_clean = encode_categorical_features(df_clean)

    logger.info(
        "Preprocessing complete: %d rows × %d columns", *df_clean.shape
    )
    return df_clean


# ─────────────────────────────────────────────────────────────────────────────
# PART 4 — CLUSTERING & EVALUATION
# ─────────────────────────────────────────────────────────────────────────────

def run_clustering_and_evaluation(df_clean: pd.DataFrame) -> pd.DataFrame:
    logger.info("=" * 60)
    logger.info("PART 4 — CLUSTERING & EVALUATION")
    logger.info("=" * 60)

    X, feature_cols = build_clustering_feature_matrix(df_clean)
    logger.info("Clustering features (%d): %s", len(feature_cols), feature_cols)

    X_scaled, _ = scale_clustering_features(X)

    # Elbow method
    inertia_by_k = compute_inertia_across_k_range(X_scaled, K_RANGE, RANDOM_STATE)
    plt.figure(figsize=(8, 4))
    plt.plot(list(inertia_by_k.keys()), list(inertia_by_k.values()), marker="o", color="teal")
    plt.xlabel("Number of Clusters (k)")
    plt.ylabel("Inertia (within-cluster sum of squares)")
    plt.title("Elbow Method — Optimal k Selection")
    save_and_close("elbow_plot.png")
    logger.info("Saved elbow_plot.png")

    # Silhouette scores — computed on X_scaled (FIX for BUG 1)
    silhouette_by_k = compute_silhouette_scores_across_k_range(X_scaled, K_RANGE, RANDOM_STATE)

    plt.figure(figsize=(8, 4))
    plt.plot(
        list(silhouette_by_k.keys()),
        list(silhouette_by_k.values()),
        marker="s",
        color="darkorchid",
    )
    plt.xlabel("Number of Clusters (k)")
    plt.ylabel("Silhouette Score")
    plt.title("Silhouette Score by k (higher = better-separated clusters)")
    save_and_close("silhouette_scores.png")
    logger.info("Saved silhouette_scores.png")

    best_k = select_optimal_k_by_silhouette(silhouette_by_k)
    logger.info("Selected k=%d", best_k)

    # Final KMeans
    final_km = fit_final_kmeans_model(X_scaled, best_k, RANDOM_STATE)
    df_clean = df_clean.copy()
    df_clean["cluster"] = final_km.labels_

    cluster_sizes = df_clean["cluster"].value_counts().sort_index()
    logger.info("Cluster sizes:\n%s", cluster_sizes.to_string())

    # Quality metrics
    quality = calculate_clustering_quality_metrics(X_scaled, final_km.labels_)

    # PCA visualisation — uses explained_variance_ratio_ (FIX for BUG 3)
    X_pca, pca = project_to_pca_space(X_scaled, n_components=2, random_state=RANDOM_STATE)

    plt.figure(figsize=(9, 6))
    scatter = plt.scatter(
        X_pca[:, 0],
        X_pca[:, 1],
        c=df_clean["cluster"],
        cmap="tab10",
        alpha=0.65,
        s=18,
        edgecolors="none",
    )
    plt.colorbar(scatter, label="Cluster")
    # FIX BUG 3: use explained_variance_ratio_, not explained_variance_
    pc1_var = pca.explained_variance_ratio_[0] * 100
    pc2_var = pca.explained_variance_ratio_[1] * 100
    plt.xlabel(f"PC1 ({pc1_var:.1f}% variance)")
    plt.ylabel(f"PC2 ({pc2_var:.1f}% variance)")
    plt.title(f"Product Clusters — PCA Projection (k={best_k})")
    save_and_close("pca_clusters.png")
    logger.info("Saved pca_clusters.png")

    return df_clean


# ─────────────────────────────────────────────────────────────────────────────
# PART 5 — CLUSTER INTERPRETATION & BUSINESS INSIGHTS
# ─────────────────────────────────────────────────────────────────────────────

def run_cluster_interpretation(df_clean: pd.DataFrame) -> None:
    logger.info("=" * 60)
    logger.info("PART 5 — CLUSTER INTERPRETATION & BUSINESS INSIGHTS")
    logger.info("=" * 60)

    mean_profile = build_cluster_mean_profile(df_clean, PROFILE_FEATURES)
    logger.info("Cluster mean profile:\n%s", mean_profile.to_string())

    # Cluster heatmap — FIX BUG 2: removed hardcoded vmin=0 / vmax=100.
    # Each row (feature) is z-score normalised so the colour shows relative
    # variation across clusters, not absolute magnitude. This makes price
    # differences (150–600) and rating differences (3.5–4.3) equally visible.
    normalised_profile = mean_profile.T.apply(
        lambda row: (row - row.mean()) / (row.std() + 1e-9), axis=1
    )
    plt.figure(figsize=(10, 5))
    sns.heatmap(
        normalised_profile,
        annot=mean_profile.T.values,     # show actual means as annotations
        fmt=".1f",
        cmap="YlOrRd",
        # FIX BUG 2: no hardcoded vmin/vmax — auto-scale per normalised values
    )
    plt.title("Cluster Profile Heatmap (colour = z-score, annotation = mean value)")
    save_and_close("cluster_heatmap.png")
    logger.info("Saved cluster_heatmap.png")

    business_names = assign_cluster_business_names(mean_profile)

    logger.info("=" * 60)
    logger.info("BUSINESS CLUSTER SUMMARY")
    logger.info("=" * 60)
    for cluster_id, name in sorted(business_names.items()):
        row = mean_profile.loc[cluster_id]
        logger.info(
            "Cluster %d — '%s' | price=$%.0f  margin=%.1f%%  rating=%.2f"
            "  return=%.1f%%  units/mo=%.0f",
            cluster_id,
            name,
            row["price"],
            row["profit_margin_pct"],
            row["avg_rating"],
            row["return_rate_pct"],
            row["units_sold_monthly"],
        )

    logger.info("-" * 60)
    logger.info("STRATEGIC RECOMMENDATIONS")
    logger.info("  Promotional candidates: clusters with high volume + high discount")
    logger.info("  Inventory review needed: clusters with high days_in_inventory + low volume")
    logger.info("  Protect margin: clusters with high profit_margin_pct + high avg_rating")
    logger.info("  Quality investigation: clusters with high return_rate_pct")

    logger.info("-" * 60)
    logger.info("K-MEANS LIMITATIONS & ALTERNATIVES")
    logger.info(
        "  1. Assumes spherical clusters of equal size — poorly suited to elongated "
        "or irregular shapes in this dataset."
    )
    logger.info(
        "  2. Sensitive to the initialisation and chosen k; silhouette is one signal "
        "but the elbow should be inspected visually."
    )
    logger.info(
        "  3. One-hot dummy features (category) dilute numeric feature contributions "
        "because each dummy carries 1 unit of variance vs. continuous features."
    )
    logger.info(
        "  Alternatives: DBSCAN (handles noise/outliers, no fixed k), "
        "Gaussian Mixture Models (soft assignments, elliptical clusters), "
        "Agglomerative Hierarchical Clustering (interpretable dendrogram, "
        "no k assumption required)."
    )

    # Save labelled dataset
    output_csv = OUTPUT_DIR / "products_with_clusters.csv"
    df_clean.to_csv(output_csv, index=False)
    logger.info("Saved labelled dataset to %s", output_csv)


# ─────────────────────────────────────────────────────────────────────────────
# MAIN ENTRYPOINT
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    logger.info("Starting retail product segmentation pipeline")
    logger.info("Output directory: %s", OUTPUT_DIR)

    df = load_product_catalog_dataset(DATA_PATH)
    run_exploratory_data_analysis(df)
    df_clean = run_data_cleaning(df)
    df_labelled = run_clustering_and_evaluation(df_clean)
    run_cluster_interpretation(df_labelled)

    logger.info("Pipeline complete. All plots saved to outputs/")


if __name__ == "__main__":
    main()

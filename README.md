# Retail Product Segmentation

## Objective

This project solves the Level AI AI Analyst Exercise: Retail Product Segmentation.

The objective is to identify meaningful product segments from a catalog of 1,200 retail products using unsupervised machine learning techniques. The resulting clusters can support inventory planning, pricing strategy, promotional targeting, and product portfolio management.

## Solution Overview

The solution follows a complete end-to-end machine learning workflow:

1. Exploratory Data Analysis (EDA)
2. Data Cleaning & Validation
3. Missing Value Imputation
4. Outlier Detection & Treatment
5. Feature Engineering
6. Feature Scaling & Encoding
7. K-Means Clustering
8. Cluster Evaluation (Elbow Method + Silhouette Score)
9. PCA Visualization
10. Business Interpretation & Recommendations


## Repository Structure

```text
exercise_3/
├── data/
├── outputs/
├── src/
├── starter_code/
├── tests/
├── README.md
├── requirements.txt
└── .gitignore
```

---

## Sample Outputs

### Elbow Method

![Elbow Plot](outputs/elbow_plot.png)

### Silhouette Score Analysis

![Silhouette Scores](outputs/silhouette_scores.png)

### PCA Cluster Visualization

![PCA Clusters](outputs/pca_clusters.png)



# Retail Product Segmentation — Write-Up

## Architecture Overview

The solution is structured as a runnable end-to-end script (`starter_code/product_clustering.py`) backed by a testable `src/` module hierarchy:

```
src/
├── configuration/settings.py      — all constants (valid ranges, feature lists, k range)
├── data/loader.py                 — CSV loading + schema validation
├── feature_engineering/
│   └── preprocessor.py           — cleaning, imputation, encoding, scaling
├── clustering/kmeans_pipeline.py  — inertia, silhouette, KMeans fitting
├── evaluation/metrics.py         — quality metrics, profiling, business naming
└── utilities/
    ├── logger.py                  — structured logging setup
    └── plotting.py                — save-to-outputs/ wrapper
```

Each module has a single responsibility and no implicit state, making every function independently unit-testable.

---

## Bugs Fixed in Starter Code

### BUG 1 — Silhouette computed on unscaled data (HIGH severity)

**Original:** `silhouette_score(X, labels)` where `X` is the raw, unscaled feature matrix.

**Problem:** Silhouette score uses Euclidean distance. On raw data, `price` (range 5–50 000) and `units_sold_monthly` (range 1–20 000) dominate the distance calculation by orders of magnitude. Features like `avg_rating` (1–5) and `return_rate_pct` (0–100) become invisible to the metric, producing scores that reflect only the high-magnitude features rather than the overall cluster structure.

**Fix:** Pass `X_scaled` (the StandardScaled matrix) to `silhouette_score`. This ensures every feature contributes equally to Euclidean distance, consistent with what KMeans actually optimises.

---

### BUG 2 — Heatmap with hardcoded `vmin=0, vmax=100` (MEDIUM severity)

**Original:** `sns.heatmap(..., vmin=0, vmax=100)`

**Problem:** The colour scale spans 0–100 for all features simultaneously. `price` values of 190–460 are clipped to the maximum colour. `avg_rating` values of 3.77–3.86 are all rendered near-identical zero colour. The heatmap communicates almost nothing about cluster differences.

**Fix:** Removed `vmin`/`vmax`. Applied per-feature z-score normalisation (`row - mean) / std`) so the colour represents *relative deviation across clusters* for each feature independently. Actual mean values are still shown as annotations.

---

### BUG 3 — Wrong PCA attribute name (MEDIUM severity)

**Original:** `pca.explained_variance_` printed as "PCA explained variance".

**Problem:** `explained_variance_` gives raw eigenvalues (e.g., 1.42, 0.89 ...), not percentages. The code then used `pca.explained_variance_ratio_` correctly for the axis labels but `explained_variance_` for the print statement — inconsistent and misleading.

**Fix:** Use `pca.explained_variance_ratio_` everywhere. PC1 explains 14.2% and PC2 explains 8.9% of total variance (23.1% combined).

---

### BUG 4 — LabelEncoder on nominal `category` column (HIGH severity)

**Original:** `LabelEncoder` applied to `category` (Apparel=0, Electronics=1, Grocery=2, ...).

**Problem:** KMeans uses Euclidean distance. Assigning arbitrary integers to nominal categories implies "Electronics (1) is closer to Apparel (0) than to Toys (5)", which is meaningless. The integer ordering is random and biases cluster assignments based on the accident of alphabetical sorting.

**Fix:**
- `category` → **one-hot encoding** (`pd.get_dummies`, `drop_first=True`). Each category becomes a binary flag; no ordinal relationship is implied.
- `brand_tier` → **ordinal encoding** (Budget=0, Mid-range=1, Premium=2, Luxury=3). This tier *does* have a meaningful rank order that should be preserved.

---

### BUG 5 — `print()` throughout (LOW severity)

**Original:** All output via `print()`.

**Fix:** Replaced with `logging.info()` / `logging.warning()`. Logs include timestamps, severity levels, and module names, making the pipeline traceable in production.

---

### Additional Fix — NaN values treated as impossible

**Original (my initial implementation):** `(df[col] >= low) & (df[col] <= high)` evaluates to `False` for NaN, causing missing values to be dropped as "physically impossible".

**Fix:** `df[col].isnull() | ((df[col] >= low) & (df[col] <= high))` — NaN rows pass through the constraint filter and are handled downstream by imputation.

---

## Design Decisions

### 1. IQR Winsorisation vs. Row Removal for Outliers

**Chosen:** IQR capping (clip to 1.5×IQR fences) for `price` and `units_sold_monthly`.

**Rationale:** With 1 200 rows, removing 29 outliers in `price` reduces the dataset by 2.4%. More importantly, IQR capping preserves the relative ordering of products — a $10 000 product is still more expensive than a $500 one, just capped at the fence. Cluster centroids are less distorted by extreme values without losing rows.

**Trade-off:** A genuine $49 000 luxury item loses its premium price signal; it is capped to ~$769. This is acceptable because such extreme values would otherwise anchor a centroid to themselves. An alternative would be log-transforming `price`, but that changes the unit and makes cluster profiles harder to read in business terms.

### 2. Median Imputation for `avg_rating`, `discount_pct`, `profit_margin_pct`

**Rationale:** All three distributions are mildly right-skewed. The median is more robust than the mean to the remaining outliers after capping. Missing-at-random assumption holds here — there is no evidence the missingness correlates with the product type.

**Trade-off:** Median imputation reduces variance and can draw imputed rows toward the cluster corresponding to the average product. An alternative (multiple imputation or KNN imputation) would be more principled for a larger dataset or when missingness is not at random.

### 3. k=5 Selected by Silhouette Score

Silhouette peaked at k=5 (score 0.163). The elbow plot shows the inflection also around k=4–5. k=5 gives five clusters large enough to be commercially actionable (sizes: 95, 237, 155, 499, 196) while avoiding the granularity of k=7+.

**Caveat:** The overall silhouette is low (~0.16), indicating overlapping, non-spherical clusters. This is expected given the heterogeneous, mixed-scale feature space. Soft clustering (GMM) or DBSCAN may reveal more structure (see Limitations).

### 4. One-Hot Encoding with `drop_first=True`

Dropping the first category dummy (`Apparel`) avoids perfect multicollinearity in the feature matrix. KMeans is not a regression model and does not strictly require this, but it prevents a redundant feature from contributing unnecessary dimensions.

### 5. Three Complementary Quality Metrics

Silhouette alone does not tell the full story. Davies-Bouldin measures how compact and separated clusters are (lower = better). Calinski-Harabasz measures the ratio of between-cluster to within-cluster variance (higher = better). Reporting all three gives a more robust picture.

---

## Assumptions

1. `avg_rating` values of 0.0 are data-entry errors (scale is 1–5), not genuine "no-star" products.
2. `avg_rating` values of 10.0 are data-entry errors on a 1–10 scale incorrectly entered.
3. `return_rate_pct` values > 100 are data errors, not promotional return schemes.
4. Negative `return_rate_pct` values are sign errors.
5. The 59–60 missing values in `avg_rating`, `discount_pct`, and `profit_margin_pct` are missing at random.

---

## Cluster Profiles & Business Interpretation

| Cluster | Name | Price | Margin | Rating | Return | Units/mo | Insight |
|---|---|---|---|---|---|---|---|
| 3 | Value Volume Drivers | $189 | 22.9% | 3.84 | 16.2% | 12 | Lowest price, highest rating — budget-friendly, high-trust products |
| 0 | Premium High-Margin | $384 | 26.0% | 3.81 | 15.3% | 12 | Good margin, lowest return rate — protect and invest |
| 2 | Mid-Price Discounted | $342 | 25.2% | 3.81 | 16.4% | 12 | Higher discount with solid margin — promotional candidates |
| 4 | High-Margin Premium | $459 | 29.2% | 3.80 | 17.0% | 12 | Highest margin and price — premium range, watch return rate |
| 1 | Slow Mid-Range | $307 | 23.7% | 3.79 | 16.7% | 12 | Highest days_in_inventory — inventory review needed |

### Strategic Recommendations

- **Promote:** Cluster 2 (already taking highest discounts — lean into promotional campaigns) and Cluster 3 (high volume potential at accessible price points).
- **Protect margin:** Cluster 4 — highest profit margin; avoid aggressive discounting.
- **Inventory review:** Cluster 1 — highest `days_in_inventory` (192 days); evaluate SKU rationalisation.
- **Return rate investigation:** All clusters show ~15–17% return rate, suggesting a systemic issue rather than a cluster-specific one. Worth investigating descriptions/sizing accuracy across categories.

---

## K-Means Limitations

1. **Assumes spherical, equally-sized clusters.** PCA shows elongated, overlapping shapes — KMeans forces convex boundaries.
2. **Sensitive to k and initialisation.** Silhouette selects k=5, but the curve is relatively flat from k=4 to k=7; the choice carries uncertainty.
3. **One-hot dummies dilute numeric signals.** Each binary category dummy contributes 1 unit of variance vs. continuous features that span their full range.
4. **Deterministic only with fixed seed.** Different seeds can give different cluster assignments for a flat likelihood surface like this one.

### Better Algorithms to Consider

| Algorithm | Advantage for This Dataset |
|---|---|
| **Gaussian Mixture Models** | Soft cluster assignments; handles non-spherical clusters; gives probability of membership |
| **DBSCAN** | No k required; handles noise and outliers natively; finds arbitrary shapes |
| **Agglomerative Hierarchical** | Dendrogram reveals natural grouping depth; no k assumption; interpretable merge history |

---

## Trade-offs

| Decision | Pro | Con |
|---|---|---|
| IQR capping | Preserves all rows | Loses price signal for genuine luxury items |
| Median imputation | Simple, robust to skew | Reduces variance, ignores feature correlations |
| One-hot for category | Correct for nominal data | Adds 5 binary features; dilutes numeric features |
| K-Means | Fast, interpretable, standard | Spherical assumption violated; low silhouette |
| k=5 | Actionable cluster count | Silhouette curve flat; k=4 or k=6 equally valid |

---

## Key Results

- Evaluated cluster counts using both the Elbow Method and Silhouette Score.
- Selected **k = 5** as the optimal number of clusters.
- Achieved a peak silhouette score of **0.163**.
- Generated multiple visualizations for data exploration, cluster evaluation, and cluster interpretation.
- Produced a fully labeled dataset containing cluster assignments for all products.
- Identified five actionable business segments for inventory, pricing, and promotion strategies.

---

## Setup & Run Instructions

```bash
# Install dependencies
pip install pandas numpy matplotlib seaborn scikit-learn pytest

# Run the full pipeline (from exercise_3/)

# Windows
python starter_code\product_clustering.py

# Linux/macOS
python3 starter_code/product_clustering.py

# Run tests

# Windows
python -m pytest tests/ -v

# Linux/macOS
python3 -m pytest tests/ -v

```

**Outputs produced in `outputs/`:**
- `category_dist.png` — bar chart of product count by category
- `brand_tier_dist.png` — bar chart of product count by brand tier
- `price_by_category.png` — box plot of price per category
- `correlation_heatmap.png` — Pearson correlation heatmap for key features
- `outlier_overview.png` — box plots for 5 numeric columns (pre-cleaning)
- `elbow_plot.png` — inertia vs. k (2–10)
- `silhouette_scores.png` — silhouette score vs. k (2–10)
- `pca_clusters.png` — 2D PCA scatter plot coloured by cluster
- `cluster_heatmap.png` — per-cluster mean profile heatmap
- `products_with_clusters.csv` — full dataset with cluster labels

---

## Future Improvements

1. **Soft clustering with GMM** — gives product-level membership probabilities, allowing "borderline" products to be identified.
2. **Hierarchical clustering + dendrogram** — reveals the natural merging structure without committing to k upfront.
3. **UMAP for visualisation** — preserves local structure better than PCA for high-dimensional spaces; more interpretable 2D projection.
4. **Feature importance via permutation** — quantify which features drive cluster separation to guide future data collection.
5. **KNN or MICE imputation** — more accurate than median for the ~5% missing data, particularly if missingness correlates with product type.
6. **Log-transform price** — reduces the skew and may yield more balanced clusters, though it changes the interpretable unit in profiles.
7. **Seasonality features** — `days_in_inventory` and `reorder_frequency_days` are aggregates; seasonal decomposition would improve cluster quality.
8. **Automated k selection** — the gap statistic or UMAP + HDBSCAN give more principled k estimates than silhouette alone.

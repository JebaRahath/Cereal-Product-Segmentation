# Cereal Product Segmentation Using Unsupervised Machine Learning

An end-to-end unsupervised machine learning project that segments **74 breakfast cereals** based on their nutritional profiles using **K-Means**, **Agglomerative Hierarchical Clustering**, and **DBSCAN**, built from `dataset/cereal.csv`.

---

## Project Objectives

1. Perform thorough exploratory data analysis (EDA) and preprocessing on `dataset/cereal.csv`, including investigating and handling the sentinel `-1` value in `Sugars`.
2. Standardize nutritional features (`Calories`, `Protein (g)`, `Fat`, `Sugars`, `Vitamins and Minerals`) using `StandardScaler` while preserving `Cereal Name` and `Manufacturer` for cluster profiling.
3. Implement and evaluate:
   - **K-Means Clustering** (initial $K=2$, Elbow & Silhouette analysis, final $K=4$ model).
   - **Hierarchical Clustering** (Euclidean distance, Ward linkage, SciPy dendrogram with cut-off threshold, and both SciPy `fcluster` and Scikit-learn `AgglomerativeClustering` implementations).
   - **DBSCAN Clustering** (grid search across `eps` and `min_samples`, valid non-noise Silhouette scoring, cluster profiling, and outlier/noise analysis).
4. Compare all three algorithms quantitatively and visually using 2D PCA projections.

---

## Project Structure

```text
Cereal-Product-Segmentation/
├── dataset/
│   └── cereal.csv                        # Original dataset (74 cereals, 7 columns)
├── instructions/                         # Supplied problem statements & walkthrough PDFs
├── notebooks/
│   └── cereal_segmentation.ipynb         # Complete, executed analysis notebook
├── results/                              # Exported CSV tables and cluster profiles
│   ├── algorithm_comparison_summary.csv
│   ├── cereal_clusters_all_methods.csv
│   ├── dataset_summary.csv
│   ├── dbscan_cluster_profiles.csv
│   ├── dbscan_grid_search.csv
│   ├── dbscan_noise_cereals.csv
│   ├── hierarchical_cluster_profiles.csv
│   └── kmeans_cluster_profiles.csv
├── visualizations/                       # Saved high-resolution plots (PNG)
│   ├── 01_feature_distributions.png
│   ├── 02_correlation_heatmap.png
│   ├── 03_kmeans_elbow_silhouette.png
│   ├── 04_kmeans_clusters_pca.png
│   ├── 04b_kmeans_profiles.png
│   ├── 05_hierarchical_dendrogram.png
│   ├── 06_hierarchical_clusters_pca.png
│   ├── 07_dbscan_clusters_pca.png
│   └── 08_model_comparison_pca.png
├── requirements.txt
└── README.md
```

---

## Installation & Execution

1. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

2. **Run the notebook interactively or via CLI**:
   ```bash
   jupyter nbconvert --to notebook --execute --inplace notebooks/cereal_segmentation.ipynb
   ```
   Or open `notebooks/cereal_segmentation.ipynb` in Jupyter / VS Code and run all cells from top to bottom. All paths resolve automatically relative to the project root.

---

## Key Preprocessing Decisions

- **Handling `Sugars = -1`**: Row 54 (`Quaker_Oatmeal`, Quaker Oats) contains `Sugars = -1`, a sentinel code for missing data in the original dataset. It is converted to `NaN` and imputed with `0.0` g because `Quaker_Oatmeal` is plain unsweetened rolled oats (consistent with `Cream_of_Wheat_(Quick)`, `Shredded_Wheat`, `Puffed_Wheat`, and `Puffed_Rice`).
- **Feature Scaling**: All 5 numerical nutritional features are standardized with `StandardScaler` (zero mean, unit variance) so `Calories` and `Vitamins and Minerals` do not dominate Euclidean distance calculations.

---

## Summary of Results

| Algorithm | Clusters Found | Noise Points | Cluster Sizes | Silhouette Score | Outlier Detection |
| :--- | :---: | :---: | :--- | :---: | :--- |
| **K-Means ($K=4$)** | 4 | 0 | `{0: 31, 1: 6, 2: 23, 3: 14}` | `0.3236` | No |
| **Hierarchical (Ward, $K=4$)** | 4 | 0 | `{0: 18, 1: 21, 2: 6, 3: 29}` | `0.2898` | No |
| **DBSCAN (`eps=1.50`, `min_samples=4`)** | 2 | 12 | `{-1: 12, 0: 58, 1: 4}` | `0.4510` *(non-noise)* | Yes (`-1` label) |

- **Most Interpretable Full Segmentation**: **K-Means ($K=4$)** clearly separates *Low-Calorie/Low-Sugar* (31), *High-Sugar/Low-Protein* (23), *Higher-Protein/Higher-Fat* (14), and *100%-Vitamin Fortified* (6) cereals, achieving a higher full-dataset Silhouette score (`0.3236`) than Hierarchical Clustering (`0.2898`).
- **Best Outlier/Niche Detection**: **DBSCAN** isolates 12 nutritionally distinct cereals as noise (`-1`), including high-protein cereals (*Cheerios*, *Special K*, *Quaker_Oatmeal*), low-calorie bran/puffed grains (*All-Bran with Extra Fiber*, *Puffed Rice*), high-fat (*100% Natural Bran*), and high-calorie (*Mueslix Crispy Blend*).

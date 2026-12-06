import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (
    silhouette_score,
    adjusted_rand_score,
    normalized_mutual_info_score,
    homogeneity_score,
    completeness_score,
    accuracy_score
)


def main():
    data = load_breast_cancer(as_frame=True)
    x = data.data
    y_true = data.target.values

    print("Wisconsin Breast Cancer Dataset - K-Means Clustering")
    print(f"Dataset shape: {x.shape}")
    print(f"Missing values: {x.isnull().sum().sum()}")

    scaler = StandardScaler()
    x_scaled = scaler.fit_transform(x)

    kmeans = KMeans(n_clusters=2, n_init=10, random_state=42)
    cluster_labels = kmeans.fit_predict(x_scaled)

    centroids_scaled = kmeans.cluster_centers_
    centroids_original = scaler.inverse_transform(centroids_scaled)
    centroids_df = pd.DataFrame(centroids_original, columns=data.feature_names)
    centroids_df.index = ["Cluster 0", "Cluster 1"]

    print("\nCluster Centroids (first 6 features in original scale):")
    print(centroids_df.iloc[:, :6].round(4))

    comparison_table = pd.crosstab(
        pd.Series(y_true, name="Actual Diagnosis").map(dict(enumerate(data.target_names))),
        pd.Series(cluster_labels, name="K-Means Cluster")
    )
    print("\nCluster vs Actual Diagnosis Crosstab:")
    print(comparison_table)

    acc_direct = accuracy_score(y_true, cluster_labels)
    acc_swapped = accuracy_score(y_true, 1 - cluster_labels)
    aligned_accuracy = max(acc_direct, acc_swapped)

    sil_score = silhouette_score(x_scaled, cluster_labels)
    ari = adjusted_rand_score(y_true, cluster_labels)
    nmi = normalized_mutual_info_score(y_true, cluster_labels)
    homogeneity = homogeneity_score(y_true, cluster_labels)
    completeness = completeness_score(y_true, cluster_labels)

    print("\nClustering Performance Analysis:")
    print(f"Silhouette Score         : {sil_score:.4f}")
    print(f"Adjusted Rand Index (ARI): {ari:.4f}")
    print(f"Normalized Mutual Info   : {nmi:.4f}")
    print(f"Homogeneity              : {homogeneity:.4f}")
    print(f"Completeness             : {completeness:.4f}")
    print(f"Aligned Cluster Accuracy : {aligned_accuracy:.4f} ({aligned_accuracy * 100:.2f}%)")

    pca = PCA(n_components=2, random_state=42)
    x_pca = pca.fit_transform(x_scaled)
    centroids_pca = pca.transform(centroids_scaled)

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    for cluster_id, color in zip([0, 1], ["steelblue", "darkorange"]):
        mask = cluster_labels == cluster_id
        axes[0].scatter(
            x_pca[mask, 0], x_pca[mask, 1],
            c=color, alpha=0.65, edgecolors="k", s=40, label=f"Cluster {cluster_id}"
        )
    axes[0].scatter(
        centroids_pca[:, 0], centroids_pca[:, 1],
        c="red", marker="X", s=220, edgecolors="black", linewidths=1.5, label="Centroids"
    )
    axes[0].set_title(f"K-Means Clusters (Silhouette = {sil_score:.3f})")
    axes[0].set_xlabel("PCA Component 1")
    axes[0].set_ylabel("PCA Component 2")
    axes[0].legend()
    axes[0].grid(True, linestyle="--", alpha=0.4)

    for label_id, color in zip([0, 1], ["crimson", "seagreen"]):
        mask = y_true == label_id
        axes[1].scatter(
            x_pca[mask, 0], x_pca[mask, 1],
            c=color, alpha=0.65, edgecolors="k", s=40, label=data.target_names[label_id]
        )
    axes[1].set_title(f"Actual Diagnosis Labels (ARI = {ari:.3f})")
    axes[1].set_xlabel("PCA Component 1")
    axes[1].set_ylabel("PCA Component 2")
    axes[1].legend()
    axes[1].grid(True, linestyle="--", alpha=0.4)

    plt.suptitle("K-Means Clustering vs Actual Labels (2D PCA Projection)", fontsize=13)
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()

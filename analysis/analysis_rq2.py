import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

import analysis.data_modelling as dm


def run_kmeans_government_size(df_clean: pd.DataFrame, k: int = 3, iterations: int = 10) -> pd.DataFrame:
    gov_df = dm.government_size_indicators(df_clean)
    gov_std = dm.standardize_government_size_indicators(gov_df)

    x = gov_std[["government_spending", "tax_burden"]].values
    if k < 1 or k > len(x):
        raise ValueError("k must be between 1 and the number of observations.")

    cluster_centers = x[:k].copy()

    for _ in range(iterations):
        clusters = []

        for point in x:
            distances = []
            for center in cluster_centers:
                distances.append(np.linalg.norm(point - center))
            clusters.append(distances.index(min(distances)))

        clusters = np.array(clusters)

        for i in range(k):
            cluster_points = x[clusters == i]
            if len(cluster_points) > 0:
                cluster_centers[i] = cluster_points.mean(axis=0)

    result = gov_std.copy()
    result["cluster"] = clusters
    return result


def name_clusters(df_clustered: pd.DataFrame) -> pd.DataFrame:
    cluster_means = (
        df_clustered
        .groupby("cluster")[["government_spending", "tax_burden"]]
        .mean()
    )

    cluster_means["overall"] = (cluster_means["government_spending"] + cluster_means["tax_burden"]) / 2
    ordered = cluster_means["overall"].sort_values().index.tolist()

    if len(ordered) == 1:
        labels = ["Government size cluster"]
    elif len(ordered) == 2:
        labels = ["Small government size", "Large government size"]
    elif len(ordered) == 3:
        labels = ["Small government size", "Medium government size", "Large government size"]
    elif len(ordered) == 4:
        labels = [
            "Very small government size",
            "Small government size",
            "Large government size",
            "Very large government size",
        ]
    elif len(ordered) == 5:
        labels = [
            "Very small government size",
            "Small government size",
            "Medium government size",
            "Large government size",
            "Very large government size",
        ]
    else:
        labels = [f"Government size cluster {i + 1}" for i in range(len(ordered))]

    mapping = {cluster_id: labels[idx] for idx, cluster_id in enumerate(ordered)}

    df_named = df_clustered.copy()
    df_named["cluster_name"] = df_named["cluster"].map(mapping)
    return df_named


def summarize_clusters(df_clustered: pd.DataFrame) -> pd.DataFrame:
    return (
        df_clustered
        .groupby("cluster_name")[["government_spending", "tax_burden"]]
        .mean()
        .reset_index()
    )


def plot_kmeans_clusters(df_clustered: pd.DataFrame):
    plt.figure(figsize=(8, 5))
    ax = sns.scatterplot(
        data=df_clustered,
        x="government_spending",
        y="tax_burden",
        hue="cluster_name",
        s=40,
    )
    ax.set_title("Clusters of Government Size Based on Spending and Tax Burden", fontsize=10)
    ax.set_xlabel("Government spending", fontsize=9)
    ax.set_ylabel("Tax burden", fontsize=9)
    ax.tick_params(axis="both", labelsize=8)
    ax.legend(title="Cluster", fontsize=8, title_fontsize=8)
    plt.tight_layout()
    return ax

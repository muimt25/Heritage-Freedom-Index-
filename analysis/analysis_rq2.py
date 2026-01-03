import numpy as np
import pandas as pd
import plotly.express as px

# Import the main data modelling module with data structure and data cleaning functions
import analysis.data_modelling as dm

# Analysis
def run_kmeans_government_size(df_clean: pd.DataFrame, k: int = 3, iterations: int = 10) -> pd.DataFrame:

    # Runs k-means clustering on standardized government-size indicators.
    gov_df = dm.government_size_indicators(df_clean) # Extracts government-size indicators from cleaned dataset
    gov_std = dm.standardize_government_size_indicators(gov_df) # Standardize indicators

    x = gov_std[["government_spending", "tax_burden"]].values # Numeric matrix function for clustering
    cluster_centers = x[:k].copy() # Initialize cluster centers using first k observations

    for _ in range(iterations): # Assigns observations to the nearest cluster and update centers
        clusters = []

        for point in x:
            distances = []
            for center in cluster_centers:
                distances.append(np.linalg.norm(point - center))
            clusters.append(distances.index(min(distances)))

        clusters = np.array(clusters)

        for i in range(k): # Updates cluster centers based on assigned observations
            cluster_points = x[clusters == i]
            if len(cluster_points) > 0:
                cluster_centers[i] = cluster_points.mean(axis=0)

    result = gov_std.copy() # Attaches cluster assignments to the standardized dataset
    result["cluster"] = clusters
    return result


def name_clusters(df_clustered: pd.DataFrame) -> pd.DataFrame:
    cluster_means = ( # Mean indicator value for each cluster
        df_clustered
        .groupby("cluster")[["government_spending", "tax_burden"]]
        .mean()
    )

    cluster_means["overall"] = (cluster_means["government_spending"] + cluster_means["tax_burden"]) / 2 # Overall government-size measure
    ordered = cluster_means["overall"].sort_values().index.tolist() # Orders clusters from small to big government-size

    mapping = { # Map numeric cluster names to the given descriptive names
        ordered[0]: "Small government size",
        ordered[1]: "Medium government size",
        ordered[2]: "Big government size",
    }

    df_named = df_clustered.copy()
    df_named["cluster_name"] = df_named["cluster"].map(mapping)
    return df_named


def summarize_clusters(df_clustered: pd.DataFrame) -> pd.DataFrame:
    # Returns average standardized government-size indicators for each cluster.

    return (
        df_clustered
        .groupby("cluster_name")[["government_spending", "tax_burden"]]
        .mean()
        .reset_index()
    )

#Visualization 

def plot_kmeans_clusters(df_clustered: pd.DataFrame):
    # Scatter plot of government-size clusters.

    fig = px.scatter(
        df_clustered,
        x="government_spending",
        y="tax_burden",
        color="cluster_name",
        title="Clusters of Government Size Based on Spending and Tax Burden",
        hover_data=["country", "index_year"],
        labels={
            "government_spending": "Government spending",
            "tax_burden": "Tax burden",
            "cluster_name": "Cluster",
        },
    )

    fig.update_traces(marker=dict(size=8)) # Adjust visual appearance for readability
    fig.update_layout(
        template="plotly_white",
        title=dict(font=dict(size=22)),
        xaxis=dict(title_font=dict(size=14), tickfont=dict(size=14),),
        yaxis=dict(title_font=dict(size=14),tickfont=dict(size=14),),
        legend=dict(title_font=dict(size=14),font=dict(size=14),),
    )

    return fig

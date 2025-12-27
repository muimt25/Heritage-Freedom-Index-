##What relationships exist between government integrity and the rule of law within the index?

#libraries for analysis and visualization
import pandas as pd
import plotly.express as px

# =========================
# COMPUTATION FUNCTIONS
# =========================

def summarize_numerical_results(df_region):
    """
    Computes numerical summaries for report interpretation
    """
    results = {}

    # Overall correlation
    results["overall_correlation"] = (
        df_region["government_integrity"]
        .corr(df_region["property_rights"])
    )

    # Regional averages
    region_means = (
        df_region
        .groupby("region")[["government_integrity", "property_rights"]]
        .mean()
    )

    results["region_means"] = region_means

    return results



def compute_region_correlation(df: pd.DataFrame) -> pd.DataFrame:
    """
    Computes correlation between Government Integrity and Rule of Law per region
    """
    results = []

    for region, group in df.groupby("region"):
        if len(group) > 2:
            corr = group["government_integrity"].corr(group["property_rights"])
            results.append({
                "region": region,
                "correlation": corr
            })

    return pd.DataFrame(results)


# =========================
# VISUALIZATION FUNCTIONS
# =========================



def plot_region_correlation_bar(df_corr: pd.DataFrame):
    """Bar chart of regional correlations"""
    fig = px.bar(
        df_corr,
        x="region",
        y="correlation",
        title="Correlation between Government Integrity and Rule of Law by Region",
        labels={"correlation": "Correlation Coefficient"},
        color="region"
    )
    return fig


def plot_region_trends(df_region: pd.DataFrame):
    """Line trend of Integrity vs Rule of Law over time"""
    fig = px.line(
        df_region,
        x="index_year",
        y=["government_integrity", "property_rights"],
        facet_col="region",
        title="Regional Trends: Government Integrity vs Rule of Law",
    )
    return fig


def plot_scatter_region(df_region: pd.DataFrame):
    """Scatter plot showing relationship"""
    fig = px.scatter(
        df_region,
        x="government_integrity",
        y="property_rights",
        color="region",
        trendline="ols",
        title="Government Integrity vs Rule of Law (Regional)"
    )
    return fig


def plot_heatmap_region(df_region: pd.DataFrame):
    """Heatmap correlation matrix by region"""
    heatmap_data = (
        df_region.groupby("region")[["government_integrity", "property_rights"]]
        .corr()
        .unstack()
    )

    fig = px.imshow(
        heatmap_data,
        title="Correlation Heatmap by Region"
    )
    return fig





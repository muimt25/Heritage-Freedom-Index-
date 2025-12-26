##What relationships exist between government integrity and the rule of law within the index?


#libraries for analysis and visualization
import pandas as pd
import numpy as np
import plotly.express as px

# =========================
# COMPUTATION FUNCTIONS
# =========================


def compute_yearly_averages(df: pd.DataFrame) -> pd.DataFrame:
    return (
        df.groupby("index_year")[["government_integrity", "property_rights"]]
        .mean()
        .reset_index()
    )

def compute_yearly_correlation(df):
    yearly_corr = []

    for year, group in df.groupby("index_year"):
        if len(group) > 1:
            corr = group["government_integrity"].corr(group["property_rights"])
            yearly_corr.append({
                "index_year": year,
                "correlation": corr
            })

    return pd.DataFrame(yearly_corr)


def compute_countrywise_correlation(df: pd.DataFrame) -> pd.DataFrame:
    """
    Computes country-wise Pearson correlation between
    government integrity and property rights across all years.
    """

    correlations = []

    for country, group in df.groupby("country"):
        # Need at least 2 observations to compute correlation
        if len(group) > 1:
            corr = group["government_integrity"].corr(
                group["property_rights"]
            )
            correlations.append({
                "country": country,
                "correlation": corr
            })

    corr_df = pd.DataFrame(correlations).dropna()

    return corr_df



# =========================
# VISUALIZATION FUNCTIONS
# =========================



def plot_yearly_correlation(df):
    yearly_corr = compute_yearly_correlation(df)

    fig = px.line(
        yearly_corr,
        x="index_year",
        y="correlation",
        title="Yearly Correlation Between Government Integrity and Rule of Law (2005–2025)",
        labels={"correlation": "Correlation Coefficient"},
        template="plotly_white"
    )

    return fig


def plot_countrywise_correlation(df: pd.DataFrame):
    """
    Plots country-wise correlation between government integrity
    and rule of law.
    """

    corr_df = compute_countrywise_correlation(df)

    # Sort by correlation
    corr_df = corr_df.sort_values(
        by="correlation", ascending=False
    )

    fig = px.bar(
        corr_df,
        x="correlation",
        y="country",
        orientation="h",
        title="Country-wise Correlation: Government Integrity vs Rule of Law",
        labels={"correlation": "Pearson Correlation"},
        template="plotly_white"
    )

    fig.update_layout(
        yaxis=dict(categoryorder="total ascending"),
        margin=dict(l=20, r=20, t=60, b=20)
    )

    return fig



def plot_scatter(df):
    """
    Scatter plot showing relationship between government integrity and rule of law
    """
    fig = px.scatter(
        df,
        x="government_integrity",
        y="property_rights",
        trendline="ols",
        title="Government Integrity vs Rule of Law",
        labels={
            "government_integrity": "Government Integrity",
            "property_rights": "Rule of Law (Property Rights)"
        },
        template="plotly_white"
    )
    return fig


def plot_heatmap(df):
    """
    Heatmap of correlation between government integrity and rule of law
    """
    corr_value = df[["government_integrity", "property_rights"]].corr()

    fig = px.imshow(
        corr_value,
        text_auto=True,
        color_continuous_scale="RdBu",
        title="Correlation Heatmap: Government Integrity vs Rule of Law"
    )
    return fig

def plot_yearly_trends(df: pd.DataFrame):
    yearly = compute_yearly_averages(df)

    fig = px.line(
        yearly,
        x="index_year",
        y=["government_integrity", "property_rights"],
        title="Trends in Government Integrity and Rule of Law Over Time",
        labels={"value": "Average Score", "index_year": "Year"},
        template="plotly_white"
    )

    return fig

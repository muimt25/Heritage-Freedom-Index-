import pandas as pd
import numpy as np

import seaborn as sns
import matplotlib.pyplot as plt

from scipy.stats import linregress


def regression_strength(df: pd.DataFrame) -> dict:
    # Strength = Pearson r + regression R^2 + slope.

    x = df["property_rights"].astype(float).to_numpy()
    y = df["overall_score"].astype(float).to_numpy()

    res = linregress(x, y)

    return {
        "n": int(len(df)),
        "slope": float(res.slope),
        "intercept": float(res.intercept),
        "r": float(res.rvalue),
        "r2": float(res.rvalue ** 2),
        "p": float(res.pvalue),
    }


def plot_regression(df: pd.DataFrame, title: str):
    # Seaborn regression plot (scatter + fitted line).

    stats = regression_strength(df)

    plt.figure(figsize=(7, 4))
    ax = sns.regplot(
        data=df,
        x="property_rights",
        y="overall_score",
        scatter_kws={"s": 20, "alpha": 0.5},
        line_kws={"color": "red", "linewidth": 2},
    )

    ax.set_title(f"{title}\n(r={stats['r']:.3f}, R²={stats['r2']:.3f}, slope={stats['slope']:.3f})", fontsize= 8)
    ax.set_xlabel("Property Rights", fontsize= 5)
    ax.set_ylabel("Overall Score", fontsize= 5)
    ax.tick_params(axis="both", labelsize= 5)
    plt.tight_layout()
    return ax

def plot_region_pair_heatmap_property_rights(df: pd.DataFrame, title: str):
    # Heatmap of pairwise region correlations (Property Rights over time)
    # Each cell = correlation between two regions' time series within the full dataset

    pivot = df.pivot_table(
        index="index_year",
        columns="region",
        values="property_rights",
        aggfunc="mean"
    )

    corr = pivot.corr(min_periods=2)
    plt.figure(figsize=(7, 4))
    return draw_correlation_heatmap(corr, title)

def plot_country_pair_heatmap_property_rights(df_region: pd.DataFrame, title: str):
    # Heatmap of pairwise country correlations (Property Rights over time) and Each cell = correlation between two countries' time series within the region.

    pivot = df_region.pivot_table(
        index="index_year",
        columns="country",
        values="property_rights",
        aggfunc="mean"
    )

    corr = pivot.corr(min_periods=2)
    plt.figure(figsize=(7, 4.5))
    return draw_correlation_heatmap(corr, title)

def draw_correlation_heatmap(corr: pd.DataFrame, title: str):
    ax = sns.heatmap(
        corr,
        cmap="coolwarm",
        center=0,
        linewidths=.5
    )

    ax.set_title(title, fontsize=8)

    ax.set_xticklabels(
        ax.get_xticklabels(),
        fontsize=5,
        rotation=45,
        ha="right"
    )

    ax.set_yticklabels(
        ax.get_yticklabels(),
        fontsize=5
    )

    cbar = ax.collections[0].colorbar
    cbar.ax.tick_params(labelsize=5)

    plt.tight_layout()
    return ax



def plot_yearly_correlation_evolution(df_region: pd.DataFrame, title: str):
    # For each year: correlation across countries between Property Rights and Overall Score and Shows how the relationship evolves over time in that region.

    rows = []
    for year, g in df_region.groupby("index_year"):
        g = g.dropna(subset=["property_rights", "overall_score"])
        if len(g) < 3:
            continue
        r = np.corrcoef(g["property_rights"].astype(float), g["overall_score"].astype(float))[0, 1]
        rows.append({"index_year": int(year), "r": float(r)})

    result = pd.DataFrame(rows).sort_values("index_year")

    plt.figure(figsize=(7, 4))
    ax = sns.lineplot(data=result, x="index_year", y="r", marker="o", linewidth=2, color="DarkBlue")
    ax.set_title(title, fontsize=8)
    ax.set_xlabel("Index Year", fontsize= 5)
    ax.set_ylabel("Correlation r", fontsize= 5)
    ax.tick_params(axis="both", labelsize=5)
    ax.axhline(0, linewidth=1)
    plt.tight_layout()
    return ax

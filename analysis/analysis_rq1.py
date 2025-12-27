import pandas as pd
import numpy as np

import seaborn as sns
import matplotlib.pyplot as plt

from scipy.stats import linregress, alpha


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

    plt.figure(figsize=(8, 5))
    ax = sns.regplot(
        data=df,
        x="property_rights",
        y="overall_score",
        scatter_kws={"s": 20, "alpha": 0.5},
        line_kws={"color": "red", "linewidth": 2},
    )

    ax.set_title(f"{title}\n(r={stats['r']:.3f}, R²={stats['r2']:.3f}, slope={stats['slope']:.3f})")
    ax.set_xlabel("Property Rights")
    ax.set_ylabel("Overall Score (proxy for economic development)")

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

    plt.figure(figsize=(9, 7))
    ax = sns.heatmap(corr, cmap="coolwarm", center=0, square=True, linewidths=.5)
    ax.set_title(title)
    plt.tight_layout()
    return ax

def plot_country_pair_heatmap_property_rights(df_region: pd.DataFrame, title: str):

    # Heatmap of pairwise country correlations (Property Rights over time).
    # Each cell = correlation between two countries' time series within the region.
    pivot = df_region.pivot_table(
        index="index_year",
        columns="country",
        values="property_rights",
        aggfunc="mean"
    )

    corr = pivot.corr(min_periods=2)

    plt.figure(figsize=(10, 8))
    ax = sns.heatmap(corr, cmap="coolwarm", center=0, square=True, linewidths=.5)
    ax.set_title(title)
    plt.tight_layout()
    return ax


def plot_yearly_correlation_evolution(df_region: pd.DataFrame, title: str):

    # For each year: correlation across countries between Property Rights and Overall Score.
    # Shows how the relationship evolves over time in that region.
    rows = []
    for year, g in df_region.groupby("index_year"):
        g = g.dropna(subset=["property_rights", "overall_score"])
        if len(g) < 3:
            continue
        r = np.corrcoef(g["property_rights"].astype(float), g["overall_score"].astype(float))[0, 1]
        rows.append({"index_year": int(year), "r": float(r)})

    out = pd.DataFrame(rows).sort_values("index_year")

    plt.figure(figsize=(8, 4))
    ax = sns.lineplot(data=out, x="index_year", y="r", marker="o", linewidth=2, color="DarkBlue")
    ax.set_title(title)
    ax.set_xlabel("Index Year")
    ax.set_ylabel("Correlation r (Property Rights vs Overall Score)")
    ax.axhline(0, linewidth=1)
    plt.tight_layout()
    return ax

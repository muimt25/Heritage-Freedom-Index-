import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from scipy.stats import linregress


def regression_strength(df: pd.DataFrame) -> dict:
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
    stats = regression_strength(df)

    plt.figure(figsize=(8, 4.5))
    ax = sns.regplot(
        data=df,
        x="property_rights",
        y="overall_score",
        scatter_kws={"s": 22, "alpha": 0.55},
        line_kws={"color": "darkred", "linewidth": 2},
    )

    ax.set_title(
        f"{title}\n(r={stats['r']:.3f}, R^2={stats['r2']:.3f}, slope={stats['slope']:.3f})",
        fontsize=10,
    )
    ax.set_xlabel("Property Rights", fontsize=9)
    ax.set_ylabel("Overall Score", fontsize=9)
    ax.tick_params(axis="both", labelsize=8)
    plt.tight_layout()
    return ax


def plot_region_pair_heatmap_property_rights(df: pd.DataFrame, title: str):
    pivot = df.pivot_table(
        index="index_year",
        columns="region",
        values="property_rights",
        aggfunc="mean",
    )
    corr = pivot.corr(min_periods=2)

    plt.figure(figsize=(8, 4.5))
    return draw_correlation_heatmap(corr, title)


def plot_country_pair_heatmap_property_rights(df_region: pd.DataFrame, title: str):
    pivot = df_region.pivot_table(
        index="index_year",
        columns="country",
        values="property_rights",
        aggfunc="mean",
    )
    corr = pivot.corr(min_periods=2)

    plt.figure(figsize=(8, 5))
    return draw_correlation_heatmap(corr, title)


def draw_correlation_heatmap(corr: pd.DataFrame, title: str):
    ax = sns.heatmap(
        corr,
        cmap="coolwarm",
        center=0,
        linewidths=0.5,
    )

    ax.set_title(title, fontsize=10)
    ax.set_xticklabels(ax.get_xticklabels(), fontsize=7, rotation=45, ha="right")
    ax.set_yticklabels(ax.get_yticklabels(), fontsize=7)

    colorbar = ax.collections[0].colorbar
    colorbar.ax.tick_params(labelsize=7)

    plt.tight_layout()
    return ax


def plot_yearly_correlation_evolution(df_region: pd.DataFrame, title: str):
    rows = []
    for year, group in df_region.groupby("index_year"):
        group = group.dropna(subset=["property_rights", "overall_score"])
        if len(group) < 3:
            continue

        corr = np.corrcoef(
            group["property_rights"].astype(float),
            group["overall_score"].astype(float),
        )[0, 1]
        rows.append({"index_year": int(year), "r": float(corr)})

    result = pd.DataFrame(rows).sort_values("index_year")

    plt.figure(figsize=(8, 4.5))
    ax = sns.lineplot(
        data=result,
        x="index_year",
        y="r",
        marker="o",
        linewidth=2,
        color="darkblue",
    )
    ax.set_title(title, fontsize=10)
    ax.set_xlabel("Index Year", fontsize=9)
    ax.set_ylabel("Correlation r", fontsize=9)
    ax.tick_params(axis="both", labelsize=8)
    ax.axhline(0, linewidth=1, color="black")
    plt.tight_layout()
    return ax

import pandas as pd

from analysis.data_modelling import (
    get_numeric_components,
    compute_region_year_trends,
    compute_start_end_changes,
)

import matplotlib.pyplot as plt
import seaborn as sns


def plot_overall_score_trends(
    trends: pd.DataFrame,
    years: tuple[int, int],
    region_col: str = "region",
    year_col: str = "index_year",
    score_col: str = "overall_score",
):
    fig, ax = plt.subplots(figsize=(14, 7))
    for region in trends[region_col].unique():
        data = trends[trends[region_col] == region]
        ax.plot(
            data[year_col],
            data[score_col],
            marker="o",
            linewidth=2.5,
            label=str(region),
            markersize=4,
        )

    ax.set_xlabel("Year", fontsize=13)
    ax.set_ylabel("Average Overall Score", fontsize=13)
    ax.set_title(
        f"Evolution of Overall Economic Freedom by Region ({years[0]}–{years[1]})",
        fontsize=15,
        fontweight="bold",
    )
    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return ax


def plot_component_change_heatmap(
    changes: pd.DataFrame,
    years: tuple[int, int],
    score_col: str = "overall_score",
):
    # Heatmap: net change in component scores per region (end - start).
    component_cols = [c for c in changes.columns if c != score_col]

    fig, ax = plt.subplots(figsize=(14, 8))
    sns.heatmap(
        changes[component_cols],
        annot=True,
        fmt=".1f",
        cmap="RdBu_r",
        center=0,
        linewidths=0.5,
        cbar_kws={"label": "Change in Score Points"},
        ax=ax,
    )

    ax.set_title(
        f"Net Change in Economic Freedom Components ({years[0]}–{years[1]})",
        fontsize=15,
        fontweight="bold",
    )
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    fig.tight_layout()
    return ax


def analyze_and_visualize(df: pd.DataFrame):
    # Performs regional aggregation + produces the same two plots as the original 5th analysis.

    sns.set_theme(style="whitegrid")

    components = get_numeric_components(df, year_col="index_year")
    trends = compute_region_year_trends(df, components, region_col="region", year_col="index_year")
    years, changes = compute_start_end_changes(trends, components, region_col="region", year_col="index_year")

    ax1 = plot_overall_score_trends(trends, years, region_col="region", year_col="index_year", score_col="overall_score")
    ax2 = plot_component_change_heatmap(changes, years, score_col="overall_score")

    return ax1, ax2


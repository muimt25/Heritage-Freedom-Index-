import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from analysis.data_modelling import (
    compute_region_year_trends,
    compute_start_end_changes,
    get_numeric_components,
)


def plot_overall_score_trends(
    trends: pd.DataFrame,
    years: tuple[int, int],
    region_col: str = "region",
    year_col: str = "index_year",
    score_col: str = "overall_score",
):
    plt.figure(figsize=(10, 5))
    ax = sns.lineplot(
        data=trends,
        x=year_col,
        y=score_col,
        hue=region_col,
        marker="o",
    )
    ax.set_title(f"Evolution of Overall Economic Freedom by Region ({years[0]}-{years[1]})", fontsize=10)
    ax.set_xlabel("Year", fontsize=9)
    ax.set_ylabel("Average Overall Score", fontsize=9)
    ax.tick_params(axis="both", labelsize=8)
    ax.legend(title="Region", fontsize=8, title_fontsize=8)
    plt.tight_layout()
    return ax


def plot_component_change_heatmap(
    changes: pd.DataFrame,
    years: tuple[int, int],
    score_col: str = "overall_score",
):
    component_cols = [col for col in changes.columns if col != score_col]
    plt.figure(figsize=(10, 5))
    ax = sns.heatmap(
        changes[component_cols],
        annot=True,
        fmt=".1f",
        cmap="RdBu_r",
        center=0,
        linewidths=0.5,
        cbar_kws={"label": "Change in Score Points"},
    )
    ax.set_title(f"Net Change in Economic Freedom Components ({years[0]}-{years[1]})", fontsize=10)
    ax.set_xlabel("Component", fontsize=9)
    ax.set_ylabel("Region", fontsize=9)
    ax.tick_params(axis="x", labelrotation=45, labelsize=8)
    ax.tick_params(axis="y", labelsize=8)
    plt.tight_layout()
    return ax


def analyze_and_visualize(df: pd.DataFrame):
    components = get_numeric_components(df, year_col="index_year")
    trends = compute_region_year_trends(df, components, region_col="region", year_col="index_year")
    years, changes = compute_start_end_changes(trends, components, region_col="region", year_col="index_year")
    fig_line = plot_overall_score_trends(
        trends,
        years,
        region_col="region",
        year_col="index_year",
        score_col="overall_score",
    )
    fig_heat = plot_component_change_heatmap(changes, years, score_col="overall_score")
    return fig_line, fig_heat

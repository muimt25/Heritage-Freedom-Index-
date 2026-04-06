# RQ4: Are there noticeable regional patterns in overall economic freedom scores?

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

import analysis.data_modelling as dm


def plot_regional_patterns(df: pd.DataFrame):
    df = dm.add_region_column(df)

    regional_summary = (
        df.groupby("region")["overall_score"]
        .mean()
        .reset_index()
        .sort_values(by="overall_score", ascending=False)
    )
    regional_summary["overall_score"] = regional_summary["overall_score"].round(2)

    plt.figure(figsize=(8, 4.5))
    ax = sns.barplot(data=regional_summary, x="region", y="overall_score", hue="region", dodge=False)
    ax.set_title("Average Overall Economic Freedom Score by Region", fontsize=10)
    ax.set_xlabel("Region", fontsize=9)
    ax.set_ylabel("Average Score", fontsize=9)
    ax.tick_params(axis="x", labelrotation=25, labelsize=8)
    ax.tick_params(axis="y", labelsize=8)
    for index, value in enumerate(regional_summary["overall_score"]):
        ax.text(index, value + 0.2, f"{value:.2f}", ha="center", va="bottom", fontsize=8)
    legend = ax.get_legend()
    if legend is not None:
        legend.remove()
    plt.tight_layout()
    return ax

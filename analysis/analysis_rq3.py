import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


def summarize_numerical_results(df_region: pd.DataFrame):
    results = {
        "overall_correlation": df_region["government_integrity"].corr(df_region["property_rights"])
    }

    region_means = (
        df_region
        .groupby("region")[["government_integrity", "property_rights"]]
        .mean()
    )

    results["region_means"] = region_means
    return results


def compute_region_correlation(df: pd.DataFrame) -> pd.DataFrame:
    results = []

    for region, group in df.groupby("region"):
        if len(group) > 2:
            corr = group["government_integrity"].corr(group["property_rights"])
            results.append({"region": region, "correlation": corr})

    return pd.DataFrame(results)


def plot_region_correlation_bar(df_corr: pd.DataFrame):
    plt.figure(figsize=(8, 4.5))
    ax = sns.barplot(data=df_corr, x="region", y="correlation", hue="region", dodge=False)
    ax.set_title("Correlation Between Government Integrity and Rule of Law by Region", fontsize=10)
    ax.set_xlabel("Region", fontsize=9)
    ax.set_ylabel("Correlation Coefficient", fontsize=9)
    ax.tick_params(axis="x", labelrotation=25, labelsize=8)
    ax.tick_params(axis="y", labelsize=8)
    legend = ax.get_legend()
    if legend is not None:
        legend.remove()
    plt.tight_layout()
    return ax


def plot_region_trends(df_region: pd.DataFrame):
    regions = list(df_region["region"].unique())
    fig, axes = plt.subplots(len(regions), 1, figsize=(9, 3.5 * len(regions)), sharex=True)
    if len(regions) == 1:
        axes = [axes]

    for ax, region in zip(axes, regions):
        region_data = df_region[df_region["region"] == region]
        sns.lineplot(data=region_data, x="index_year", y="government_integrity", marker="o", ax=ax, label="Government Integrity")
        sns.lineplot(data=region_data, x="index_year", y="property_rights", marker="o", ax=ax, label="Property Rights")
        ax.set_title(region, fontsize=10)
        ax.set_xlabel("Index Year", fontsize=9)
        ax.set_ylabel("Score", fontsize=9)
        ax.tick_params(axis="both", labelsize=8)
        ax.legend(fontsize=8)

    fig.suptitle("Regional Trends: Government Integrity and Rule of Law", fontsize=11)
    fig.tight_layout()
    return axes[0]


def plot_scatter_region(df_region: pd.DataFrame):
    plt.figure(figsize=(8, 4.5))
    ax = sns.scatterplot(
        data=df_region,
        x="government_integrity",
        y="property_rights",
        hue="region",
        s=40,
    )
    sns.regplot(
        data=df_region,
        x="government_integrity",
        y="property_rights",
        scatter=False,
        ax=ax,
        line_kws={"color": "black", "linewidth": 1.5},
    )
    ax.set_title("Government Integrity vs Rule of Law", fontsize=10)
    ax.set_xlabel("Government Integrity", fontsize=9)
    ax.set_ylabel("Property Rights", fontsize=9)
    ax.tick_params(axis="both", labelsize=8)
    ax.legend(title="Region", fontsize=8, title_fontsize=8)
    plt.tight_layout()
    return ax


def plot_heatmap_region(df_region: pd.DataFrame):
    heatmap_data = (
        df_region.groupby("region")[["government_integrity", "property_rights"]]
        .corr()
        .unstack()
    )

    plt.figure(figsize=(8, 4.5))
    ax = sns.heatmap(heatmap_data, annot=True, fmt=".2f", cmap="coolwarm", center=0)
    ax.set_title("Correlation Heatmap by Region", fontsize=10)
    ax.tick_params(axis="both", labelsize=8)
    plt.tight_layout()
    return ax

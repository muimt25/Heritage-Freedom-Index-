# main.py is for calling all modules and visualizing all the analysis on the dashboard
import dash
import pandas as pd
from dash import html
from helper import ax_to_base64_uri
import analysis.analysis_rq1 as rq1
import analysis.data_modelling as dm
import dash_bootstrap_components as dbc

import analysis.analysis_rq2 as rq2

import analysis.analysis_rq3 as rq3

from dash import dcc  # you need this for dcc.Graph
import analysis.analysis_rq4 as rq4

import matplotlib.pyplot as plt
import analysis.analysis_rq5 as rq5


PATH = "data/economic_freedom.csv"

# Loading and cleaning dataset
dataset = pd.read_csv(PATH)
dataset = dm.clean_heritage_dataset(dataset)

# Adding region column for RQ 1 and RQ5
rq1_dataset = dm.add_region_column(dataset)

# Building the RQ interface dataframe
rq_df = dm.get_rq_property_rights_df(rq1_dataset)

# RQ1 figures
# Overall regression (all regions pooled)
overall_ax = rq1.plot_regression(
    rq_df,
    "Overall: Property Rights vs Economic Development (Overall Score)"
)
overall_img = ax_to_base64_uri(overall_ax)

# Region pair heatmap (all regions)
ax_regions = rq1.plot_region_pair_heatmap_property_rights(
    rq_df[rq_df["region"] != "Unknown"],
    "Region Pair Correlation Heatmap (Property Rights)"
)
img_regions = ax_to_base64_uri(ax_regions)

# Region-specific visuals
regions = sorted([r for r in rq_df["region"].unique() if r != "Unknown"])

region_cards = []
for region in regions:
    region_df = rq_df[rq_df["region"] == region].copy()

    # skip very small regions to avoid noisy/invalid charts
    if len(region_df) < 10:
        continue

    # Regression per region
    ax1 = rq1.plot_regression(region_df, f"{region}: Regression")
    img_reg = ax_to_base64_uri(ax1)

    # Heatmap for country pair correlations
    ax2 = rq1.plot_country_pair_heatmap_property_rights(
        region_df,
        f"{region}: Country Pair Correlation Heatmap (Property Rights)"
    )
    img_heat = ax_to_base64_uri(ax2)

    # Evolution for yearly correlation within region
    ax3 = rq1.plot_yearly_correlation_evolution(
        region_df,
        f"{region}: Evolution of Correlation Over Time"
    )
    img_evo = ax_to_base64_uri(ax3)

    # Build a Bootstrap card block for this region
    region_cards.append(
        dbc.Card(
            dbc.CardBody(
                [
                    html.H2(region, className="text-primary"),
                    html.H4("Regression (Strength)", className="mt-3"),
                    html.Img(src=img_reg, style={"maxWidth": "100%", "border": "1px solid #ddd", "borderRadius": "8px"}),

                    html.H4("Heatmap (Pairwise Country Correlations)", className="mt-4"),
                    html.Img(src=img_heat, style={"maxWidth": "100%", "border": "1px solid #ddd", "borderRadius": "8px"}),

                    html.H4("Evolution (Yearly Correlation)", className="mt-4"),
                    html.Img(src=img_evo, style={"maxWidth": "100%", "border": "1px solid #ddd", "borderRadius": "8px"}),
                ]
            ),
            className="mb-4 shadow-sm",
        )
    )

#RQ2 figures
clustered = rq2.run_kmeans_government_size(dataset, k=3)
clustered_named = rq2.name_clusters(clustered)
fig_rq2 = rq2.plot_kmeans_clusters(clustered_named)
rq2_plot_id = "government-size-clusters"

#RQ3 figures
# Load & Prepare Data --------------------
df_region = dm.aggregate_by_region_year(rq1_dataset)
#prepare RQ dataset
df_rq = dm.prepare_integrity_rule_of_law_df(rq1_dataset)

# Computations
df_corr_region = rq3.compute_region_correlation(df_region)
avg_corr = df_corr_region["correlation"].mean()

numerical_results = rq3.summarize_numerical_results(df_region)

rq3_overall_corr = numerical_results["overall_correlation"]
rq3_region_means = numerical_results["region_means"]

# Figures
rq3_fig_bar = rq3.plot_region_correlation_bar(df_corr_region)
rq3_fig_trend = rq3.plot_region_trends(df_region)
rq3_fig_scatter = rq3.plot_scatter_region(df_region)
rq3_fig_heatmap = rq3.plot_heatmap_region(df_region)

# RQ4 figures (Plotly)
fig_rq4 = rq4.plot_regional_patterns(dataset)
rq4_plot_id = "rq4-regional-patterns"

# RQ5 figures
ax_line, ax_heat = rq5.analyze_and_visualize(rq1_dataset)

img_line = ax_to_base64_uri(ax_line)
plt.close(ax_line.figure)

img_heat = ax_to_base64_uri(ax_heat)
plt.close(ax_heat.figure)


# Dashboard
dashboard_title = "Economic Freedom Index Dashboard"

title_rq1 = "RQ1: How strongly are property rights linked to economic development across countries?"
text_rq1 = (
    "Measuring the 'strength' using  linear regression (R² and slope) and Pearson correlation (r). "
    "Presented: An overall regression for all countries and then for each region: "
    "a regression plot, a pairwise country-correlation heatmap (Property Rights over time), "
    "and a time-evolution plot of yearly correlation within the region."
)

# Research Question 2:
title_rq2 = "Research Question 2: Can the government-size components be grouped using cluster analysis?"

text_rq2 = (
    "This visualization clusters country–year observations based on standardized "
    "government spending and tax burden, highlighting distinct government-size profiles."
)

title_rq3 = "RQ3: What relationships exist between judicial effectiveness and rule of law within the index?"
text_rq3 = (
    "This analysis examines the relationship between government integrity and rule of law "
    "at the regional level using correlation analysis and multiple visualizations."
)

title_rq4 = "RQ4: Are there noticeable regional or continental patterns in overall economic freedom scores?"
text_rq4 = "Mapping each country to its Heritage region, then compute the mean overall score per region and visualize it as a bar chart."

title_rq5 = "RQ5: How have key components of economic freedom evolved over time across regions?"
text_rq5 = (
    "This analysis compares regions over time using yearly averages. "
    "First, plot how the average overall score changes each year for each region. "
    "Second, shows a heatmap of the net change in key components from the first year to the last year."
)

# Initializing the Dash app
app = dash.Dash(__name__, external_stylesheets=[dbc.themes.BOOTSTRAP])

app.layout = dbc.Container(
    [
        # Dashboard Title
        html.H1(dashboard_title, className="text-center my-4"),

        # Research Question 1 header
        dbc.Row(
            dbc.Col(html.H3(title_rq1, className="text-center text-primary"), width=12),
            className="mb-3",
        ),
        dbc.Row(
            dbc.Col(html.P(text_rq1, className="text-center lead"), width=12),
            className="mb-4",
        ),

        # All Regions
        dbc.Row(
            dbc.Col(html.H4("Overall (All Regions): Regression", className="text-center"), width=12),
            className="mb-2",
        ),
        dbc.Row(
            dbc.Col(
                html.Img(
                    src=overall_img,
                    style={"maxWidth": "100%", "border": "1px solid #ddd", "borderRadius": "8px"},
                ),
                width=12,
            ),
            className="mb-5",
        ),

        # Heatmap between regions
        dbc.Row(
            dbc.Col(html.H4("All Regions: Pairwise Region Correlation Heatmap", className="text-center"), width=12),
            className="mb-2",
        ),
        dbc.Row(
            dbc.Col(
                html.Img(
                    src=img_regions,
                    style={"maxWidth": "100%", "border": "1px solid #ddd", "borderRadius": "8px"},
                ),
                width=12,
            ),
            className="mb-5",
        ),

        # Region blocks
        html.H3("Regional Breakdown", className="text-center text-primary mb-3"),
        dbc.Row(dbc.Col(region_cards, width=12)),

        # Research Question 2 header
        dbc.Row(
            dbc.Col(html.H3(title_rq2, className="text-center text-primary"), width=12),
            className="mb-3",
        ),
        dbc.Row(
            dbc.Col(html.P(text_rq2, className="text-center lead"), width=12),
            className="mb-4",
        ),
        dbc.Row(
            dbc.Col(
                dcc.Graph(
                    id=rq2_plot_id,
                    figure=fig_rq2,
                    style={"border": "1px solid #ddd", "borderRadius": "8px", "padding": "10px"},
                ),
                width=12,
            ),
            className="mb-5",
        ),

        # Research Question 3 header
        dbc.Row(
            dbc.Col(html.H3(title_rq3, className="text-center text-primary"), width=12),
            className="mb-3",
        ),
        dbc.Row(
            dbc.Col(html.P(text_rq3, className="text-center lead"), width=12),
            className="mb-4",
        ),

        # RQ3 – Bar chart
        dbc.Row(
            dbc.Col(html.H4("Regional Correlation (Bar Chart)", className="text-center"), width=12),
            className="mb-2",
        ),
        dbc.Row(
            dbc.Col(
                dcc.Graph(
                    figure=rq3_fig_bar,
                    style={"border": "1px solid #ddd", "borderRadius": "8px", "padding": "10px"},
                ),
                width=12,
            ),
            className="mb-5",
        ),

        # RQ3 – Trend over time
        dbc.Row(
            dbc.Col(html.H4("Correlation Trends Over Time", className="text-center"), width=12),
            className="mb-2",
        ),
        dbc.Row(
            dbc.Col(
                dcc.Graph(
                    figure=rq3_fig_trend,
                    style={"border": "1px solid #ddd", "borderRadius": "8px", "padding": "10px"},
                ),
                width=12,
            ),
            className="mb-5",
        ),

        # RQ3 – Scatter plot
        dbc.Row(
            dbc.Col(html.H4("Integrity vs Rule of Law (Scatter)", className="text-center"), width=12),
            className="mb-2",
        ),
        dbc.Row(
            dbc.Col(
                dcc.Graph(
                    figure=rq3_fig_scatter,
                    style={"border": "1px solid #ddd", "borderRadius": "8px", "padding": "10px"},
                ),
                width=12,
            ),
            className="mb-5",
        ),

        # RQ3 – Heatmap
        dbc.Row(
            dbc.Col(html.H4("Regional Correlation Heatmap", className="text-center"), width=12),
            className="mb-2",
        ),
        dbc.Row(
            dbc.Col(
                dcc.Graph(
                    figure=rq3_fig_heatmap,
                    style={"border": "1px solid #ddd", "borderRadius": "8px", "padding": "10px"},
                ),
                width=12,
            ),
            className="mb-5",
        ),
        # RQ3 – Numerical results (same values as printed in console)
        dbc.Row(
            dbc.Col(
                [
                    html.P(
                        f"Overall Correlation: {rq3_overall_corr:.3f}",
                        className="text-center fw-bold"
                    ),
                    html.Pre(
                        rq3_region_means.to_string(),
                        style={
                            "backgroundColor": "#f8f9fa",
                            "padding": "10px",
                            "border": "1px solid #ddd",
                            "borderRadius": "6px",
                            "fontSize": "14px",
                        }
                    ),
                ],
                width=12,
            ),
            className="mb-4",
        ),

        # Research Question 4 header
        dbc.Row(
            dbc.Col(html.H3(title_rq4, className="text-center text-primary"), width=12),
            className="mb-3",
        ),
        dbc.Row(
            dbc.Col(html.P(text_rq4, className="text-center lead"), width=12),
            className="mb-4",
        ),
        dbc.Row(
            dbc.Col(
                dcc.Graph(
                    id=rq4_plot_id,
                    figure=fig_rq4,
                    style={
                        "border": "1px solid #ddd",
                        "borderRadius": "8px",
                        "padding": "10px",
                    },
                ),
                width=12,
            ),
            className="mb-5",
        ),

        # Research Question 5 header
        dbc.Row(
            dbc.Col(html.H3(title_rq5, className="text-center text-primary"), width=12),
            className="mb-3",
        ),
        dbc.Row(
            dbc.Col(html.P(text_rq5, className="text-center lead"), width=12),
            className="mb-4",
        ),

        # All Regions
        dbc.Row(
            dbc.Col(html.H4("Evolution of Overall Score by Region (Line Chart)", className="text-center"),
                    width=12),
            className="mb-2",
        ),
        dbc.Row(
            dbc.Col(
                html.Img(
                    src=img_line,
                    style={"maxWidth": "100%", "border": "1px solid #ddd", "borderRadius": "8px"},
                ),
                width=12,
            ),
            className="mb-5",
        ),

        # Heatmap between regions
        dbc.Row(
            dbc.Col(html.H4("Net Change in Components (Heatmap)", className="text-center"), width=12),
            className="mb-2",
        ),
        dbc.Row(
            dbc.Col(
                html.Img(
                    src=img_heat,
                    style={"maxWidth": "100%", "border": "1px solid #ddd", "borderRadius": "8px"},
                ),
                width=12,
            ),
            className="mb-5",
        ),


    ],
    fluid=True,
)


if __name__ == "__main__":
    app.run(debug=True)


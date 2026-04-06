# main.py calls the analysis modules and renders the dashboard.
import dash
import dash_bootstrap_components as dbc
import pandas as pd
from dash import html

import analysis.analysis_rq1 as rq1
import analysis.analysis_rq2 as rq2
import analysis.analysis_rq3 as rq3
import analysis.analysis_rq4 as rq4
import analysis.analysis_rq5 as rq5
import analysis.data_modelling as dm
from helper import ax_to_base64_uri


PATH = "data/economic_freedom.csv"


dataset = pd.read_csv(PATH)
dataset = dm.clean_heritage_dataset(dataset)
regional_dataset = dm.add_region_column(dataset)

rq1_df = dm.get_rq_property_rights_df(regional_dataset)

fig_rq1_overall = rq1.plot_regression(
    rq1_df,
    "Overall: Property Rights vs Economic Development",
)
img_rq1_overall = ax_to_base64_uri(fig_rq1_overall)

fig_rq1_regions = rq1.plot_region_pair_heatmap_property_rights(
    rq1_df,
    "Region Pair Correlation Heatmap for Property Rights",
)
img_rq1_regions = ax_to_base64_uri(fig_rq1_regions)

region_cards = []
for region in sorted(rq1_df["region"].unique()):
    region_df = rq1_df[rq1_df["region"] == region].copy()
    if len(region_df) < 10:
        continue

    region_cards.append(
        dbc.Card(
            dbc.CardBody(
                [
                    html.H2(region, className="text-primary"),
                    html.H4("Regression", className="mt-3"),
                    html.Img(
                        src=ax_to_base64_uri(rq1.plot_regression(region_df, f"{region}: Regression")),
                        style={"maxWidth": "100%", "border": "1px solid #ddd", "borderRadius": "8px"},
                    ),
                    html.H4("Country Correlation Heatmap", className="mt-4"),
                    html.Img(
                        src=ax_to_base64_uri(
                            rq1.plot_country_pair_heatmap_property_rights(
                                region_df,
                                f"{region}: Country Pair Correlation Heatmap",
                            )
                        ),
                        style={"maxWidth": "100%", "border": "1px solid #ddd", "borderRadius": "8px"},
                    ),
                    html.H4("Yearly Correlation", className="mt-4"),
                    html.Img(
                        src=ax_to_base64_uri(
                            rq1.plot_yearly_correlation_evolution(
                                region_df,
                                f"{region}: Correlation Over Time",
                            )
                        ),
                        style={"maxWidth": "100%", "border": "1px solid #ddd", "borderRadius": "8px"},
                    ),
                ]
            ),
            className="mb-4 shadow-sm",
        )
    )

clustered = rq2.run_kmeans_government_size(dataset, k=3)
clustered_named = rq2.name_clusters(clustered)
fig_rq2 = rq2.plot_kmeans_clusters(clustered_named)
img_rq2 = ax_to_base64_uri(fig_rq2)

rq3_df = dm.prepare_integrity_rule_of_law_df(regional_dataset)
df_region = dm.aggregate_by_region_year(rq3_df)
df_corr_region = rq3.compute_region_correlation(df_region)
numerical_results = rq3.summarize_numerical_results(df_region)

rq3_overall_corr = numerical_results["overall_correlation"]
rq3_region_means = numerical_results["region_means"]

rq3_fig_bar = rq3.plot_region_correlation_bar(df_corr_region)
rq3_fig_trend = rq3.plot_region_trends(df_region)
rq3_fig_scatter = rq3.plot_scatter_region(df_region)
rq3_fig_heatmap = rq3.plot_heatmap_region(df_region)
img_rq3_bar = ax_to_base64_uri(rq3_fig_bar)
img_rq3_trend = ax_to_base64_uri(rq3_fig_trend)
img_rq3_scatter = ax_to_base64_uri(rq3_fig_scatter)
img_rq3_heatmap = ax_to_base64_uri(rq3_fig_heatmap)

fig_rq4 = rq4.plot_regional_patterns(dataset)
img_rq4 = ax_to_base64_uri(fig_rq4)
fig_rq5_line, fig_rq5_heat = rq5.analyze_and_visualize(regional_dataset)
img_rq5_line = ax_to_base64_uri(fig_rq5_line)
img_rq5_heat = ax_to_base64_uri(fig_rq5_heat)


dashboard_title = "Economic Freedom Index Dashboard"

title_rq1 = "RQ1: How strongly are property rights linked to economic development across countries?"
text_rq1 = (
    "This section uses linear regression and Pearson correlation to examine how property rights "
    "move with the overall economic freedom score across countries and within regions."
)

title_rq2 = "RQ2: Can the government-size components be grouped using cluster analysis?"
text_rq2 = (
    "This section clusters country-year observations using standardized government spending and "
    "tax burden to identify different government-size profiles."
)

title_rq3 = "RQ3: What relationships exist between government integrity and rule of law within the index?"
text_rq3 = (
    "This section studies the relationship between government integrity and property rights at the "
    "regional level using correlation summaries and visual comparisons over time."
)

title_rq4 = "RQ4: Are there noticeable regional patterns in overall economic freedom scores?"
text_rq4 = "This section compares the average overall economic freedom score across Heritage regions."

title_rq5 = "RQ5: How have key components of economic freedom evolved over time across regions?"
text_rq5 = (
    "This section compares long-run regional trends in overall scores and shows how key components "
    "changed between the first and last year in the cleaned dataset."
)


app = dash.Dash(__name__, external_stylesheets=[dbc.themes.BOOTSTRAP])

app.layout = dbc.Container(
    [
        html.H1(dashboard_title, className="text-center my-4"),
        dbc.Row(dbc.Col(html.H3(title_rq1, className="text-center text-primary"), width=12), className="mb-3"),
        dbc.Row(dbc.Col(html.P(text_rq1, className="text-center lead"), width=12), className="mb-4"),
        dbc.Row(dbc.Col(html.Img(src=img_rq1_overall, style={"maxWidth": "100%", "border": "1px solid #ddd", "borderRadius": "8px"}), width=12), className="mb-5"),
        dbc.Row(dbc.Col(html.Img(src=img_rq1_regions, style={"maxWidth": "100%", "border": "1px solid #ddd", "borderRadius": "8px"}), width=12), className="mb-5"),
        html.H3("Regional Breakdown", className="text-center text-primary mb-3"),
        dbc.Row(dbc.Col(region_cards, width=12)),
        dbc.Row(dbc.Col(html.H3(title_rq2, className="text-center text-primary"), width=12), className="mb-3"),
        dbc.Row(dbc.Col(html.P(text_rq2, className="text-center lead"), width=12), className="mb-4"),
        dbc.Row(dbc.Col(html.Img(src=img_rq2, style={"maxWidth": "100%", "border": "1px solid #ddd", "borderRadius": "8px"}), width=12), className="mb-5"),
        dbc.Row(dbc.Col(html.H3(title_rq3, className="text-center text-primary"), width=12), className="mb-3"),
        dbc.Row(dbc.Col(html.P(text_rq3, className="text-center lead"), width=12), className="mb-4"),
        dbc.Row(dbc.Col(html.Img(src=img_rq3_bar, style={"maxWidth": "100%", "border": "1px solid #ddd", "borderRadius": "8px"}), width=12), className="mb-5"),
        dbc.Row(dbc.Col(html.Img(src=img_rq3_trend, style={"maxWidth": "100%", "border": "1px solid #ddd", "borderRadius": "8px"}), width=12), className="mb-5"),
        dbc.Row(dbc.Col(html.Img(src=img_rq3_scatter, style={"maxWidth": "100%", "border": "1px solid #ddd", "borderRadius": "8px"}), width=12), className="mb-5"),
        dbc.Row(dbc.Col(html.Img(src=img_rq3_heatmap, style={"maxWidth": "100%", "border": "1px solid #ddd", "borderRadius": "8px"}), width=12), className="mb-5"),
        dbc.Row(
            dbc.Col(
                [
                    html.P(f"Overall Correlation: {rq3_overall_corr:.3f}", className="text-center fw-bold"),
                    html.Pre(
                        rq3_region_means.to_string(),
                        style={
                            "backgroundColor": "#f8f9fa",
                            "padding": "10px",
                            "border": "1px solid #ddd",
                            "borderRadius": "6px",
                            "fontSize": "14px",
                        },
                    ),
                ],
                width=12,
            ),
            className="mb-4",
        ),
        dbc.Row(dbc.Col(html.H3(title_rq4, className="text-center text-primary"), width=12), className="mb-3"),
        dbc.Row(dbc.Col(html.P(text_rq4, className="text-center lead"), width=12), className="mb-4"),
        dbc.Row(dbc.Col(html.Img(src=img_rq4, style={"maxWidth": "100%", "border": "1px solid #ddd", "borderRadius": "8px"}), width=12), className="mb-5"),
        dbc.Row(dbc.Col(html.H3(title_rq5, className="text-center text-primary"), width=12), className="mb-3"),
        dbc.Row(dbc.Col(html.P(text_rq5, className="text-center lead"), width=12), className="mb-4"),
        dbc.Row(dbc.Col(html.Img(src=img_rq5_line, style={"maxWidth": "100%", "border": "1px solid #ddd", "borderRadius": "8px"}), width=12), className="mb-5"),
        dbc.Row(dbc.Col(html.Img(src=img_rq5_heat, style={"maxWidth": "100%", "border": "1px solid #ddd", "borderRadius": "8px"}), width=12), className="mb-5"),
    ],
    fluid=True,
)


if __name__ == "__main__":
    app.run(debug=True)

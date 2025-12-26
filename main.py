# main.py is for calling all modules and visualizing all the analysis on the dashboard

import pandas as pd


import dash
from dash import dcc, html
import dash_bootstrap_components as dbc
import analysis.data_modelling as dm
import analysis.sharmin_analysis as rq



# -------------------- Load & Prepare Data --------------------
df = pd.read_csv("data/economic_freedom.csv")
df = dm.clean_heritage_dataset(df)
df = dm.add_region_mapping(df)
df_region = dm.aggregate_by_region_year(df)
#prepare RQ dataset
df_rq = dm.prepare_integrity_rule_of_law_df(df)


# -------------------- Computations --------------------
df_corr_region = rq.compute_region_correlation(df_region)
avg_corr = df_corr_region["correlation"].mean()

numerical_results = rq.summarize_numerical_results(df_region)

print("Overall Correlation:", numerical_results["overall_correlation"])
print("\nRegional Means:")
print(numerical_results["region_means"])




# -------------------- Figures --------------------
fig_bar = rq.plot_region_correlation_bar(df_corr_region)
fig_trend = rq.plot_region_trends(df_region)
fig_scatter = rq.plot_scatter_region(df_region)
fig_heatmap = rq.plot_heatmap_region(df_region)

# -------------------- Dash App --------------------
app = dash.Dash(__name__, external_stylesheets=[dbc.themes.BOOTSTRAP])

app.layout = dbc.Container([
    html.H1(
        "Government Integrity vs Rule of Law",
        className="text-center my-4"
    ),

    html.H4(
        f"Average Regional Correlation: {avg_corr:.2f}",
        className="text-center text-success mb-4"
    ),

    dcc.Graph(figure=fig_bar),
    dcc.Graph(figure=fig_trend),
    dcc.Graph(figure=fig_scatter),
    dcc.Graph(figure=fig_heatmap),

], fluid=True)


if __name__ == "__main__":
    app.run(debug=True)










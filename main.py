# main.py is for calling all modules and visualizing all the analysis on the dashboard

import pandas as pd
#from tabulate import tabulate

import analysis.data_modelling as dm


dataset = pd.read_csv("data/economic_freedom.csv")

dataset = dm.clean_heritage_dataset(dataset)

#print(tabulate(dataset, headers="keys", tablefmt="psql"))

#print(dataset.count())


##sharmin
import dash
from dash import dcc, html
import dash_bootstrap_components as dbc
import pandas as pd

import analysis.data_modelling as dm
import analysis.sharmin_analysis as rq


# Load and clean dataset
df = pd.read_csv("data/economic_freedom.csv")
df = dm.clean_heritage_dataset(df)
df = dm.prepare_integrity_rule_of_law_df(df)
df_corr = dm.prepare_integrity_rule_of_law_df(df)

#prepare RQ dataset
df_rq = dm.prepare_integrity_rule_of_law_df(df)



# 2. COMPUTATIONS
# --------------------------------------------------

# Yearly correlation (2005–2025)
yearly_corr_df = rq.compute_yearly_correlation(df_rq)
avg_yearly_corr = yearly_corr_df["correlation"].mean()

# Country-wise correlation computation
country_corr_df = rq.compute_countrywise_correlation(df_rq)
avg_corr = country_corr_df["correlation"].mean()
print("Country-wise Correlation:")
print(country_corr_df.head())
print(avg_corr)






# --------------------------------------------------
# 3. FIGURES
# --------------------------------------------------


fig_heatmap = rq.plot_heatmap(df_rq)
fig_scatter = rq.plot_scatter(df_rq)
fig_country_corr = rq.plot_countrywise_correlation(df_rq)
fig_trend = rq.plot_yearly_trends(df_rq)

fig_yearly_corr = rq.plot_yearly_correlation(df_rq)



# --------------------------------------------------
# 4. DASH APP
# --------------------------------------------------
# Initialize Dash app
app = dash.Dash(__name__, external_stylesheets=[dbc.themes.BOOTSTRAP])

app.layout = dbc.Container(
    [
        html.H1(
            "Government Integrity and Rule of Law",
            className="text-center my-4"
        ),

        html.P(
            "This dashboard explores the relationship between government integrity "
            "and the rule of law within the Heritage Economic Freedom Index using "
            "multiple statistical and graphical approaches.",
            className="text-center lead"
        ),
        html.H4(
            f"Average Country-wise Correlation: {avg_corr:.2f}",
            className="text-center text-success my-3"
        ),

        dcc.Graph(figure=fig_heatmap),
        dcc.Graph(figure=fig_scatter),
        dcc.Graph(figure=fig_country_corr),
        dcc.Graph(figure=fig_trend),
        dcc.Graph(figure=fig_yearly_corr),

    ],
    fluid=True
)

# --------------------------------------------------
# 5. RUN SERVER
# --------------------------------------------------

if __name__ == "__main__":
    app.run(debug=True)












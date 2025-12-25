# # main.py is for calling all modules and visualizing all the analysis on the dashboard

# import pandas as pd
# from tabulate import tabulate


# import analysis.data_modelling as dm

# dataset = pd.read_csv("data/economic_freedom.csv")

# dataset = dm.clean_heritage_dataset(dataset)

# #print(tabulate(dataset, headers="keys", tablefmt="psql"))

# print(dataset.count())



# print(tabulate(dataset.head(5), headers="keys", tablefmt="grid"))









import pandas as pd

import analysis.data_modelling as dm
import analysis.ghana_regional_patterns as ghana


# Load dataset
df = pd.read_csv("data/economic_freedom.csv")

# Group-level data cleaning
df = dm.clean_heritage_dataset(df)

# Individual analysis (Ghana)
fig = ghana.plot_regional_patterns(df)

# Show plot
fig.show()

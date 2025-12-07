# main.py is for calling all modules and visualizing all the analysis on the dashboard

import pandas as pd
from tabulate import tabulate


import analysis.data_modelling as dm

dataset = pd.read_csv("data/economic_freedom.csv")

dataset = dm.clean_heritage_dataset(dataset)

print(tabulate(dataset, headers="keys", tablefmt="psql"))

print(dataset.count())

# Heritage Freedom Index Analysis

This project analyses the Heritage Foundation Economic Freedom Index using Python. The work focuses on cleaning the dataset, preparing it for analysis, and building a static Dash dashboard to answer five research questions with regional, country-level, and time-based visualisations.

## Project Overview

The project examines how major components of economic freedom relate to each other across countries and regions. The dataset is cleaned and filtered before being used in statistical analysis, clustering, and dashboard visualisation.

## Research Questions

1. How strongly are property rights linked to economic development across countries?
2. Can the government-size components be grouped using cluster analysis?
3. What relationships exist between government integrity and rule of law within the index?
4. Are there noticeable regional patterns in overall economic freedom scores?
5. How have key components of economic freedom evolved over time across regions?

## Work Completed

- cleaned and standardised the Heritage Economic Freedom dataset
- removed duplicates, missing rows, and weak country histories
- grouped countries into regions for regional comparisons
- measured relationships using correlation and linear regression
- applied K-means clustering to government spending and tax burden
- built an interactive Dash dashboard to present the results

## Tech Stack

- Python
- pandas
- NumPy
- SciPy
- scikit-learn
- matplotlib
- seaborn
- Dash
- dash-bootstrap-components

## Project Structure

```text
Heritage Freedom Index Analysis/
|-- analysis/
|   |-- analysis_rq1.py
|   |-- analysis_rq2.py
|   |-- analysis_rq3.py
|   |-- analysis_rq4.py
|   |-- analysis_rq5.py
|   `-- data_modelling.py
|-- data/
|   |-- economic_freedom.csv
|   `-- regions/
|-- main.py
|-- requirements.txt
`-- README.md
```

## How To Run

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the dashboard:

```bash
python main.py
```

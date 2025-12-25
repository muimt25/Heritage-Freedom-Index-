
"""                              Are there noticeable regional or continental patterns in overall economic freedom scores?                                """

""" 
Method:
    - Use group-cleaned dataset (df)
    - Build country → region mapping from Heritage region CSV files
    - Aggregate average overall score by region
    - Visualize using Plotly bar chart 
"""


import pandas as pd          # to work with dataset
from pathlib import Path     # Helps Python find files inside folders without changing the working directory often
import plotly.express as px  #for visualisation


def plot_regional_patterns(df: pd.DataFrame):  #defining the function to compare regions

    #This dicitionary links each region name to its csv file and the csv files contain the countires that belong to that region
    # Region CSV files (official Heritage groupings)
  
    region_files = {
        "Americas": "Americas.csv",
        "Asia-Pacific": "Asia-Pacific.csv",
        "Europe": "Europe.csv",
        "Middle East/North Africa": "Middle East or North Africa.csv",
        "Sub-Saharan Africa": "Sub-Saharan Africa.csv"
    }

    # Build country → region mapping
   
    country_to_region = {} ## Creating an empty dictionary that will store country and its region for all CSV files


    for region, filename in region_files.items():     ## Dictionary where the key is the region name and the value is the CSV file name  and
                                                      ## .items() is used because we need both the region name and the file name at the same time


        path = Path("data/regions") / filename

        # Read CSV correctly (skip metadata rows)
        region_df = pd.read_csv(
            path,
            sep=",",
            skiprows=4
        )

        # Map each country to its region
        for country in region_df["Country"].unique():    ## unique() to get each country only once
            country_to_region[country] = region

    # Apply region labels to cleaned dataset
 
    df = df.copy()                                       ## Creating a copy of the dataset to avoid changing the original data
    df["region"] = df["country"].map(country_to_region)  ## Add a new column with region names using the country-to-region mapping
    df = df.dropna(subset=["region"])                    ## Drop countries without region match

    
    # Aggregate: average overall score by region
   
    regional_summary = (
        df.groupby("region")["overall_score"]
        .mean()
        .reset_index()
        .sort_values(by="overall_score", ascending=False)
    )

    regional_summary["overall_score"] = regional_summary["overall_score"].round(2)  ## rounding to 2 decimals for ease

    # Crreating a bar chart showing average scores by region
    fig = px.bar(
        regional_summary,
        x="region",
        y="overall_score",
        color="region",
        color_discrete_sequence=px.colors.qualitative.Pastel,
        text="overall_score",
        title="Average Economic Freedom Score by Region (2005–2025)",
        labels={
            "region": "Region",
            "overall_score": "Average Score"
        },
        template="plotly_white"
    )

    fig.update_traces(textposition="outside")                     ## shows values above bars

    return fig

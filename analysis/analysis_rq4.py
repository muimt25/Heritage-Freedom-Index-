
#####################                  RQ4: Are there noticeable regional or continental patterns in overall economic freedom scores?          ############################

import pandas as pd          
from pathlib import Path     
import plotly.express as px 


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
   
    country_to_region = {} ## store country to region mapping


    for region, filename in region_files.items():     # Dictionary where the key is the region name and the value is the CSV file name  and
                                                    


        path = Path("data/regions") / filename

        # Read CSV correctly (skip metadata rows)
        region_df = pd.read_csv(
            path,
            sep=",",
            skiprows=4
        )

        # Map each country to its region
        for country in region_df["Country"].unique():   
            country_to_region[country] = region

    # Apply region labels to cleaned dataset
 
    df = df.copy()                                       # work on a copy of dataset
    df["region"] = df["country"].map(country_to_region)  # Add region column
    df = df.dropna(subset=["region"])                    # Drop countries without region match

    
    # Aggregate: average overall score by region
   
    regional_summary = (
        df.groupby("region")["overall_score"]
        .mean()
        .reset_index()
        .sort_values(by="overall_score", ascending=False)
    )

    regional_summary["overall_score"] = regional_summary["overall_score"].round(2)  # rounding to 2 decimals

    # # Crreating a bar chart showing average scores by region
    fig = px.bar(
        regional_summary,
        x="region",
        y="overall_score",
        color="region",
        text="overall_score",
        title="Regional Patterns",
        labels={
            "region": "Region",
            "overall_score": "Average Score"
        },
        template="plotly_white"
    )

    fig.update_traces(textposition="outside")                     ## shows values above bars

    return fig


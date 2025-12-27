# In this file we will be cleaning and modelling the dataset for further analysis


import pandas as pd
import numpy as np
def clean_heritage_dataset(df: pd.DataFrame, max_zero_count: int = 5) -> pd.DataFrame:

    # --- Removing the duplicates ---
    df = df.drop_duplicates()

    # --- Normalizing columns names ---
    df.columns = [col.strip().lower().replace(" ", "_") for col in df.columns]

    # --- Drop the unwanted the columns ---
    for col in ["judicial_effectiveness", "fiscal_health"]:
        if col in df.columns:
            df = df.drop(columns=[col])

    # --- Removing countries with very high missingness ---
    df = df.dropna()

    # --- Using zero tracker to filter out dataset more:
    zero_sum = track_zero_values(df)
    year_count = zero_sum["total_years"].max()

    is_max_years = zero_sum["total_years"] == year_count
    is_zero_ok = zero_sum["zero_count"] <= max_zero_count

    final_countries = zero_sum[is_max_years & is_zero_ok]["country"]
    df = df[df["country"].isin(final_countries)]

    return df


def track_zero_values(df: pd.DataFrame) -> pd.DataFrame:
    metric_values = [
        c for c in df.select_dtypes(include=[np.number]).columns
        if c != "index_year"
    ]

    countries = []

    for country, group in df.groupby("country"):
        data = {
            "country": country,
            "total_years": group["index_year"].nunique()
        }

        metric_data = group[metric_values]

        zero_count = (metric_data == 0).sum().sum()

        data["zero_count"] = int(zero_count)

        countries.append(data)

    final_df = pd.DataFrame(countries)

    return final_df

def prepare_integrity_rule_of_law_df(df: pd.DataFrame) -> pd.DataFrame:
    """
    Prepares dataset for RQ analysis.
    """

    rq_df = df[
        ["country", "index_year", "government_integrity", "property_rights"]
    ].dropna()

    return rq_df

def aggregate_by_region_year(df: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregates scores by region and year
    """
    return (
        df.groupby(["region", "index_year"])
        .agg({
            "government_integrity": "mean",
            "property_rights": "mean"
        })
        .reset_index()
    )




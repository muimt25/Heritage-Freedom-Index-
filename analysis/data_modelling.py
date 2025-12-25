# In this file we will be cleaning and modelling the dataset for further analysis
import pandas as pd
import numpy as np

def clean_heritage_dataset(df: pd.DataFrame, max_zero_count: int = 5) -> pd.DataFrame:

    # --- Removing the duplicates ---
    df = df.drop_duplicates()

    # --- Normalizing columns names ---
    df.columns = [col.strip().lower().replace(" ", "_") for col in df.columns]

    # --- Drop the unwanted the columns ---
    for col in ["judicial_effectiveness", "fiscal_health", "property_rights", "government_integrity", "judicial_effectiveness", "business_freedom", "labor_freedom", "monetary_freedom", "trade_freedom", "investment_freedom", "financial_freedom"]:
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

def government_size_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """
    Selects and returns the government-size related indicators for cluster analysis.
    """
    return df[
    [
        "country",
        "index_year",
        "government_spending",
        "tax_burden",
    ]
    ].copy()

def standardize_government_size_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """
    Standardizes government-size indicators using z-score normalization.
    """

    df_std = df.copy()

    for col in ["government_spending", "tax_burden"]:
        mean = df_std[col].mean()
        std = df_std[col].std()
        df_std[col] = (df_std[col] - mean) / std

    return df_std




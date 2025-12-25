# In this file we will be cleaning and modelling the dataset for further analysis
import pandas as pd
import numpy as np

def clean_heritage_dataset(df: pd.DataFrame, max_zero_count: int = 5) -> pd.DataFrame:

    # Removing the duplicates
    df = df.drop_duplicates()

    # Normalizing columns names
    df.columns = [col.strip().lower().replace(" ", "_") for col in df.columns]

    # Drop the unwanted the columns
    for col in ["judicial_effectiveness", "fiscal_health"]:
        if col in df.columns:
            df = df.drop(columns=[col])

    # Removing countries with very high missingness
    df = df.dropna()

    # Using zero tracker to filter out dataset more:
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

# Helper functions for each RQ:

def add_region_column(df: pd.DataFrame) -> pd.DataFrame:
   # Added a 'region' column using countryinfo's region field (Europe, Asia, Americas, Africa, Oceania).

    from countryinfo import CountryInfo

    # small fixes for common naming differences
    overrides = {
        "Congo, Dem. Rep.": "Congo, The Democratic Republic of the",
        "Congo, Rep.": "Congo",
        "Cote d'Ivoire": "Côte d'Ivoire",
        "Kyrgyz Republic": "Kyrgyzstan",
        "Korea, South": "Korea, Republic of",
        "Korea, North": "Korea, Democratic People's Republic of",
        "Russia": "Russian Federation",
        "Venezuela": "Venezuela, Bolivarian Republic of",
        "Iran": "Iran, Islamic Republic of",
        "Syria": "Syrian Arab Republic",
        "Laos": "Lao People's Democratic Republic",
        "Bolivia": "Bolivia, Plurinational State of",
        "Tanzania": "Tanzania, United Republic of",
        "Vietnam": "Viet Nam",
        "Brunei": "Brunei Darussalam",
        "Moldova": "Moldova, Republic of",
    }

    def to_region(country_name: str) -> str:
        name = overrides.get(country_name, country_name)
        try:
            info = CountryInfo(name).info()
            return info.get("region", "Unknown") or "Unknown"
        except Exception:
            return "Unknown"

    df = df.copy()
    df["region"] = df["country"].apply(to_region)
    return df


def get_rq_property_rights_df(df: pd.DataFrame) -> pd.DataFrame:
   # Minimal dataframe interface for the RQ: country, region, index_year, property_rights, overall_score
   
    required = ["country", "index_year", "property_rights", "overall_score", "region"]
    for col in required:
        if col not in df.columns:
            raise ValueError(f"Missing required column: {col}")

    out = df[required].copy()
    out = out.dropna()
    out = out.sort_values(["region", "country", "index_year"])
    return out




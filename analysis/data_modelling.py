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



def add_region_mapping(df: pd.DataFrame) -> pd.DataFrame:
    """
    Assigns each country to a macro-region.
    Ensures ALL countries in the dataset are mapped.
    """

    region_map = {
        # -------------------- EUROPE --------------------
        "Albania": "Europe",
        "Armenia": "Europe",
        "Austria": "Europe",
        "Azerbaijan": "Europe",
        "Belgium": "Europe",
        "Belarus": "Europe",
        "Bosnia and Herzegovina": "Europe",
        "Bulgaria": "Europe",
        "Croatia": "Europe",
        "Cyprus": "Europe",
        "Czech Republic": "Europe",
        "Denmark": "Europe",
        "Estonia": "Europe",
        "Finland": "Europe",
        "France": "Europe",
        "Georgia": "Europe",
        "Germany": "Europe",
        "Greece": "Europe",
        "Hungary": "Europe",
        "Iceland": "Europe",
        "Ireland": "Europe",
        "Italy": "Europe",
        "Latvia": "Europe",
        "Lithuania": "Europe",
        "Luxembourg": "Europe",
        "Malta": "Europe",
        "Moldova": "Europe",
        "Montenegro": "Europe",
        "Netherlands": "Europe",
        "North Macedonia": "Europe",
        "Norway": "Europe",
        "Poland": "Europe",
        "Portugal": "Europe",
        "Romania": "Europe",
        "Russia": "Europe",
        "Serbia": "Europe",
        "Slovakia": "Europe",
        "Slovenia": "Europe",
        "Spain": "Europe",
        "Sweden": "Europe",
        "Switzerland": "Europe",
        "Turkey": "Europe",
        "Türkiye": "Europe",
        "Ukraine": "Europe",
        "United Kingdom": "Europe",

        # -------------------- AMERICAS --------------------
        "Argentina": "Americas",
        "Bahamas": "Americas",
        "Barbados": "Americas",
        "Belize": "Americas",
        "Bolivia": "Americas",
        "Brazil": "Americas",
        "Canada": "Americas",
        "Chile": "Americas",
        "Colombia": "Americas",
        "Costa Rica": "Americas",
        "Dominican Republic": "Americas",
        "Ecuador": "Americas",
        "El Salvador": "Americas",
        "Guatemala": "Americas",
        "Guyana": "Americas",
        "Haiti": "Americas",
        "Honduras": "Americas",
        "Jamaica": "Americas",
        "Mexico": "Americas",
        "Nicaragua": "Americas",
        "Panama": "Americas",
        "Paraguay": "Americas",
        "Peru": "Americas",
        "Suriname": "Americas",
        "The Bahamas": "Americas",
        "Trinidad and Tobago": "Americas",
        "United States": "Americas",
        "Uruguay": "Americas",
        "Venezuela": "Americas",

        # -------------------- ASIA–PACIFIC --------------------
        "Australia": "Asia-Pacific",
        "Bangladesh": "Asia-Pacific",
        "Burma": "Asia-Pacific",
        "Brunei": "Asia-Pacific",
        "Cambodia": "Asia-Pacific",
        "China": "Asia-Pacific",
        "Fiji": "Asia-Pacific",
        "Hong Kong": "Asia-Pacific",
        "India": "Asia-Pacific",
        "Indonesia": "Asia-Pacific",
        "Japan": "Asia-Pacific",
        "Kazakhstan": "Asia-Pacific",
        "Kyrgyz Republic": "Asia-Pacific",
        "Laos": "Asia-Pacific",
        "Malaysia": "Asia-Pacific",
        "Mongolia": "Asia-Pacific",
        "Myanmar": "Asia-Pacific",
        "Nepal": "Asia-Pacific",
        "New Zealand": "Asia-Pacific",
        "Pakistan": "Asia-Pacific",
        "Philippines": "Asia-Pacific",
        "Singapore": "Asia-Pacific",
        "South Korea": "Asia-Pacific",
        "Sri Lanka": "Asia-Pacific",
        "Taiwan": "Asia-Pacific",
        "Tajikistan": "Asia-Pacific",
        "The Philippines": "Asia-Pacific",
        "Thailand": "Asia-Pacific",
        "Uzbekistan": "Asia-Pacific",
        "Vietnam": "Asia-Pacific",

        # -------------------- MIDDLE EAST & NORTH AFRICA --------------------
        "Algeria": "Middle East & North Africa",
        "Bahrain": "Middle East & North Africa",
        "Egypt": "Middle East & North Africa",
        "Iran": "Middle East & North Africa",
        "Israel": "Middle East & North Africa",
        "Jordan": "Middle East & North Africa",
        "Kuwait": "Middle East & North Africa",
        "Lebanon": "Middle East & North Africa",
        "Libya": "Middle East & North Africa",
        "Morocco": "Middle East & North Africa",
        "Oman": "Middle East & North Africa",
        "Qatar": "Middle East & North Africa",
        "Saudi Arabia": "Middle East & North Africa",
        "Tunisia": "Middle East & North Africa",
        "United Arab Emirates": "Middle East & North Africa",
        "Yemen": "Middle East & North Africa",

        # -------------------- SUB-SAHARAN AFRICA --------------------
        "Angola": "Sub-Saharan Africa",
        "Benin": "Sub-Saharan Africa",
        "Botswana": "Sub-Saharan Africa",
        "Burkina Faso": "Sub-Saharan Africa",
        "Cameroon": "Sub-Saharan Africa",
        "Chad": "Sub-Saharan Africa",
        "Congo, Dem. Rep.": "Sub-Saharan Africa",
        "Congo, Rep.": "Sub-Saharan Africa",
        "Cote d'Ivoire": "Sub-Saharan Africa",
        "Cabo Verde": "Sub-Saharan Africa",
        "Central African Republic": "Sub-Saharan Africa",
        "Côte d'Ivoire": "Sub-Saharan Africa",
        "Djibouti": "Sub-Saharan Africa",
        "Ethiopia": "Sub-Saharan Africa",
        "Equatorial Guinea": "Sub-Saharan Africa",
        "Eswatini": "Sub-Saharan Africa",
        "Gabon": "Sub-Saharan Africa",
        "Gambia": "Sub-Saharan Africa",
        "Ghana": "Sub-Saharan Africa",
        "Guinea": "Sub-Saharan Africa",
        "Guinea-Bissau": "Sub-Saharan Africa",
        "Kenya": "Sub-Saharan Africa",
        "Madagascar": "Sub-Saharan Africa",
        "Malawi": "Sub-Saharan Africa",
        "Mali": "Sub-Saharan Africa",
        "Mauritania": "Sub-Saharan Africa",
        "Mauritius": "Sub-Saharan Africa",
        "Mozambique": "Sub-Saharan Africa",
        "Namibia": "Sub-Saharan Africa",
        "Nigeria": "Sub-Saharan Africa",
        "Niger": "Sub-Saharan Africa",
        "Rwanda": "Sub-Saharan Africa",
        "Republic of Congo": "Sub-Saharan Africa",
        "Senegal": "Sub-Saharan Africa",
        "Sierra Leone": "Sub-Saharan Africa",
        "South Africa": "Sub-Saharan Africa",
        "Tanzania": "Sub-Saharan Africa",
        "The Gambia": "Sub-Saharan Africa",
        "Togo": "Sub-Saharan Africa",
        "Uganda": "Sub-Saharan Africa",
        "Zambia": "Sub-Saharan Africa",
        "Zimbabwe": "Sub-Saharan Africa",
    }

    # Apply mapping
    df["region"] = df["country"].map(region_map)

    # SAFETY CHECK: ensure no country is left unmapped
    unmapped = df[df["region"].isna()]["country"].unique()
    if len(unmapped) > 0:
        raise ValueError(
            f"Region mapping missing for countries: {unmapped}"
        )

    return df

print("All countries successfully mapped to regions.")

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




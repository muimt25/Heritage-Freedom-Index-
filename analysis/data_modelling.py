# In this file we clean the dataset and prepare dataframes for the analyses.
import numpy as np
import pandas as pd


REGION_MAP = {
    # Europe
    "Albania": "Europe", "Armenia": "Europe", "Austria": "Europe", "Azerbaijan": "Europe",
    "Belarus": "Europe", "Belgium": "Europe", "Bosnia and Herzegovina": "Europe",
    "Bulgaria": "Europe", "Croatia": "Europe", "Cyprus": "Europe", "Czech Republic": "Europe",
    "Denmark": "Europe", "Estonia": "Europe", "Finland": "Europe", "France": "Europe",
    "Georgia": "Europe", "Germany": "Europe", "Greece": "Europe", "Hungary": "Europe",
    "Iceland": "Europe", "Ireland": "Europe", "Italy": "Europe", "Latvia": "Europe",
    "Lithuania": "Europe", "Luxembourg": "Europe", "Malta": "Europe", "Moldova": "Europe",
    "North Macedonia": "Europe", "Netherlands": "Europe", "Norway": "Europe",
    "Poland": "Europe", "Portugal": "Europe", "Romania": "Europe", "Russia": "Europe",
    "Slovakia": "Europe", "Slovenia": "Europe", "Spain": "Europe", "Sweden": "Europe",
    "Switzerland": "Europe", "United Kingdom": "Europe",
    # Americas
    "Argentina": "Americas", "Barbados": "Americas", "Belize": "Americas",
    "Bolivia": "Americas", "Brazil": "Americas", "Canada": "Americas",
    "Chile": "Americas", "Colombia": "Americas", "Costa Rica": "Americas",
    "Dominican Republic": "Americas", "Ecuador": "Americas", "El Salvador": "Americas",
    "Guatemala": "Americas", "Guyana": "Americas", "Haiti": "Americas",
    "Honduras": "Americas", "Jamaica": "Americas", "Mexico": "Americas",
    "Nicaragua": "Americas", "Panama": "Americas", "Paraguay": "Americas",
    "Peru": "Americas", "Suriname": "Americas", "The Bahamas": "Americas",
    "Trinidad and Tobago": "Americas", "United States": "Americas", "Uruguay": "Americas",
    # Asia-Pacific
    "Australia": "Asia-Pacific", "Bangladesh": "Asia-Pacific", "Burma": "Asia-Pacific",
    "Cambodia": "Asia-Pacific", "China": "Asia-Pacific", "Fiji": "Asia-Pacific",
    "India": "Asia-Pacific", "Indonesia": "Asia-Pacific", "Japan": "Asia-Pacific",
    "Kazakhstan": "Asia-Pacific", "Kyrgyz Republic": "Asia-Pacific", "Laos": "Asia-Pacific",
    "Malaysia": "Asia-Pacific", "Mongolia": "Asia-Pacific", "Nepal": "Asia-Pacific",
    "New Zealand": "Asia-Pacific", "Pakistan": "Asia-Pacific", "Singapore": "Asia-Pacific",
    "South Korea": "Asia-Pacific", "Sri Lanka": "Asia-Pacific", "Taiwan": "Asia-Pacific",
    "Tajikistan": "Asia-Pacific", "Thailand": "Asia-Pacific",
    "The Philippines": "Asia-Pacific", "Vietnam": "Asia-Pacific",
    # Middle East/North Africa
    "Algeria": "Middle East/North Africa", "Bahrain": "Middle East/North Africa",
    "Egypt": "Middle East/North Africa", "Israel": "Middle East/North Africa",
    "Jordan": "Middle East/North Africa", "Kuwait": "Middle East/North Africa",
    "Lebanon": "Middle East/North Africa", "Morocco": "Middle East/North Africa",
    "Oman": "Middle East/North Africa", "Qatar": "Middle East/North Africa",
    "Saudi Arabia": "Middle East/North Africa", "Tunisia": "Middle East/North Africa",
    "United Arab Emirates": "Middle East/North Africa",
    # Sub-Saharan Africa
    "Benin": "Sub-Saharan Africa", "Botswana": "Sub-Saharan Africa",
    "Burkina Faso": "Sub-Saharan Africa", "Cabo Verde": "Sub-Saharan Africa",
    "Cameroon": "Sub-Saharan Africa", "Central African Republic": "Sub-Saharan Africa",
    "Chad": "Sub-Saharan Africa", "Djibouti": "Sub-Saharan Africa",
    "Equatorial Guinea": "Sub-Saharan Africa", "Eswatini": "Sub-Saharan Africa",
    "Ethiopia": "Sub-Saharan Africa", "Gabon": "Sub-Saharan Africa",
    "Ghana": "Sub-Saharan Africa", "Guinea": "Sub-Saharan Africa",
    "Guinea-Bissau": "Sub-Saharan Africa", "Kenya": "Sub-Saharan Africa",
    "Madagascar": "Sub-Saharan Africa", "Malawi": "Sub-Saharan Africa",
    "Mali": "Sub-Saharan Africa", "Mauritania": "Sub-Saharan Africa",
    "Mauritius": "Sub-Saharan Africa", "Mozambique": "Sub-Saharan Africa",
    "Namibia": "Sub-Saharan Africa", "Niger": "Sub-Saharan Africa",
    "Nigeria": "Sub-Saharan Africa", "Republic of Congo": "Sub-Saharan Africa",
    "Rwanda": "Sub-Saharan Africa", "Senegal": "Sub-Saharan Africa",
    "Sierra Leone": "Sub-Saharan Africa", "South Africa": "Sub-Saharan Africa",
    "Tanzania": "Sub-Saharan Africa", "The Gambia": "Sub-Saharan Africa",
    "Togo": "Sub-Saharan Africa", "Uganda": "Sub-Saharan Africa", "Zambia": "Sub-Saharan Africa",
}


def validate_required_columns(df: pd.DataFrame, required_cols: list[str]) -> None:
    missing = [col for col in required_cols if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(missing)}")


def clean_heritage_dataset(df: pd.DataFrame, max_zero_count: int = 5) -> pd.DataFrame:
    df = df.drop_duplicates()
    df.columns = [col.strip().lower().replace(" ", "_") for col in df.columns]

    for col in ["judicial_effectiveness", "fiscal_health"]:
        if col in df.columns:
            df = df.drop(columns=[col])

    df = df.dropna()

    zero_sum = track_zero_values(df)
    year_count = zero_sum["total_years"].max()
    final_countries = zero_sum[
        (zero_sum["total_years"] == year_count) & (zero_sum["zero_count"] <= max_zero_count)
    ]["country"]

    return df[df["country"].isin(final_countries)]


def track_zero_values(df: pd.DataFrame) -> pd.DataFrame:
    metric_values = [col for col in df.columns if df[col].dtype.kind in "if" and col != "index_year"]
    countries = []

    for country, group in df.groupby("country"):
        metric_data = group[metric_values]
        countries.append(
            {
                "country": country,
                "total_years": group["index_year"].nunique(),
                "zero_count": int((metric_data == 0).sum().sum()),
            }
        )

    return pd.DataFrame(countries)


def add_region_column(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    validate_required_columns(df, ["country"])
    df["region"] = df["country"].map(REGION_MAP)
    return df.dropna(subset=["region"])


def government_size_indicators(df: pd.DataFrame) -> pd.DataFrame:
    return df[["country", "index_year", "government_spending", "tax_burden"]].copy()


def standardize_government_size_indicators(df: pd.DataFrame) -> pd.DataFrame:
    df_std = df.copy()

    for col in ["government_spending", "tax_burden"]:
        mean = df_std[col].mean()
        std = df_std[col].std()
        df_std[col] = (df_std[col] - mean) / std

    return df_std


def prepare_integrity_rule_of_law_df(df: pd.DataFrame) -> pd.DataFrame:
    validate_required_columns(
        df,
        ["country", "index_year", "government_integrity", "property_rights"],
    )

    rq_df = df.copy()
    if "region" not in rq_df.columns:
        rq_df = add_region_column(rq_df)

    return rq_df[
        ["country", "region", "index_year", "government_integrity", "property_rights"]
    ].dropna()


def aggregate_by_region_year(df: pd.DataFrame) -> pd.DataFrame:
    validate_required_columns(df, ["region", "index_year", "government_integrity", "property_rights"])

    return (
        df.groupby(["region", "index_year"])
        .agg({"government_integrity": "mean", "property_rights": "mean"})
        .reset_index()
    )


def get_rq_property_rights_df(df: pd.DataFrame) -> pd.DataFrame:
    required_cols = ["country", "index_year", "property_rights", "overall_score", "region"]
    validate_required_columns(df, required_cols)
    return df[required_cols].copy().sort_values(["region", "country", "index_year"])


def get_numeric_components(df: pd.DataFrame, year_col: str = "index_year") -> list[str]:
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    return [col for col in numeric_cols if col != year_col]


def compute_region_year_trends(
    df: pd.DataFrame,
    components: list[str],
    region_col: str = "region",
    year_col: str = "index_year",
) -> pd.DataFrame:
    return df.groupby([region_col, year_col])[components].mean().reset_index()


def compute_start_end_changes(
    trends: pd.DataFrame,
    components: list[str],
    region_col: str = "region",
    year_col: str = "index_year",
) -> tuple[tuple[int, int], pd.DataFrame]:
    start_year = int(trends[year_col].min())
    end_year = int(trends[year_col].max())

    start = trends[trends[year_col] == start_year].set_index(region_col)[components]
    end = trends[trends[year_col] == end_year].set_index(region_col)[components]

    return (start_year, end_year), end - start

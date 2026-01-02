# In this file we will be cleaning and modelling the dataset for further analysis
import pandas as pd
import numpy as np

def clean_heritage_dataset(df: pd.DataFrame, max_zero_count: int = 5) -> pd.DataFrame:

    df = df.drop_duplicates()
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

    metric_values = []

    for col in df.columns:
        if df[col].dtype.kind in "if" and col != "index_year":
            metric_values.append(col)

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

def add_region_column(df: pd.DataFrame) -> pd.DataFrame:
    # maps countries to macro regions (Heritage style)

    region_map = {
        # Europe
        'Albania': 'Europe', 'Armenia': 'Europe', 'Austria': 'Europe', 'Azerbaijan': 'Europe',
        'Belarus': 'Europe', 'Belgium': 'Europe', 'Bosnia and Herzegovina': 'Europe',
        'Bulgaria': 'Europe', 'Croatia': 'Europe', 'Cyprus': 'Europe', 'Czech Republic': 'Europe',
        'Denmark': 'Europe', 'Estonia': 'Europe', 'Finland': 'Europe', 'France': 'Europe',
        'Georgia': 'Europe', 'Germany': 'Europe', 'Greece': 'Europe', 'Hungary': 'Europe',
        'Iceland': 'Europe', 'Ireland': 'Europe', 'Italy': 'Europe', 'Latvia': 'Europe',
        'Lithuania': 'Europe', 'Luxembourg': 'Europe', 'Malta': 'Europe', 'Moldova': 'Europe',
        'North Macedonia': 'Europe', 'Netherlands': 'Europe', 'Norway': 'Europe',
        'Poland': 'Europe', 'Portugal': 'Europe', 'Romania': 'Europe', 'Russia': 'Europe',
        'Slovakia': 'Europe', 'Slovenia': 'Europe', 'Spain': 'Europe', 'Sweden': 'Europe',
        'Switzerland': 'Europe', 'Türkiye': 'Europe', 'United Kingdom': 'Europe',

        # Americas
        'Argentina': 'Americas', 'Barbados': 'Americas', 'Belize': 'Americas',
        'Bolivia': 'Americas', 'Brazil': 'Americas', 'Canada': 'Americas',
        'Chile': 'Americas', 'Colombia': 'Americas', 'Costa Rica': 'Americas',
        'Dominican Republic': 'Americas', 'Ecuador': 'Americas', 'El Salvador': 'Americas',
        'Guatemala': 'Americas', 'Guyana': 'Americas', 'Haiti': 'Americas',
        'Honduras': 'Americas', 'Jamaica': 'Americas', 'Mexico': 'Americas',
        'Nicaragua': 'Americas', 'Panama': 'Americas', 'Paraguay': 'Americas',
        'Peru': 'Americas', 'Suriname': 'Americas', 'The Bahamas': 'Americas',
        'Trinidad and Tobago': 'Americas', 'United States': 'Americas', 'Uruguay': 'Americas',

        # Asia-Pacific
        'Australia': 'Asia-Pacific', 'Bangladesh': 'Asia-Pacific', 'Burma': 'Asia-Pacific',
        'Cambodia': 'Asia-Pacific', 'China': 'Asia-Pacific', 'Fiji': 'Asia-Pacific',
        'India': 'Asia-Pacific', 'Indonesia': 'Asia-Pacific', 'Japan': 'Asia-Pacific',
        'Kazakhstan': 'Asia-Pacific', 'Kyrgyz Republic': 'Asia-Pacific', 'Laos': 'Asia-Pacific',
        'Malaysia': 'Asia-Pacific', 'Mongolia': 'Asia-Pacific', 'Nepal': 'Asia-Pacific',
        'New Zealand': 'Asia-Pacific', 'Pakistan': 'Asia-Pacific', 'Singapore': 'Asia-Pacific',
        'South Korea': 'Asia-Pacific', 'Sri Lanka': 'Asia-Pacific', 'Taiwan': 'Asia-Pacific',
        'Tajikistan': 'Asia-Pacific', 'Thailand': 'Asia-Pacific',
        'The Philippines': 'Asia-Pacific', 'Vietnam': 'Asia-Pacific',

        # MENA
        'Algeria': 'MENA', 'Bahrain': 'MENA', 'Egypt': 'MENA', 'Israel': 'MENA',
        'Jordan': 'MENA', 'Kuwait': 'MENA', 'Lebanon': 'MENA', 'Morocco': 'MENA',
        'Oman': 'MENA', 'Qatar': 'MENA', 'Saudi Arabia': 'MENA',
        'Tunisia': 'MENA', 'United Arab Emirates': 'MENA',

        # Sub-Saharan Africa
        'Benin': 'Sub-Saharan Africa', 'Botswana': 'Sub-Saharan Africa',
        'Burkina Faso': 'Sub-Saharan Africa', 'Cabo Verde': 'Sub-Saharan Africa',
        'Cameroon': 'Sub-Saharan Africa', 'Central African Republic': 'Sub-Saharan Africa',
        'Chad': 'Sub-Saharan Africa', "Côte d'Ivoire": 'Sub-Saharan Africa',
        'Djibouti': 'Sub-Saharan Africa', 'Equatorial Guinea': 'Sub-Saharan Africa',
        'Eswatini': 'Sub-Saharan Africa', 'Ethiopia': 'Sub-Saharan Africa',
        'Gabon': 'Sub-Saharan Africa', 'Ghana': 'Sub-Saharan Africa',
        'Guinea': 'Sub-Saharan Africa', 'Guinea-Bissau': 'Sub-Saharan Africa',
        'Kenya': 'Sub-Saharan Africa', 'Madagascar': 'Sub-Saharan Africa',
        'Malawi': 'Sub-Saharan Africa', 'Mali': 'Sub-Saharan Africa',
        'Mauritania': 'Sub-Saharan Africa', 'Mauritius': 'Sub-Saharan Africa',
        'Mozambique': 'Sub-Saharan Africa', 'Namibia': 'Sub-Saharan Africa',
        'Niger': 'Sub-Saharan Africa', 'Nigeria': 'Sub-Saharan Africa',
        'Republic of Congo': 'Sub-Saharan Africa', 'Rwanda': 'Sub-Saharan Africa',
        'Senegal': 'Sub-Saharan Africa', 'Sierra Leone': 'Sub-Saharan Africa',
        'South Africa': 'Sub-Saharan Africa', 'Tanzania': 'Sub-Saharan Africa',
        'The Gambia': 'Sub-Saharan Africa', 'Togo': 'Sub-Saharan Africa',
        'Uganda': 'Sub-Saharan Africa', 'Zambia': 'Sub-Saharan Africa'
    }

    df = df.copy()
    df["region"] = df["country"].map(region_map)
    df = df.dropna(subset=["region"])
    return df

# Helper functions for each RQ:
def government_size_indicators(df: pd.DataFrame) -> pd.DataFrame:
    # Selects and returns the government-size related indicators for cluster analysis.

    return df[
    [
        "country",
        "index_year",
        "government_spending",
        "tax_burden",
    ]
    ].copy()

def standardize_government_size_indicators(df: pd.DataFrame) -> pd.DataFrame:
    # Standardizes government-size indicators using z-score normalization.

    df_std = df.copy()

    for col in ["government_spending", "tax_burden"]:
        mean = df_std[col].mean()
        std = df_std[col].std()
        df_std[col] = (df_std[col] - mean) / std

    return df_std

def prepare_integrity_rule_of_law_df(df: pd.DataFrame) -> pd.DataFrame:
    # Prepares dataset for RQ analysis.

    rq_df = df[
        ["country", "index_year", "government_integrity", "property_rights"]
    ].dropna()

    return rq_df

def aggregate_by_region_year(df: pd.DataFrame) -> pd.DataFrame:
    # Aggregates scores by region and year

    return (
        df.groupby(["region", "index_year"])
        .agg({
            "government_integrity": "mean",
            "property_rights": "mean"
        })
        .reset_index()
    )

# RQ1 Interface func
def get_rq_property_rights_df(df: pd.DataFrame) -> pd.DataFrame:
   # Required dataframe interface for the RQ1: country, region, index_year, property_rights, overall_score

    required_cols = ["country", "index_year", "property_rights", "overall_score", "region"]
    for col in required_cols:
        if col not in df.columns:
            raise ValueError(f"Missing required column: {col}")

    result = df[required_cols].copy()
    result = result.sort_values(["region", "country", "index_year"])
    return result

#RQ2 Interface func
def get_numeric_components(df: pd.DataFrame, year_col: str = "index_year") -> list[str]:
    # Returns numeric component columns, excluding the year column (panel time axis).
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    return [c for c in numeric_cols if c != year_col]

def compute_region_year_trends(
    df: pd.DataFrame,
    components: list[str],
    region_col: str = "region",
    year_col: str = "index_year",
) -> pd.DataFrame:
    # Aggregates panel data into region-year mean trends for each numeric component.
    trends = df.groupby([region_col, year_col])[components].mean().reset_index()
    return trends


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

    changes = end - start
    return (start_year, end_year), changes





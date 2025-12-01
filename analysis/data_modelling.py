# In this file we will be cleaning and modelling the dataset for further analysis
import pandas as pd


def clean_heritage_dataset(df: pd.DataFrame) -> pd.DataFrame:

    df = df.drop_duplicates()

    df = df.dropna()

    df = df.drop(columns=["Judicial Effectiveness", "Fiscal Health"])

    df.columns = [col.strip().lower().replace(" ", "_") for col in df.columns]

    return df
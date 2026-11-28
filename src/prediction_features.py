import numpy as np
import pandas as pd


def load_prediction_data(file_path):
    """
    Load rodent complaints with valid dates and tract matches.

    Returns
    -------
    pd.DataFrame
        Cleaned complaint records for geographic prediction.
    """
    columns = [
        "request_id", "created_date", "category_standardized",
        "tract_geoid", "tract_matched", "tract_match_ambiguous",
    ]
    rodent_chunks = []
    for chunk in pd.read_csv(
        file_path, usecols=columns, chunksize=100000,
        dtype={"tract_geoid": "string"}
    ):
        rodent = chunk[chunk["category_standardized"] == "RODENT"].copy()
        rodent_chunks.append(rodent)

    df = pd.concat(rodent_chunks, ignore_index=True)
    print("Total rodent complaints:", len(df))

    # Remove duplicate request IDs
    df = df.drop_duplicates(subset="request_id")

    # Convert complaint date
    df["created_date"] = pd.to_datetime(df["created_date"], errors="coerce")

    # Restrict analysis to 2023-2025
    df = df[df["created_date"].between("2023-01-01", "2025-12-31 23:59:59")].copy()

    # Require reliable tract matching
    matched = (df["tract_matched"].astype("string").str.lower().eq("true").fillna(False))
    ambiguous = (df["tract_match_ambiguous"].astype("string").str.lower().eq("true").fillna(True))
    df = df[df["tract_geoid"].notna() & matched & ~ambiguous].copy()

    print("Valid geographic complaints:", len(df))
    print("Unique census tracts:", df["tract_geoid"].nunique())

    return df


def build_monthly_panel(df, tract_ids=None):
    """
    Aggregate rodent complaints into census tract-month counts.

    tract_ids: Optional external list of all valid census
               tracts. If omitted, use observed tract IDs.
    """
    df = df.copy()
    df["month"] = (df["created_date"].dt.to_period("M").dt.to_timestamp())
    monthly = (df.groupby(["tract_geoid", "month"]).size().reset_index(name="complaints"))

    # Create complete monthly timeline
    months = pd.date_range("2023-01-01", "2025-12-01", freq="MS")

    if tract_ids is None:
        tract_ids = df["tract_geoid"].dropna().unique()

    index = pd.MultiIndex.from_product(
        [tract_ids, months], names=["tract_geoid", "month"]
    )
    panel = (
        monthly.set_index(["tract_geoid", "month"])
        .reindex(index, fill_value=0).reset_index()
    )

    return panel.sort_values(["tract_geoid", "month"]).reset_index(drop=True)


def create_prediction_features(panel):
    """
    Create time-series features for one-month-ahead
    rodent complaint prediction.

    Each row predicts complaints in its own month
    using only earlier months.
    """
    df = panel.sort_values(["tract_geoid", "month"]).copy()
    grouped = df.groupby("tract_geoid")["complaints"]

    # Previous monthly complaint counts
    for lag in [1, 2, 3, 12]:
        df[f"lag_{lag}"] = grouped.shift(lag)

    # Historical rolling averages (exclude target month)
    df["rolling_mean_3"] = (df.groupby("tract_geoid")["complaints"].transform(lambda x: x.shift(1).rolling(3).mean()))
    df["rolling_mean_6"] = (df.groupby("tract_geoid")["complaints"].transform(lambda x: x.shift(1).rolling(6).mean()))
    # Average complaints over the previous 12 months
    df["rolling_mean_12"] = (df.groupby("tract_geoid")["complaints"].transform(lambda x: x.shift(1).rolling(12).mean()))

    # Calendar features for the target month
    df["month_number"] = df["month"].dt.month
    df["month_sin"] = np.sin(2 * np.pi * df["month_number"] / 12)
    df["month_cos"] = np.cos(2 * np.pi * df["month_number"] / 12)

    # Remove rows without complete lag history
    df = df.dropna(
        subset=[
            "lag_1", "lag_2", "lag_3", "lag_12",
            "rolling_mean_3", "rolling_mean_6", "rolling_mean_12"
        ]
    ).reset_index(drop=True)

    return df

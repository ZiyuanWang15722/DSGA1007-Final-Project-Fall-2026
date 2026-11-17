
import pandas as pd


def load_rodent_complaints(file_path):
    """
    Load rodent complaints from the NYC housing dataset.

    Parameters
    ----------
    file_path : str or Path
        Path to the original CSV file.

    Returns
    -------
    pandas.DataFrame
        Rodent complaint records with relevant columns.
    """
    columns = [
        "request_id",
        "created_date",
        "category_standardized",
        "bbl",
        "residential_units",
        "number_of_buildings",
        "pluto_matched",
        "property_match_method",
        "borough",
        "tract_geoid"
    ]

    rodent_chunks = []

    for chunk in pd.read_csv(
        file_path,
        usecols=columns,
        chunksize=100000,
        dtype={"bbl": "string", "tract_geoid": "string"}
    ):
        rodent = chunk[
            chunk["category_standardized"] == "RODENT"
        ].copy()

        rodent_chunks.append(rodent)

    return pd.concat(rodent_chunks, ignore_index=True)


def filter_affected_properties(df):
    """
    Select rodent complaints from single-building
    properties with 1-9 residential units.
    """
    return df[
        df["residential_units"].between(1, 9)
        & (df["number_of_buildings"] == 1)
        & df["bbl"].notna()
        & (df["pluto_matched"] == True)
    ].copy()

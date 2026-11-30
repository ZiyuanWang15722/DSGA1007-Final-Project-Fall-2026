"""Shared data access for the rodent-complaint notebooks.

The raw file ``data/raw/nyc_housing_merged.csv`` is about 1 GB. Reading it once
and caching the rodent records in ``data/processed/rodent_complaints.csv`` (every
311 record whose standardized category is ``RODENT``, all columns kept) lets every
notebook start in seconds. The cache is rebuilt automatically from the raw file
when it is missing.
"""

from pathlib import Path

import pandas as pd

RAW_FILE = "nyc_housing_merged.csv"
RODENT_CACHE = "rodent_complaints.csv"

STUDY_MONTHS = pd.period_range("2023-01", "2025-12", freq="M")

BOROUGHS = ["Bronx", "Brooklyn", "Manhattan", "Queens", "Staten Island"]

# July 1 resident population, Census Bureau Vintage 2025 (NYC Planning, p. 26).
# Used by every notebook that needs complaint rates per resident.
BOROUGH_POPULATION = pd.DataFrame(
    {
        "Bronx": [1_380_478, 1_406_052, 1_406_332],
        "Brooklyn": [2_611_893, 2_658_657, 2_653_963],
        "Manhattan": [1_631_534, 1_665_510, 1_664_862],
        "Queens": [2_314_747, 2_367_034, 2_358_182],
        "Staten Island": [495_182, 499_572, 501_290],
    },
    index=pd.Index([2023, 2024, 2025], name="year"),
)
CITY_POPULATION = BOROUGH_POPULATION.sum(axis=1).rename("New York City")


def find_project_root(start=None):
    """Return the ``code`` directory that holds ``data/`` and ``src/``.

    Works when the notebook is opened from the repository root, from ``code``
    or from ``code/notebooks``.
    """
    start = Path.cwd() if start is None else Path(start)
    for directory in (start, *start.parents):
        for candidate in (directory, directory / "code"):
            if (candidate / "src").is_dir() and (candidate / "data").is_dir():
                return candidate
    raise FileNotFoundError("Open the notebook from the repository, code/ or code/notebooks/.")


def build_processed_files(root, chunksize=200_000):
    """Read the raw CSV once and write the rodent records to ``data/processed``."""
    raw_path = root / "data" / "raw" / RAW_FILE
    if not raw_path.is_file():
        raise FileNotFoundError(f"Place {RAW_FILE} at {raw_path}")
    out_dir = root / "data" / "processed"
    out_dir.mkdir(parents=True, exist_ok=True)

    rodent_parts = []
    reader = pd.read_csv(
        raw_path,
        chunksize=chunksize,
        low_memory=False,
        dtype={"bbl": "string", "tract_geoid": "string", "incident_zip": "string"},
    )
    for chunk in reader:
        rodent_parts.append(chunk.loc[chunk["category_standardized"].eq("RODENT")])

    pd.concat(rodent_parts, ignore_index=True).to_csv(out_dir / RODENT_CACHE, index=False)


def _cache_path(root, name):
    path = root / "data" / "processed" / name
    if not path.is_file():
        print(f"Building the cached rodent file from {RAW_FILE} (one-time, about 1-2 minutes)...")
        build_processed_files(root)
    return path


def load_rodent_complaints(root=None):
    """Load every RODENT complaint with parsed dates, a ``month`` period and clean borough names."""
    root = find_project_root() if root is None else root
    rodent = pd.read_csv(
        _cache_path(root, RODENT_CACHE),
        low_memory=False,
        dtype={"request_id": "string", "bbl": "string", "tract_geoid": "string",
               "incident_zip": "string"},
    )
    if rodent["request_id"].isna().any() or rodent["request_id"].duplicated().any():
        raise ValueError("Missing or repeated request IDs in the rodent file.")
    rodent["created_date"] = pd.to_datetime(rodent["created_date"], errors="coerce")
    rodent["closed_date"] = pd.to_datetime(rodent["closed_date"], errors="coerce")
    rodent["month"] = rodent["created_date"].dt.to_period("M")
    rodent["borough"] = rodent["borough"].astype("string").str.strip().str.title()
    return rodent.loc[rodent["month"].isin(STUDY_MONTHS)].reset_index(drop=True)


def monthly_population(months, area="city"):
    """July 1 population for each month: a Series for the city or a DataFrame by borough."""
    source = CITY_POPULATION if area == "city" else BOROUGH_POPULATION
    return source.loc[months.year].set_axis(months)


def monthly_counts(complaints, months=STUDY_MONTHS, by=None):
    """Count complaints per month (optionally per ``by`` column), filling empty months with 0."""
    if by is None:
        return complaints.groupby("month").size().reindex(months, fill_value=0)
    return (
        complaints.groupby(["month", by]).size().unstack(fill_value=0)
        .reindex(index=months, fill_value=0)
    )

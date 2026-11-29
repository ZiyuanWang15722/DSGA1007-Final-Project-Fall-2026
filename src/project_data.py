"""Shared data access for the rodent-complaint notebooks.

The raw file ``data/raw/nyc_housing_merged.csv`` is about 1 GB. Reading it once
and caching two small files in ``data/processed`` lets every notebook start in
seconds:

* ``rodent_complaints.csv`` - every 311 record whose standardized category is
  ``RODENT`` (all columns kept).
* ``monthly_counts_by_category.csv`` - complaint counts for every category by
  month, borough and agency. Used for negative-control comparisons.

Both caches are rebuilt automatically from the raw file when they are missing.
"""

from pathlib import Path

import numpy as np
import pandas as pd

RAW_FILE = "nyc_housing_merged.csv"
RODENT_CACHE = "rodent_complaints.csv"
CATEGORY_CACHE = "monthly_counts_by_category.csv"

STUDY_MONTHS = pd.period_range("2023-01", "2025-12", freq="M")
RULE_START = pd.Timestamp("2024-11-12")  # Citywide covered-bin rule for 1-9 unit buildings
FINES_START = pd.Timestamp("2025-01-02")

BOROUGHS = ["Bronx", "Brooklyn", "Manhattan", "Queens", "Staten Island"]

# July 1 resident population, Census Bureau Vintage 2025 (NYC Planning, p. 26).
# Same figures as notebooks 01 and 02.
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
    """Read the raw CSV once and write both cache files to ``data/processed``."""
    raw_path = root / "data" / "raw" / RAW_FILE
    if not raw_path.is_file():
        raise FileNotFoundError(f"Place {RAW_FILE} at {raw_path}")
    out_dir = root / "data" / "processed"
    out_dir.mkdir(parents=True, exist_ok=True)

    rodent_parts, count_parts = [], []
    keys = ["month", "category_standardized", "borough", "agency"]
    reader = pd.read_csv(
        raw_path,
        chunksize=chunksize,
        low_memory=False,
        dtype={"bbl": "string", "tract_geoid": "string", "incident_zip": "string"},
    )
    for chunk in reader:
        rodent_parts.append(chunk.loc[chunk["category_standardized"].eq("RODENT")])
        month = pd.to_datetime(chunk["created_date"], errors="coerce").dt.to_period("M")
        count_parts.append(
            chunk.assign(month=month.astype("string"))
            .groupby(keys, dropna=False).size().rename("complaints").reset_index()
        )

    pd.concat(rodent_parts, ignore_index=True).to_csv(out_dir / RODENT_CACHE, index=False)
    (
        pd.concat(count_parts, ignore_index=True)
        .groupby(keys, dropna=False)["complaints"].sum().reset_index()
        .to_csv(out_dir / CATEGORY_CACHE, index=False)
    )


def _cache_path(root, name):
    path = root / "data" / "processed" / name
    if not path.is_file():
        print(f"Building cached files from {RAW_FILE} (one-time, about 1-2 minutes)...")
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


def load_monthly_category_counts(root=None):
    """Monthly complaint counts by category (rows = months, columns = categories)."""
    root = find_project_root() if root is None else root
    counts = pd.read_csv(_cache_path(root, CATEGORY_CACHE))
    counts["month"] = pd.PeriodIndex(counts["month"], freq="M")
    table = (
        counts.loc[counts["month"].isin(STUDY_MONTHS)]
        .pivot_table(index="month", columns="category_standardized",
                     values="complaints", aggfunc="sum")
        .reindex(STUDY_MONTHS)
    )
    if table.isna().any().any() or table.eq(0).any().any():
        raise ValueError("Every category should have complaints in all 36 months.")
    return table.astype(int)


def monthly_population(months, area="city"):
    """July 1 population for each month: a Series for the city or a DataFrame by borough."""
    source = CITY_POPULATION if area == "city" else BOROUGH_POPULATION
    return source.loc[months.year].set_axis(months)


def flag_repeat_complaints(complaints, window_days=30, min_gap_days=1, key="bbl"):
    """Mark complaints followed by another complaint at the same property.

    A complaint is a repeat if another complaint with the same ``key`` was created
    more than ``min_gap_days`` and at most ``window_days`` after it. The minimum gap
    leaves out same-day duplicates (several people reporting one sighting).
    Rows without a ``key`` are dropped. Returns a copy with a boolean ``repeat`` column.
    """
    located = complaints.dropna(subset=[key, "created_date"]).sort_values([key, "created_date"])
    group = pd.factorize(located[key])[0].astype("float64")
    days = located["created_date"].to_numpy().astype("datetime64[s]").astype("int64") / 86_400
    # Sorting by (property, time) and offsetting each property far apart lets a single
    # binary search count later complaints at the same property within the window.
    position = group * 1e6 + days
    first_after_gap = np.searchsorted(position, position + min_gap_days, side="right")
    last_in_window = np.searchsorted(position, position + window_days, side="right")
    return located.assign(repeat=last_in_window > first_after_gap)


def monthly_counts(complaints, months=STUDY_MONTHS, by=None):
    """Count complaints per month (optionally per ``by`` column), filling empty months with 0."""
    if by is None:
        return complaints.groupby("month").size().reindex(months, fill_value=0)
    return (
        complaints.groupby(["month", by]).size().unstack(fill_value=0)
        .reindex(index=months, fill_value=0)
    )

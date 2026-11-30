"""Feature building for the RQ4 prediction notebook (06).

Assigns each rodent complaint to the 2020 census tract that contains its coordinates,
builds the census-tract by month panel, adds lag, rolling-mean and seasonal features,
runs the recursive multi-month forecast, and downloads the 2020 census-tract
boundaries used for the tract assignment and the map.
"""

import json
from pathlib import Path
from urllib.request import urlretrieve

import numpy as np
import pandas as pd
from matplotlib.path import Path as PolygonPath

TRACT_URL = "https://data.cityofnewyork.us/resource/63ge-mke6.geojson?$limit=5000"
TRACT_FILE = Path("data") / "raw" / "tracts" / "nyc_census_tracts_2020.geojson"


def assign_tracts(longitude, latitude, tracts):
    """Return the GEOID of the census tract containing each point (NaN outside every tract).

    ``tracts`` is the dict from ``load_tract_boundaries``. Each tract ring is tested only
    against the points inside its bounding box, so 100,000 points take a few seconds.
    """
    points = np.column_stack([np.asarray(longitude, dtype=float), np.asarray(latitude, dtype=float)])
    geoids = np.full(len(points), None, dtype=object)
    valid = np.isfinite(points).all(axis=1)
    for geoid, tract in tracts.items():
        for ring in tract["polygons"]:
            ring = np.asarray(ring, dtype=float)
            (x_min, y_min), (x_max, y_max) = ring.min(axis=0), ring.max(axis=0)
            candidates = np.flatnonzero(
                valid & (geoids == None)  # noqa: E711 (elementwise test on an object array)
                & (points[:, 0] >= x_min) & (points[:, 0] <= x_max)
                & (points[:, 1] >= y_min) & (points[:, 1] <= y_max)
            )
            if len(candidates):
                inside = PolygonPath(ring).contains_points(points[candidates])
                geoids[candidates[inside]] = geoid
    return pd.Series(geoids, dtype="string")


def load_prediction_data(file_path, tracts):
    """
    Load 2023-2025 rodent complaints and assign each one to a census tract.

    The ``tract_geoid`` column in the merged file does not match the complaint
    coordinates (about 0.1% of complaints fall inside the tract it names), so the
    tract is taken from the latitude and longitude instead, using the 2020 tract
    boundaries in ``tracts`` (from ``load_tract_boundaries``). Complaints without
    valid coordinates, or outside every tract, are dropped.

    Returns
    -------
    pd.DataFrame
        One row per complaint: request_id, created_date, latitude, longitude, tract_geoid.
    """
    columns = ["request_id", "created_date", "category_standardized", "latitude", "longitude"]
    rodent_chunks = []
    for chunk in pd.read_csv(file_path, usecols=columns, chunksize=100000):
        rodent_chunks.append(chunk[chunk["category_standardized"] == "RODENT"].copy())

    df = pd.concat(rodent_chunks, ignore_index=True).drop(columns="category_standardized")
    print("Total rodent complaints:", len(df))

    # Remove duplicate request IDs
    df = df.drop_duplicates(subset="request_id")

    # Convert complaint date and restrict analysis to 2023-2025
    df["created_date"] = pd.to_datetime(df["created_date"], errors="coerce")
    df = df[df["created_date"].between("2023-01-01", "2025-12-31 23:59:59")].copy()

    # Census tract from the complaint coordinates
    df["tract_geoid"] = assign_tracts(df["longitude"], df["latitude"], tracts).to_numpy()
    print("Without valid coordinates:", int(df[["latitude", "longitude"]].isna().any(axis=1).sum()))
    df = df[df["tract_geoid"].notna()].copy()

    print("Complaints assigned to a census tract:", len(df))
    print("Unique census tracts:", df["tract_geoid"].nunique())

    return df.reset_index(drop=True)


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


def features_from_history(history, month):
    """
    Build the model features for one target month from a
    tracts x months array of past complaint counts.

    history: 2-D array (or 3-D with simulations first), last
             column = the month just before ``month``. Needs
             at least 12 columns.
    month:   pd.Timestamp of the target month.

    Returns a DataFrame with the columns of
    ``create_prediction_features`` used by the models.
    """
    history = np.asarray(history, dtype=float)
    flat = history.reshape(-1, history.shape[-1])
    features = pd.DataFrame({
        "lag_1": flat[:, -1],
        "lag_2": flat[:, -2],
        "lag_3": flat[:, -3],
        "lag_12": flat[:, -12],
        "rolling_mean_3": flat[:, -3:].mean(axis=1),
        "rolling_mean_6": flat[:, -6:].mean(axis=1),
        "rolling_mean_12": flat[:, -12:].mean(axis=1),
    })
    features["month_sin"] = np.sin(2 * np.pi * month.month / 12)
    features["month_cos"] = np.cos(2 * np.pi * month.month / 12)
    return features


def recursive_forecast(model, panel, features, horizon=6,
                       n_simulations=500, seed=0):
    """
    Forecast several months ahead by feeding each month's
    prediction back in as history for the next month.

    Returns
    -------
    expected: pd.DataFrame
        Citywide expected complaints per future month, using
        predicted means as history.
    simulated: pd.DataFrame
        Citywide totals from ``n_simulations`` runs in which each
        tract's count is drawn from a Poisson distribution around
        the model's prediction before it is fed back in. The
        spread reflects month-to-month randomness only, not
        uncertainty in the model itself.
    """
    wide = panel.pivot(index="tract_geoid", columns="month",
                       values="complaints").sort_index(axis=1)
    history = wide.to_numpy(dtype=float)
    last_month = wide.columns.max()
    months = pd.date_range(last_month + pd.offsets.MonthBegin(1),
                           periods=horizon, freq="MS")

    rng = np.random.default_rng(seed)
    expected_history = history.copy()
    simulated_history = np.repeat(history[None, :, :], n_simulations, axis=0)
    expected, simulated = {}, {}

    for month in months:
        mean = np.maximum(model.predict(
            features_from_history(expected_history, month)[features]), 0)
        expected[month] = mean.sum()
        expected_history = np.column_stack([expected_history, mean])

        sim_mean = np.maximum(model.predict(
            features_from_history(simulated_history, month)[features]), 0)
        draws = rng.poisson(sim_mean).reshape(simulated_history.shape[:2])
        simulated[month] = draws.sum(axis=1)
        simulated_history = np.concatenate(
            [simulated_history, draws[:, :, None]], axis=2)

    expected = pd.Series(expected, name="expected").rename_axis("month").to_frame()
    simulated = pd.DataFrame(simulated).rename_axis(index="simulation", columns="month")
    return expected, simulated


def load_tract_boundaries(root, download=True):
    """
    Return NYC 2020 census tract boundaries as a dict
    {GEOID: {"name": neighborhood name, "borough": borough,
    "polygons": list of outer rings}}, downloading the
    GeoJSON from NYC Open Data on first use (about 8 MB).
    """
    path = Path(root) / TRACT_FILE
    if not path.is_file():
        if not download:
            raise FileNotFoundError(f"Tract boundaries not found at {path}")
        path.parent.mkdir(parents=True, exist_ok=True)
        print("Downloading 2020 census tract boundaries from NYC Open Data (one-time)...")
        partial = path.with_name(path.name + ".part")
        try:
            urlretrieve(TRACT_URL, partial)
        except OSError as err:  # URLError and HTTPError are subclasses of OSError
            partial.unlink(missing_ok=True)  # never leave a half-written file behind
            raise RuntimeError(
                f"Could not download the tract boundaries ({err}). Check the internet "
                f"connection and run again, or download {TRACT_URL} by hand and save it as {path}."
            ) from err
        partial.replace(path)

    tracts = {}
    for feature in json.loads(path.read_text())["features"]:
        geometry = feature["geometry"]
        polygons = (geometry["coordinates"] if geometry["type"] == "MultiPolygon"
                    else [geometry["coordinates"]])
        properties = feature["properties"]
        tracts[properties["geoid"]] = {
            "name": properties["ntaname"],
            "borough": properties["boroname"],
            "polygons": [polygon[0] for polygon in polygons],
        }
    return tracts

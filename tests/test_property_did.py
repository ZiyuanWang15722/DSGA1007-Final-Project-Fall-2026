"""Tests for the property-level DiD tools in ``src/property_did.py``."""

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm

from src.property_did import (calendar_terms, did_terms, normalize_bbl, poisson_did,
                              residential_lot_groups)


def make_panel(n_per_group=80, n_months=8, effect=-0.3, seed=0):
    """Small simulated lot-month panel: two groups, a common month effect and a post shift."""
    rng = np.random.default_rng(seed)
    months = pd.period_range("2024-09", periods=n_months, freq="M")
    lots = pd.DataFrame({"bbl": [f"{i:010d}" for i in range(2 * n_per_group)],
                         "treated": [0] * n_per_group + [1] * n_per_group})
    post = months >= pd.Period("2025-01", freq="M")
    month_effect = rng.normal(0, 0.2, n_months)
    rows = []
    for bbl, treated in zip(lots["bbl"], lots["treated"]):
        rate = np.exp(-0.5 + 0.4 * treated + month_effect + effect * treated * post)
        for month, y in zip(months, rng.poisson(rate)):
            rows.append({"bbl": bbl, "month": month, "complaints": int(y), "treated": treated})
    full = pd.DataFrame(rows)
    return full, lots, months, post


def test_normalize_bbl_strips_decimals_and_spaces():
    raw = pd.Series(["1016870040.00000000", " 2000010001 ", "3000010001"])
    assert normalize_bbl(raw).tolist() == ["1016870040", "2000010001", "3000010001"]


def test_poisson_did_matches_statsmodels_glm():
    """The cell-level fit must equal a Poisson GLM on every lot-month, clustered by lot."""
    full, lots, months, post = make_panel()
    counts = full.loc[full["complaints"] > 0]  # poisson_did only needs the non-zero rows
    fit = poisson_did(counts, lots, months, {"post": months[post]})

    X = pd.get_dummies(full["month"].astype(str), prefix="m", drop_first=True, dtype=float)
    X.insert(0, "treated", full["treated"].astype(float))
    X.insert(0, "constant", 1.0)
    X["post"] = full["treated"] * full["month"].isin(months[post]).astype(float)
    glm = sm.GLM(full["complaints"], X, family=sm.families.Poisson()).fit(
        cov_type="cluster", cov_kwds={"groups": full["bbl"].astype("category").cat.codes})

    assert fit.params["post"] == pytest.approx(glm.params["post"], abs=1e-8)
    assert fit.params["treated"] == pytest.approx(glm.params["treated"], abs=1e-8)
    # statsmodels scales the clustered covariance by G/(G-1) * (N-1)/(N-K); poisson_did uses
    # only the cluster factor G/(G-1), so remove the second factor before comparing.
    n, k = X.shape
    expected_se = glm.bse["post"] * np.sqrt((n - k) / (n - 1))
    assert fit.bse["post"] == pytest.approx(expected_se, rel=1e-6)
    assert fit.n_lot_months == len(full)


def test_poisson_did_recovers_a_known_effect():
    full, lots, months, post = make_panel(n_per_group=3000, effect=-0.3, seed=1)
    fit = poisson_did(full.loc[full["complaints"] > 0], lots, months, {"post": months[post]})
    assert fit.params["post"] == pytest.approx(-0.3, abs=0.05)
    assert fit.effect("post")["p-value"] < 0.001


def test_did_terms_cover_the_right_months():
    months = pd.period_range("2023-01", "2025-12", freq="M")
    terms = did_terms(months)
    assert len(terms["post"]) == 12 and terms["post"].min() == pd.Period("2025-01", freq="M")
    assert list(terms["nov_2024"]) == [pd.Period("2024-11", freq="M")]
    assert len(calendar_terms(months)) == 11  # February to December, January is the reference
    trend = did_terms(months, with_trend=True)["trend"]
    assert trend.iloc[0] == 0 and trend.iloc[12] == pytest.approx(1.0)  # measured in years


def test_residential_lot_groups_assigns_covered_and_comparison_lots():
    pluto = pd.DataFrame({
        "bbl": ["1", "2", "3", "4", "5", "6"],
        "unitsres": [2, 9, 10, 40, 12, 3],
        "numbldgs": [1, 2, 1, 1, 3, 1],
        "yearbuilt": [1920, 1950, 1960, 0, 1930, 2024],
        "cd": ["101", "101", "101", "109", "101", "101"],
        "borough": ["MN"] * 6,
    })
    groups = residential_lot_groups(pluto).set_index("bbl")["group"].to_dict()
    # lot 4 is in Manhattan CD9 (excluded), lot 5 is a multi-building 10+ lot,
    # lot 6 was built during the study period
    assert groups == {"1": "1–9 units", "2": "1–9 units", "3": "10+ units"}

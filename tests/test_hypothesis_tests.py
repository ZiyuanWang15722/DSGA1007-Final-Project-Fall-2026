"""Tests for the interrupted time-series tools in ``src/hypothesis_tests.py``."""

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm

from src.hypothesis_tests import fit_ols_hac, its_single_shift_design, pct

MONTHS = pd.period_range("2023-01", "2025-12", freq="M")


def test_pct_converts_log_changes():
    assert pct(0.0) == 0.0
    assert pct(np.log(0.9)) == pytest.approx(-10.0)


def test_single_shift_design_columns():
    design = its_single_shift_design(MONTHS)
    assert list(design.columns) == ["constant", "time", "sin_1", "cos_1",
                                    "nov_2024", "dec_2024", "post_2025"]
    assert design["post_2025"].sum() == 12
    assert design.loc[pd.Period("2024-11", freq="M"), "nov_2024"] == 1
    # A shorter window (Jan 2023-Aug 2025, as in specification A3) has an 8-month shift.
    short = its_single_shift_design(MONTHS[MONTHS <= pd.Period("2025-08", freq="M")])
    assert short["post_2025"].sum() == 8


def test_fit_ols_hac_matches_statsmodels():
    rng = np.random.default_rng(0)
    design = its_single_shift_design(MONTHS)
    y = pd.Series(design.to_numpy() @ rng.normal(size=design.shape[1]) + rng.normal(size=len(MONTHS)),
                  index=MONTHS)
    ours = fit_ols_hac(y, design, maxlags=3)
    reference = sm.OLS(y.to_numpy(), design.to_numpy()).fit(
        cov_type="HAC", cov_kwds={"maxlags": 3, "use_correction": True}, use_t=True)
    np.testing.assert_allclose(ours.params.to_numpy(), reference.params, rtol=1e-10)
    np.testing.assert_allclose(ours.bse.to_numpy(), reference.bse, rtol=1e-10)
    test = ours.t_test({"post_2025": 1})
    assert test["p_value"] == pytest.approx(reference.pvalues[-1], rel=1e-8)

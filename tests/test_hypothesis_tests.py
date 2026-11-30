"""Tests for the interrupted time-series tools in ``src/hypothesis_tests.py``."""

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm

from src.hypothesis_tests import (PRE_POLICY_END, fit_ols_hac, its_baseline_design, pct,
                                  pre_period_gap_test)

MONTHS = pd.period_range("2023-01", "2025-12", freq="M")
POST = MONTHS[MONTHS.year == 2025]


def simulated_outcome(seed=0):
    rng = np.random.default_rng(seed)
    design = its_baseline_design(MONTHS)
    y = design.to_numpy() @ rng.normal(size=design.shape[1]) + rng.normal(size=len(MONTHS))
    return pd.Series(y, index=MONTHS)


def test_pct_converts_log_changes():
    assert pct(0.0) == 0.0
    assert pct(np.log(0.9)) == pytest.approx(-10.0)


def test_baseline_design_columns():
    assert list(its_baseline_design(MONTHS).columns) == ["constant", "time", "sin_1", "cos_1"]
    dummies = its_baseline_design(MONTHS, month_dummies=True)
    assert dummies.shape[1] == 13
    assert dummies["time"].iloc[-1] == 35


def test_fit_ols_hac_matches_statsmodels():
    y = simulated_outcome()
    design = its_baseline_design(MONTHS)
    ours = fit_ols_hac(y, design, maxlags=3)
    reference = sm.OLS(y.to_numpy(), design.to_numpy()).fit(
        cov_type="HAC", cov_kwds={"maxlags": 3, "use_correction": True}, use_t=True)
    np.testing.assert_allclose(ours.params.to_numpy(), reference.params, rtol=1e-10)
    np.testing.assert_allclose(ours.bse.to_numpy(), reference.bse, rtol=1e-10)
    test = ours.t_test({"time": 1})
    assert test["p_value"] == pytest.approx(reference.pvalues[1], rel=1e-8)


def test_gap_uses_pre_period_only_and_matches_saturated_model():
    y = simulated_outcome()
    result = pre_period_gap_test(y, POST)
    pre = MONTHS <= PRE_POLICY_END
    assert pre.sum() == 22
    assert result.df_resid == 22 - 4

    # Same baseline as fitting the 22 pre-policy months alone.
    design = its_baseline_design(MONTHS)
    pre_fit = sm.OLS(y[pre].to_numpy(), design[pre].to_numpy()).fit()
    np.testing.assert_allclose(result.baseline.to_numpy(), design.to_numpy() @ pre_fit.params)

    # Same point estimate as one indicator per Nov 2024-Dec 2025 month, averaged over 2025.
    saturated = design.copy()
    for month in MONTHS[~pre]:
        saturated[str(month)] = (MONTHS == month).astype(float)
    full = sm.OLS(y.to_numpy(), saturated.to_numpy()).fit()
    assert result.estimate == pytest.approx(full.params[-12:].mean(), rel=1e-10)

    # Changing a post-policy month moves the gap but not the baseline.
    shifted = y.copy()
    shifted.iloc[-1] += 5
    moved = pre_period_gap_test(shifted, POST)
    np.testing.assert_allclose(moved.baseline.to_numpy(), result.baseline.to_numpy())
    assert moved.estimate == pytest.approx(result.estimate + 5 / 12)


def test_noise_variance_without_lags_is_residual_variance_over_h():
    y = simulated_outcome(1)
    result = pre_period_gap_test(y, POST, maxlags=0)
    resid = result.fit.resid.iloc[:, 0].to_numpy()
    s2 = resid @ resid / (len(resid) - 4)
    assert result.se_noise**2 == pytest.approx(s2 / 12)
    assert result.se**2 == pytest.approx(result.se_baseline**2 + result.se_noise**2)
    short = pre_period_gap_test(y, POST[:8], maxlags=0)
    assert short.se_noise**2 == pytest.approx(s2 / 8)

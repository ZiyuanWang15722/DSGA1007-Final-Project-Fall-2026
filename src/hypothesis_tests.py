"""Regression and testing tools for the policy-evaluation notebooks.

Everything here is written with NumPy, pandas and SciPy so the estimators are
transparent and easy to check:

* ``its_baseline_design`` - the interrupted time-series baseline: intercept, linear
  trend and seasonality, with no policy terms.
* ``pre_period_gap_test`` - fit that baseline on the pre-policy months only, project
  it forward and test whether the average post-policy gap is zero (notebook 03 and
  appendix A1).
* ``fit_ols_hac`` - OLS with Newey-West (Bartlett) standard errors. Accepts one
  outcome or several outcomes that share the same regressors (for example one
  column per borough) and then returns their joint covariance, which is what a
  cross-borough equality test needs.

* ``pct`` - convert a log change to a percent change.

The OLS-HAC estimator reproduces ``statsmodels`` ``OLS.fit(cov_type="HAC",
cov_kwds={"maxlags": 3, "use_correction": True}, use_t=True)``; ``tests/`` checks this.
"""

from dataclasses import dataclass
from itertools import product

import numpy as np
import pandas as pd
from scipy import stats

PRE_POLICY_END = pd.Period("2024-10", freq="M")


def its_baseline_design(months, harmonics=1, linear_trend=True, month_dummies=False):
    """Baseline design: intercept, linear trend and seasonality (no policy terms).

    Seasonality is either ``harmonics`` sine/cosine pairs or 11 calendar-month dummies.
    The trend counts months from the first month supplied (t = 0, 1, ...).
    """
    design = pd.DataFrame({"constant": 1.0}, index=months)
    if linear_trend:
        design["time"] = np.arange(len(months), dtype=float)
    if month_dummies:
        for month in range(2, 13):
            design[f"month_{month:02d}"] = (months.month == month).astype(float)
    else:
        angle = 2 * np.pi * (months.month.to_numpy() - 1) / 12
        for k in range(1, harmonics + 1):
            design[f"sin_{k}"] = np.sin(k * angle)
            design[f"cos_{k}"] = np.cos(k * angle)
    return design


@dataclass
class RegressionResult:
    """Coefficients, covariance and helpers for tests and confidence intervals."""

    params: pd.Series
    cov: pd.DataFrame
    df_resid: float
    resid: pd.DataFrame
    design: pd.DataFrame

    @property
    def bse(self):
        return pd.Series(np.sqrt(np.diag(self.cov)), index=self.params.index)

    def conf_int(self, alpha=0.05):
        margin = stats.t.ppf(1 - alpha / 2, self.df_resid) * self.bse
        return pd.DataFrame({"lower": self.params - margin, "upper": self.params + margin})

    def _restriction(self, weights):
        """Turn ``{coefficient name: weight}`` into a row vector."""
        row = pd.Series(0.0, index=self.params.index)
        for name, weight in weights.items():
            row[name] = weight
        return row.to_numpy()

    def t_test(self, weights, alpha=0.05):
        """Test a single linear combination of coefficients equal to zero (two-sided)."""
        r = self._restriction(weights)
        estimate = float(r @ self.params.to_numpy())
        se = float(np.sqrt(r @ self.cov.to_numpy() @ r))
        t_stat = estimate / se
        margin = stats.t.ppf(1 - alpha / 2, self.df_resid) * se
        return {
            "estimate": estimate, "se": se, "t": t_stat,
            "p_value": 2 * stats.t.sf(abs(t_stat), self.df_resid),
            "lower": estimate - margin, "upper": estimate + margin,
        }

    def wald_test(self, restrictions):
        """Joint F test that every linear combination in ``restrictions`` equals zero."""
        R = np.vstack([self._restriction(weights) for weights in restrictions])
        Rb = R @ self.params.to_numpy()
        middle = R @ self.cov.to_numpy() @ R.T
        q = R.shape[0]
        f_stat = float(Rb @ np.linalg.solve(middle, Rb)) / q
        return {"F": f_stat, "df_num": q, "df_den": self.df_resid,
                "p_value": stats.f.sf(f_stat, q, self.df_resid)}

    def predict(self, design, equation=None):
        """Fitted values for a design with the same columns (one equation at a time)."""
        params = self.params if equation is None else self.params.loc[equation]
        return design[params.index].to_numpy() @ params.to_numpy()


def bartlett_long_run_variance(scores, maxlags):
    """Newey-West estimate of the long-run covariance of time-ordered score rows."""
    S = scores.T @ scores
    for lag in range(1, maxlags + 1):
        weight = 1 - lag / (maxlags + 1)
        gamma = scores[lag:].T @ scores[:-lag]
        S += weight * (gamma + gamma.T)
    return S


def fit_ols_hac(outcomes, design, maxlags=3):
    """OLS with Newey-West standard errors (small-sample correction, t reference).

    ``outcomes`` may be a Series or a DataFrame whose columns share ``design``.
    With several columns the coefficients are indexed by (column, term) and the
    covariance includes the correlation between columns in the same month.
    """
    Y = outcomes.to_frame() if isinstance(outcomes, pd.Series) else outcomes
    X = design.to_numpy(dtype=float)
    n, k = X.shape
    xtx_inv = np.linalg.inv(X.T @ X)
    beta = xtx_inv @ X.T @ Y.to_numpy(dtype=float)  # k x equations
    resid = Y.to_numpy(dtype=float) - X @ beta

    equations = Y.shape[1]
    scores = np.hstack([X * resid[:, [j]] for j in range(equations)])  # n x (k * eq)
    bread = np.kron(np.eye(equations), xtx_inv)
    cov = bread @ bartlett_long_run_variance(scores, maxlags) @ bread * n / (n - k)

    if isinstance(outcomes, pd.Series):
        index = pd.Index(design.columns)
    else:
        index = pd.MultiIndex.from_tuples(list(product(Y.columns, design.columns)))
    return RegressionResult(
        params=pd.Series(beta.T.ravel(), index=index),
        cov=pd.DataFrame(cov, index=index, columns=index),
        df_resid=n - k,
        resid=pd.DataFrame(resid, index=Y.index, columns=Y.columns),
        design=design,
    )


@dataclass
class GapTestResult:
    """Average post-policy gap from a baseline fitted on pre-policy months only."""

    fit: RegressionResult
    baseline: pd.Series
    gaps: pd.Series
    estimate: float
    se: float
    se_baseline: float
    se_noise: float
    df_resid: float
    t: float
    p_value: float
    lower: float
    upper: float


def pre_period_gap_test(outcome, post_months, harmonics=1, linear_trend=True,
                        month_dummies=False, maxlags=3, alpha=0.05, pre_end=PRE_POLICY_END):
    """Fit the baseline on pre-policy months, project it forward and test the mean gap.

    The trend and seasonal terms are estimated from the months up to ``pre_end`` only,
    so post-policy data cannot shift the projected baseline. The gap for each month in
    ``post_months`` is observed minus projected; the estimate is their average. This is
    the same point estimate as fitting all months with one indicator per post-policy
    month (and per transition month) and averaging the post-policy indicators.

    The standard error combines two independent parts:

    * baseline uncertainty: ``xbar @ V @ xbar`` with ``V`` the Newey-West covariance
      of the pre-period coefficients and ``xbar`` the average post-period design row;
    * month-to-month noise in the post-period average: the variance of a mean of
      ``h`` consecutive errors, using the pre-period residual autocovariances with the
      same Bartlett weights and small-sample correction as the coefficient covariance.

    Inference uses a t distribution with the pre-period residual degrees of freedom.
    """
    months = outcome.index
    design = its_baseline_design(months, harmonics, linear_trend, month_dummies)
    pre = months <= pre_end
    fit = fit_ols_hac(outcome.loc[pre], design.loc[pre], maxlags)
    baseline = pd.Series(fit.predict(design), index=months)

    post_months = pd.PeriodIndex(post_months, freq="M")
    gaps = outcome.loc[post_months] - baseline.loc[post_months]
    estimate = float(gaps.mean())

    xbar = design.loc[post_months].mean().to_numpy()
    var_baseline = float(xbar @ fit.cov.to_numpy() @ xbar)

    resid = fit.resid.iloc[:, 0].to_numpy()
    n, k = len(resid), design.shape[1]
    h = len(post_months)
    var_noise = h * resid @ resid
    for lag in range(1, min(maxlags, h - 1) + 1):
        weight = 1 - lag / (maxlags + 1)
        var_noise += 2 * weight * (h - lag) * resid[lag:] @ resid[:-lag]
    var_noise = float(var_noise) / (n - k) / h**2

    se = float(np.sqrt(var_baseline + var_noise))
    t_stat = estimate / se
    margin = stats.t.ppf(1 - alpha / 2, fit.df_resid) * se
    return GapTestResult(
        fit=fit, baseline=baseline, gaps=gaps, estimate=estimate, se=se,
        se_baseline=float(np.sqrt(var_baseline)), se_noise=float(np.sqrt(var_noise)),
        df_resid=fit.df_resid, t=t_stat,
        p_value=float(2 * stats.t.sf(abs(t_stat), fit.df_resid)),
        lower=estimate - margin, upper=estimate + margin,
    )


def pct(log_change):
    """Convert a log change to a percent change: 100 * (exp(x) - 1)."""
    return 100 * (np.exp(log_change) - 1)

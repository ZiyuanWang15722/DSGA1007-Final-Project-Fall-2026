"""Regression and testing tools for the policy-evaluation notebooks.

Everything here is written with NumPy, pandas and SciPy so the estimators are
transparent and easy to check:

* ``its_design`` - the interrupted time-series design used in notebook 02.
* ``its_single_shift_design`` - the same design with one shift for all of 2025 (notebook 05).
* ``fit_ols_hac`` - OLS with Newey-West (Bartlett) standard errors. Accepts one
  outcome or several outcomes that share the same regressors (for example one
  column per borough) and then returns their joint covariance, which is what a
  cross-borough equality test needs.
* ``fit_ols_cluster`` - OLS with standard errors clustered by a group (property).
* ``sign_flip_test`` - exact randomization test for paired differences.
* ``holm`` - Holm step-down adjustment for a family of tests.

The OLS-HAC estimator reproduces ``statsmodels`` ``OLS.fit(cov_type="HAC",
cov_kwds={"maxlags": 3, "use_correction": True}, use_t=True)`` used in notebook 02.
"""

from dataclasses import dataclass
from itertools import product

import numpy as np
import pandas as pd
from scipy import stats

POLICY_TERMS = ["nov_2024", "dec_2024", "early_2025", "late_2025"]
EFFECT_TERMS = {"early_2025": "Jan–Jun 2025", "late_2025": "Jul–Dec 2025"}


def its_design(months, harmonics=1, linear_trend=True, month_dummies=False):
    """Design matrix: intercept, linear trend, seasonality and policy-period indicators.

    Seasonality is either ``harmonics`` sine/cosine pairs or 11 calendar-month dummies.
    November and December 2024 (rule announced, warnings only) get their own indicators
    so they do not shape the baseline or the 2025 estimates.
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
    design["nov_2024"] = (months == pd.Period("2024-11", freq="M")).astype(float)
    design["dec_2024"] = (months == pd.Period("2024-12", freq="M")).astype(float)
    design["early_2025"] = ((months.year == 2025) & (months.month <= 6)).astype(float)
    design["late_2025"] = ((months.year == 2025) & (months.month >= 7)).astype(float)
    return design


def its_single_shift_design(months, harmonics=1, linear_trend=True, month_dummies=False):
    """ITS design with one level shift for every 2025 month (``post_2025``).

    Same intercept, trend, seasonality and November/December 2024 indicators as
    ``its_design``; only the two half-year shifts are merged into one. To test a
    shorter post-policy window, pass ``months`` that stop earlier (for example
    January 2023-August 2025): the shift then covers only the months supplied.
    """
    design = its_design(months, harmonics, linear_trend, month_dummies)
    design = design.drop(columns=["early_2025", "late_2025"])
    design["post_2025"] = (months.year == 2025).astype(float)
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


def fit_ols_cluster(outcome, design, groups):
    """OLS with cluster-robust standard errors (Stata/statsmodels small-sample factor)."""
    X = design.to_numpy(dtype=float)
    y = np.asarray(outcome, dtype=float)
    n, k = X.shape
    xtx_inv = np.linalg.inv(X.T @ X)
    beta = xtx_inv @ X.T @ y
    resid = y - X @ beta

    codes, uniques = pd.factorize(pd.Series(groups), sort=False)
    G = len(uniques)
    cluster_scores = np.zeros((G, k))
    np.add.at(cluster_scores, codes, X * resid[:, None])
    factor = G / (G - 1) * (n - 1) / (n - k)
    cov = xtx_inv @ (cluster_scores.T @ cluster_scores) @ xtx_inv * factor
    return RegressionResult(
        params=pd.Series(beta, index=design.columns),
        cov=pd.DataFrame(cov, index=design.columns, columns=design.columns),
        df_resid=G - 1,
        resid=pd.DataFrame({"resid": resid}, index=design.index),
        design=design,
    )


def same_month_log_change(series, earlier_year, later_year, calendar_months):
    """Log change between the same calendar months of two years (one value per month)."""
    def values(year):
        index = pd.PeriodIndex([f"{year}-{m:02d}" for m in calendar_months], freq="M")
        return series.loc[index].to_numpy(dtype=float)

    return pd.Series(np.log(values(later_year) / values(earlier_year)),
                     index=pd.Index(list(calendar_months), name="month"))


def sign_flip_test(differences):
    """Exact two-sided randomization test that paired differences are centred on zero.

    Under the null hypothesis each difference is equally likely to be positive or
    negative, so every one of the 2^n sign patterns is equally likely. The p-value is
    the share of patterns whose mean is at least as far from zero as the observed mean.
    """
    d = np.asarray(differences, dtype=float)
    signs = np.array(list(product([1.0, -1.0], repeat=len(d))))
    null_means = signs @ d / len(d)
    observed = d.mean()
    p_value = np.mean(np.abs(null_means) >= abs(observed) - 1e-12)
    return {"mean": observed, "p_value": p_value, "permutations": len(signs),
            "null_means": null_means}


def holm(p_values):
    """Holm step-down adjusted p-values (controls the family-wise error rate)."""
    p = pd.Series(p_values, dtype=float)
    order = p.sort_values().index
    m = len(p)
    adjusted = pd.Series(index=order, dtype=float)
    running = 0.0
    for rank, name in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[name]))
        adjusted[name] = running
    return adjusted.reindex(p.index)

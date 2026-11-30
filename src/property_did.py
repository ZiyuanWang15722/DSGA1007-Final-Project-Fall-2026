"""Property-level difference-in-differences tools (notebook 04).

The building-size comparison needs every residential property in the city, not
only properties that appear in the complaint data. Selecting properties because
they had complaints before the rule builds in regression to the mean: a small
building that happened to get a complaint usually gets fewer later, with or
without a policy. This module therefore takes the property list from PLUTO, the
city's tax-lot database, and attaches rodent complaints to it.

* ``load_pluto`` - read (and on first use download) the PLUTO columns we need.
* ``residential_lot_groups`` - 1-9 unit lots (covered by the rule) and 10+ unit
  single-building lots (not covered).
* ``lot_month_counts`` - rodent complaints per lot and month (only non-zero rows).
* ``poisson_did`` - Poisson DiD on all lot-months with standard errors clustered
  by lot, computed without building the full lot-month table.
* ``group_month_rates`` - complaints per 1,000 lots by group and month.
* ``calendar_terms`` / ``did_terms`` - the DiD terms shared by notebooks 04, 05 and
  appendix A2 (group-specific seasonality, warning months, post period, optional trend).
"""

from dataclasses import dataclass
from pathlib import Path
from urllib.request import urlretrieve

import numpy as np
import pandas as pd
from scipy import stats

PLUTO_COLUMNS = ["bbl", "borough", "cd", "bldgclass", "landuse", "numbldgs", "unitsres",
                 "unitstotal", "yearbuilt", "latitude", "longitude", "version"]
PLUTO_URL = ("https://data.cityofnewyork.us/resource/64uk-42ks.csv"
             f"?$select={','.join(PLUTO_COLUMNS)}&$limit=2000000")
PLUTO_FILE = Path("data") / "raw" / "pluto" / "pluto_subset.csv"
WEST_HARLEM_CD = "109"  # Manhattan Community District 9: containerization required for all buildings
RULE_MONTH = pd.Period("2024-11", freq="M")  # rule begins November 12, 2024 (warnings only)
POLICY_START = pd.Period("2025-01", freq="M")  # fines begin January 2, 2025


def load_pluto(root, download=True):
    """Return one row per tax lot from PLUTO, downloading the file on first use."""
    path = Path(root) / PLUTO_FILE
    if not path.is_file():
        if not download:
            raise FileNotFoundError(f"PLUTO file not found at {path}")
        path.parent.mkdir(parents=True, exist_ok=True)
        print("Downloading PLUTO from NYC Open Data (about 80 MB, one-time)...")
        partial = path.with_name(path.name + ".part")
        try:
            urlretrieve(PLUTO_URL, partial)
        except OSError as err:  # URLError and HTTPError are subclasses of OSError
            partial.unlink(missing_ok=True)  # never leave a half-written file behind
            raise RuntimeError(
                f"Could not download PLUTO ({err}). Check the internet connection and run "
                f"again, or download {PLUTO_URL} by hand and save it as {path}."
            ) from err
        partial.replace(path)
    pluto = pd.read_csv(path, dtype={"bbl": "string", "cd": "string", "borough": "string"})
    pluto["bbl"] = normalize_bbl(pluto["bbl"])
    if pluto["bbl"].duplicated().any():
        raise ValueError("PLUTO should have one row per BBL.")
    return pluto


def normalize_bbl(bbl):
    """Turn BBL values such as '1016870040.00000000' into the 10-digit string '1016870040'."""
    return bbl.astype("string").str.replace(r"\.0+$", "", regex=True).str.strip()


def residential_lot_groups(pluto, include_multi_building_small=True,
                           exclude_cds=(WEST_HARLEM_CD,), built_before=2023):
    """Assign residential lots to the covered (1-9 units) and comparison (10+ units) groups.

    PLUTO reports residential units for the whole lot. On a lot with one building that
    is the building's count. On a lot with several buildings and 1-9 units in total,
    every building has at most 9 units, so the lot is covered either way (often a house
    plus a garage). A 10+ unit lot with several buildings could be several small
    buildings, so only single-building 10+ lots enter the comparison group.

    Lots built in or after ``built_before`` are dropped so every lot exists for the
    whole study period (a year built of 0 means unknown and is kept).
    """
    lots = pluto.loc[pluto["unitsres"].ge(1) & pluto["numbldgs"].ge(1)].copy()
    lots = lots.loc[lots["yearbuilt"].fillna(0).lt(built_before)]
    small = lots["unitsres"].le(9)
    if not include_multi_building_small:
        small &= lots["numbldgs"].eq(1)
    large = lots["unitsres"].ge(10) & lots["numbldgs"].eq(1)
    lots = lots.loc[small | large].copy()
    lots["treated"] = lots["unitsres"].le(9).astype(int)
    lots["group"] = np.where(lots["treated"].eq(1), "1–9 units", "10+ units")
    if exclude_cds:
        lots = lots.loc[~lots["cd"].isin(list(exclude_cds))]
    return lots[["bbl", "group", "treated", "unitsres", "numbldgs", "cd", "borough"]].reset_index(drop=True)


def lot_month_counts(complaints, lots, months):
    """Rodent complaints per lot and month for lots in ``lots`` (zero rows are left out)."""
    located = complaints.assign(bbl=normalize_bbl(complaints["bbl"]))
    located = located.loc[located["bbl"].isin(lots["bbl"]) & located["month"].isin(months)]
    counts = located.groupby(["bbl", "month"]).size().rename("complaints").reset_index()
    return counts.merge(lots[["bbl", "treated"]], on="bbl", how="left", validate="many_to_one")


def group_month_rates(counts, lots, months):
    """Monthly complaints per 1,000 lots, one column per group."""
    totals = (counts.groupby(["treated", "month"])["complaints"].sum()
              .unstack(0).reindex(index=months, columns=[0, 1], fill_value=0).fillna(0))
    sizes = lots.groupby("treated").size().reindex([0, 1])
    rates = totals.div(sizes) * 1000
    rates.columns = ["10+ units", "1–9 units"]
    return rates


@dataclass
class PoissonDiDResult:
    """Coefficients, clustered covariance and helpers for a Poisson DiD fit."""

    params: pd.Series
    cov: pd.DataFrame
    n_lots: int
    n_lot_months: int

    @property
    def bse(self):
        return pd.Series(np.sqrt(np.diag(self.cov)), index=self.params.index)

    def effect(self, term, alpha=0.05):
        """Percent effect exp(b) - 1 with a Wald confidence interval and two-sided p-value."""
        b, se = self.params[term], self.bse[term]
        z = stats.norm.ppf(1 - alpha / 2)
        return {"Effect (%)": 100 * np.expm1(b), "95% CI lower (%)": 100 * np.expm1(b - z * se),
                "95% CI upper (%)": 100 * np.expm1(b + z * se),
                "p-value": 2 * stats.norm.sf(abs(b / se)), "Coefficient": b, "SE": se}

    def wald_test(self, terms):
        """Joint chi-square test that all ``terms`` are zero."""
        b = self.params[terms].to_numpy()
        chi2 = float(b @ np.linalg.solve(self.cov.loc[terms, terms].to_numpy(), b))
        return {"chi2": chi2, "df": len(terms), "p-value": stats.chi2.sf(chi2, len(terms))}


def cell_design(months, group_terms):
    """Design matrix for the 2 x len(months) group-month cells.

    Columns: an intercept, a group indicator, month fixed effects (first month is the
    reference) and one column per entry of ``group_terms``. Each entry maps a name to
    the months it covers; the column equals 1 for the covered group in those months.
    An entry can instead be a Series of numbers indexed by month (for example a time
    trend); the column then takes that value for the covered group and 0 otherwise.
    """
    cells = pd.MultiIndex.from_product([[0, 1], months], names=["treated", "month"])
    design = pd.DataFrame(index=cells)
    design["constant"] = 1.0
    design["treated"] = cells.get_level_values("treated").astype(float)
    month_of_cell = cells.get_level_values("month")
    for month in months[1:]:
        design[f"m_{month}"] = (month_of_cell == month).astype(float)
    for name, covered in group_terms.items():
        if isinstance(covered, pd.Series):
            values = covered.reindex(month_of_cell).fillna(0.0).to_numpy(dtype=float)
            design[name] = design["treated"].to_numpy() * values
        else:
            design[name] = ((design["treated"] == 1) & month_of_cell.isin(covered)).astype(float)
    return design


def poisson_did(counts, lots, months, group_terms, max_iter=100, tol=1e-10):
    """Poisson DiD on every lot-month, with standard errors clustered by lot.

    Model: log E[y_it] = a + b * treated_i + month_t + sum_k d_k * term_k(i, t). All
    regressors vary only by group and month, so the likelihood depends on the data
    through group-month totals and the fit runs on 2 x T cells with the lot count as
    exposure. The clustered (sandwich) covariance still uses each lot's own complaints:
    a lot's score is sum_t x_gt (y_it - mu_gt), which is computed from the non-zero
    lot-month rows plus a group-level term shared by all its lots.
    """
    design = cell_design(months, group_terms)
    X = design.to_numpy()
    n_cells, k = X.shape
    group_size = lots.groupby("treated").size().reindex([0, 1]).to_numpy(dtype=float)
    exposure = np.repeat(group_size, len(months))

    in_window = counts.loc[counts["month"].isin(months)]
    cell_totals = (in_window.groupby(["treated", "month"])["complaints"].sum()
                   .reindex(design.index, fill_value=0).to_numpy(dtype=float))

    # Newton-Raphson for the Poisson likelihood on the cells.
    beta = np.zeros(k)
    beta[0] = np.log(cell_totals.sum() / exposure.sum())
    for _ in range(max_iter):
        mu = exposure * np.exp(X @ beta)
        step = np.linalg.solve(X.T @ (X * mu[:, None]), X.T @ (cell_totals - mu))
        beta += step
        if np.max(np.abs(step)) < tol:
            break
    else:
        raise RuntimeError("Poisson fit did not converge.")
    mu_per_lot = np.exp(X @ beta)  # expected complaints for one lot in each cell
    bread = X.T @ (X * (exposure * mu_per_lot)[:, None])

    # Lot scores: a_i - c_g, with a_i = sum_t x_gt y_it and c_g = sum_t x_gt mu_gt.
    cell_position = pd.Series(np.arange(n_cells), index=design.index)
    rows = cell_position.loc[list(zip(in_window["treated"], in_window["month"]))].to_numpy()
    weighted = X[rows] * in_window["complaints"].to_numpy(dtype=float)[:, None]
    a = pd.DataFrame(weighted).groupby(in_window["bbl"].to_numpy()).sum()
    a_group = in_window.groupby("bbl")["treated"].first().reindex(a.index).to_numpy()

    meat = np.zeros((k, k))
    for g in (0, 1):
        in_g = slice(g * len(months), (g + 1) * len(months))
        c_g = X[in_g].T @ mu_per_lot[in_g]
        a_g = a.to_numpy()[a_group == g]
        sum_a = a_g.sum(axis=0)
        meat += a_g.T @ a_g - np.outer(c_g, sum_a) - np.outer(sum_a, c_g) + group_size[g] * np.outer(c_g, c_g)

    n_lots = int(group_size.sum())
    bread_inv = np.linalg.inv(bread)
    cov = bread_inv @ meat @ bread_inv * n_lots / (n_lots - 1)
    return PoissonDiDResult(
        params=pd.Series(beta, index=design.columns),
        cov=pd.DataFrame(cov, index=design.columns, columns=design.columns),
        n_lots=n_lots,
        n_lot_months=n_lots * len(months),
    )


def calendar_terms(months):
    """Group-specific seasonality: one indicator per calendar month, January as reference."""
    return {f"season_{k:02d}": months[months.month == k] for k in range(2, 13)}


def did_terms(months, with_trend=False):
    """Terms of the main DiD: post period, the two warning months and group seasonality.

    With ``with_trend=True`` a linear trend for the covered group is added (years since
    the first month), as in appendix A2.
    """
    terms = {"post": months[months >= POLICY_START],
             "nov_2024": months[months == RULE_MONTH],
             "dec_2024": months[months == pd.Period("2024-12", freq="M")],
             **calendar_terms(months)}
    if with_trend:
        terms["trend"] = pd.Series(np.arange(len(months)) / 12, index=months)
    return terms

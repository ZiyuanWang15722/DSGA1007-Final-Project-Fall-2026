# The Effect of NYC's Covered-Bin Rule on Rodent Complaints

Final group project for NYU DS-GA 1007: Programming for Data Science, Fall 2026.
**Team Big Water Theory:** Hangyu Tian (ht2447), Ziyuan Wang (zw5678), Muqing Zhao (mz3432).

## Policy background

Starting November 12, 2024, New York City required residential buildings with **1–9 units** to put trash out in securely lidded bins, so rats cannot reach food waste. After a warning period, fines began on January 2, 2025. Buildings with 10 or more units were not covered by this rule.

We use 311 rodent complaints from January 2023 to December 2025 to ask whether complaints fell after the rule, whether the fall was larger at the buildings the rule covers, whether this held in every borough, and whether past complaints can show the city where to look next.

## Research questions

| RQ | Notebook title | File | Method |
|---|---|---|---|
| — | Data Exploration | `01_data_exploration` | Data checks, seasonality, complaints by borough and building size |
| **RQ1.1** | Did citywide complaints fall below the pre-policy trend? | `02_citywide_rodent_its` | Interrupted time series on the monthly rate per 10,000 residents, one 2025 shift (size of the gap only) |
| **RQ1.2** | Is the citywide decline statistically significant? | `03_policy_hypothesis_tests` | ITS hypothesis test with Newey–West standard errors, three specifications |
| **RQ2** | Did the rule reduce complaints? Covered (1–9 unit) vs. uncovered (10+ unit) buildings | `04_property_poisson_did` | Poisson difference-in-differences on PLUTO tax lots, with a placebo test |
| **RQ3** | Did the rule work in every borough? | `05_borough_did` | The RQ2 model fit separately in each borough, plus a test of equal effects |
| **RQ4** | Can past complaints forecast complaints in each census tract and citywide? | `06_rodent_prediction` | Poisson gradient boosting on a census-tract panel, compared with two baselines |

**How the questions fit together.** RQ1 asks whether complaints fell citywide. A citywide before/after comparison cannot separate the rule from other changes in the city, so **RQ2 is the main test of the policy**: the rule covers only 1–9 unit buildings, so if it worked, complaints there should fall more than at 10+ unit buildings, which went through the same citywide changes. RQ3 checks whether that effect holds in each borough, and RQ4 turns the data into a forecast that could guide where the city looks next.

Each notebook opens with its research question, a numbered list of sections that matches its headings, and its main result.

## Key findings

**RQ1.1 and RQ1.2: Citywide decline.** After accounting for the pre-policy trend and seasonality, complaints in 2025 were about 11–13% below the projected path. Notebook 02 (RQ1.1) measures the gap with one 2025 shift on the monthly rate: −0.44 per 10,000 residents (−12.5%), growing toward the end of the year. Notebook 03 (RQ1.2) tests whether it is significant. The size of the estimate barely changes across specifications, but its significance depends on which months are used.

| Specification (notebook 03, log rate) | Gap vs. baseline | 95% CI | p-value |
|---|---|---|---|
| Trend + seasonality, Jan–Aug 2025 | −10.9% | −17.1% to −4.3% | 0.003 |
| Trend + seasonality, all of 2025 | −11.4% | −28.2% to +9.5% | 0.252 |

Notebook 03 explains why we report both rows.

**RQ2: Did the rule reduce complaints?** After the rule, complaints at 1–9 unit lots fell **15.2%** more than at 10+ unit lots (95% CI −22.6% to −7.0%, p = 0.0004; 27.3 million lot-months). A placebo test that pretends the rule started in January 2024 finds no effect (−2.4%, p = 0.44), which supports the comparison.

**RQ3: Did it work in every borough?** The estimated effect is negative in all four boroughs we could estimate, and the differences between them are not statistically significant (equal-effects test p = 0.73). Manhattan gives the cleanest result (−16.1%, p = 0.013, with a non-significant placebo). Brooklyn's estimate is significant, but its placebo test is too (−19.3%, p < 0.001), so it should be read with caution; appendix A2 shows the Brooklyn effect disappears once its pre-existing trend is included. Staten Island has too few large buildings to estimate.

| Borough | Rule effect | p-value | Placebo (Jan 2024) | Placebo p |
|---|---|---|---|---|
| Manhattan | −16.1% | 0.013 | −4.4% | 0.537 |
| Brooklyn | −17.5% | < 0.001 | −19.3% | < 0.001 |
| Bronx | −15.4% | 0.278 | −11.1% | 0.098 |
| Queens | −7.8% | 0.338 | +18.6% | 0.102 |

**RQ4: Can past complaints forecast complaints?** On the test set (July–December 2025), Poisson gradient boosting has the lowest error of the three methods: 14.3% (MAE) and 21.6% (RMSE) lower than last month's count, and 9.4% and 12.6% lower than the stronger 12-month rolling mean. In ranking the top 10 tracts it does about as well as last month's count. We also forecast citywide totals for January–June 2026 and map the expected complaints by tract for January 2026.

| Model | MAE | RMSE | Precision@10 |
|---|---|---|---|
| Naive baseline (last month) | 1.072 | 1.824 | 0.28 |
| Rolling mean (12 months) | 1.014 | 1.638 | 0.20 |
| **Poisson gradient boosting** | **0.918** | **1.431** | 0.27 |

## Repository structure

```
code/
├── notebooks/                 run in this order; this is also the presentation order
│   ├── 01_data_exploration.ipynb           Data Exploration
│   ├── 02_citywide_rodent_its.ipynb        RQ1.1  citywide complaints vs. the pre-policy trend
│   ├── 03_policy_hypothesis_tests.ipynb    RQ1.2  hypothesis test for the citywide decline
│   ├── 04_property_poisson_did.ipynb       RQ2    covered vs. uncovered buildings (main policy test)
│   ├── 05_borough_did.ipynb                RQ3    the RQ2 comparison in each borough
│   ├── 06_rodent_prediction.ipynb          RQ4    census-tract and citywide forecasts
│   └── appendix/
│       ├── A1_same_month_comparison.ipynb          supports RQ1: 2025 vs. the same months of 2023–2024
│       └── A2_did_group_trend.ipynb                 supports RQ2–RQ3: DiD with a separate trend for 1–9 unit lots
├── src/
│   ├── project_data.py          loads the raw CSV once and caches the rodent records; population; monthly counts
│   ├── hypothesis_tests.py      ITS design matrices, OLS with Newey–West standard errors
│   ├── property_did.py          PLUTO download, lot-month panel, DiD terms, Poisson DiD with lot-clustered errors
│   ├── prediction_features.py   tract-month panel, lag features, recursive forecast, tract boundaries
│   └── prediction_models.py     feature list and model definitions for notebook 06
├── tests/                       pytest checks for src (estimators vs. statsmodels, designs, helpers)
├── data/
│   ├── raw/                     input data (not tracked by git)
│   └── processed/               caches created on the first run (not tracked by git)
└── requirements.txt
```

## Data

| Data | Source | How to get it |
|---|---|---|
| 311 housing complaints merged with PLUTO (main input, about 1 GB) | [NYC Housing Complaints and Neighborhoods (Kaggle)](https://www.kaggle.com/datasets/exterminator11/nyc-housing-service-equity) | Download `nyc_housing_merged.csv` manually to `data/raw/` |
| Community district boundaries | [NYC Open Data, Community Districts](https://data.cityofnewyork.us/resource/5crt-au7u.geojson) | Download and save as `data/raw/nyc_community_districts.geojson` (used for the map in notebook 05) |
| PLUTO tax lots (unit counts, year built) | [NYC Open Data, PLUTO](https://data.cityofnewyork.us/City-Government/Primary-Land-Use-Tax-Lot-Output-PLUTO-/64uk-42ks) | Downloaded automatically on first use (notebook 01 or 04) |
| 2020 census tract boundaries | [NYC Open Data](https://data.cityofnewyork.us/resource/63ge-mke6.geojson) | Downloaded automatically by notebook 06 |
| NYC population (Vintage 2025) | [NYC DCP population estimates](https://s-media.nyc.gov/agencies/dcp/assets/files/pdf/data-tools/population/population-estimates/new-york-city-population-estimates-and-trends-july-2026.pdf) | Stored in `src/project_data.py` |
| Rule details | [DSNY announcement](https://www.nyc.gov/site/dsny/news/24-027/trash-city-no-more-70-percent-nyc-trash-now-covered-bin-rules-first-residential-container) | Background only |

## How to run

1. Use Python 3.11 and install the dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Put `nyc_housing_merged.csv` and `nyc_community_districts.geojson` in `data/raw/`.
3. Open the notebooks from the `code/` folder (or from `code/notebooks/`) and run them in order, 01 to 06. The appendix notebooks are optional.
4. Optional: run the tests from the `code/` folder (no data needed, a few seconds):
   ```bash
   pytest tests
   ```
   They check that the hand-written estimators in `src/` match `statsmodels` (Poisson GLM with clustered errors, OLS with Newey–West errors) and that the design helpers build the intended terms.

The first notebook to load the data reads the 1 GB CSV and saves the rodent records to a smaller file in `data/processed/`. After that, each notebook starts in seconds. The first run also needs an internet connection to download PLUTO (in notebook 01 or 04, whichever runs first) and the tract boundaries (notebook 06). The lot-level DiD in notebooks 04 and 05 builds a panel of about 27 million lot-months, so it needs several GB of memory.

## Limitations

* 311 complaints measure what residents report, not the actual number of rats. A change in reporting looks the same as a change in rats.
* The DiD assumes 1–9 unit and 10+ unit buildings would have followed parallel paths without the rule. The January 2024 placebo supports this citywide, but not in every borough. With a separate trend for 1–9 unit lots (appendix A2), the citywide effect is smaller, −11.6% (p = 0.050), and the Brooklyn effect disappears.
* The citywide result depends on how September–December 2025 is treated (see notebook 03).
* The prediction model ranks the very top tracts no better than last month's counts, and the six-month forecast is less certain the further ahead it goes.

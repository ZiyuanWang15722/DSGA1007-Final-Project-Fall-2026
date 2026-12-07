# The Effect of NYC's Covered-Bin Rule on Rodent Complaints

Final group project for NYU DS-GA 1007: Programming for Data Science, Fall 2026.
**Team Big Water Theory:** Hangyu Tian (ht2447), Ziyuan Wang (zw5678), Muqing Zhao (mz3432).

**GitHub repository:** https://github.com/ZiyuanWang15722/DSGA1007-Final-Project-Fall-2026

## Policy background

Starting November 12, 2024, New York City required residential buildings with **1–9 units** to put trash out in securely lidded bins, so rats cannot reach food waste. After a warning period, fines began on January 2, 2025. Buildings with 10 or more units were not covered by this rule.

We use 311 rodent complaints from January 2023 to December 2025 to ask whether complaints fell after the rule, whether the fall was larger at the buildings the rule covers, whether this held in every borough, and whether past complaints can show the city where to look next.

## Research questions

| RQ | Notebook title | File | Method |
|---|---|---|---|
| — | Data Exploration | `01_data_exploration` | Data quality checks (records, locations, lots with the most complaints), seasonality, a census-tract map, complaints by borough and building size |
| **RQ1.1** | Did citywide complaints fall below the pre-policy trend? | `02_citywide_rodent_its` | First a same-month comparison (each month of 2025 vs. the 2023–2024 average), then an interrupted time series on the monthly rate per 10,000 residents: baseline fitted on Jan 2023–Oct 2024 and projected through 2025 (size of the gap only) |
| **RQ1.2** | Is the citywide decline statistically significant? | `03_policy_hypothesis_tests` | ITS hypothesis test with Newey–West standard errors, three specifications |
| **RQ2** | Did the rule reduce complaints? Covered (1–9 unit) vs. uncovered (10+ unit) buildings | `04_property_poisson_did` | Poisson difference-in-differences on PLUTO tax lots, with a placebo test |
| **RQ3** | Did the rule work in every borough? | `05_borough_did` | The RQ2 model fit separately in each borough, plus a test of equal effects |
| **RQ4** | Can past complaints forecast complaints in each census tract and citywide? | `06_rodent_prediction` | Machine-learning models on a census-tract panel (tracts assigned from complaint coordinates), compared with two baselines; the model with the lowest validation error (a random forest that predicts the change from last month's count) is tested |

**How the questions fit together.** RQ1 asks whether complaints fell citywide. A citywide before/after comparison cannot separate the rule from other changes in the city, so **RQ2 is the main test of the policy**: the rule covers only 1–9 unit buildings, so if it worked, complaints there should fall more than at 10+ unit buildings, which went through the same citywide changes. RQ3 checks whether that effect holds in each borough, and RQ4 turns the data into a forecast that could guide where the city looks next.

Each notebook opens with its research question, a numbered list of sections that matches its headings, and its main result.

**Data checks that shaped the analysis (notebook 01).** The merged file's `tract_geoid` column does not match the complaint locations: only 0.1% of complaints fall inside the tract it names, while the tract found from the coordinates matches PLUTO's own tract for 100% of sampled lots. Notebook 06 therefore assigns tracts from coordinates. Two addresses file unusually many complaints (2400 2nd Avenue, about 4% of all complaints, and 957 Woodycrest Avenue, a comparison-group building whose complaints jumped in 2025). The main analysis keeps them, and notebooks 03–06 also report results without them.

## Key findings

**RQ1.1 and RQ1.2: Citywide decline.** As a first look, every month of 2025 was below the same month of 2023–2024 (about −25% on average; significant in appendix A1), but this ignores the decline that was already under way before the rule. Both notebooks then fit the trend and seasonal pattern on the 22 pre-policy months (January 2023–October 2024) and project it forward. Notebook 02 (RQ1.1) measures the 2025 gap on the monthly rate: −0.67 per 10,000 residents a month (−18.1%), growing sharply from September. Notebook 03 (RQ1.2) tests it on the log rate. Our main estimate uses all of 2025: complaints were **22.6%** below the projected path (p < 0.001). Much of this gap comes from September–December 2025, which notebook 03 examines separately, so we also test January–August only: the gap is smaller (about −10%) but still significant. Without the address that files the most complaints, the gaps are −19.7% and −8.7%, both significant.

| Specification (notebook 03, log rate) | Gap vs. baseline | 95% CI | p-value |
|---|---|---|---|
| **Trend + seasonality, all of 2025 (main)** | **−22.6%** | −27.6% to −17.3% | < 0.001 |
| Trend + seasonality, Jan–Aug 2025 (check) | −10.2% | −16.2% to −3.7% | 0.005 |

Notebook 03 explains why we report both rows.

**RQ2: Did the rule reduce complaints?** After the rule, complaints at 1–9 unit lots fell **15.2%** more than at 10+ unit lots (95% CI −22.6% to −7.0%, p = 0.0004; 27.3 million lot-months). A placebo test that pretends the rule started in January 2024 finds no significant gap before the rule (−2.4%, p = 0.44), which gives some support for the comparison. Part of the size comes from one comparison building whose complaints surged in 2025: without it, the effect is **−11.8%** (95% CI −16.5% to −6.9%, p < 0.0001).

**RQ3: Did it work in every borough?** The estimated effect is negative in all four boroughs we could estimate, and the differences between them are not statistically significant (equal-effects test p = 0.73). Manhattan gives the clearest result (−16.1%, p = 0.013, with a non-significant placebo). Brooklyn's estimate is significant, but its placebo test is too (−19.3%, p < 0.001), so it should be read with caution; appendix A2 shows the Brooklyn effect disappears once its pre-existing trend is included. The Bronx estimate is highly sensitive to that one comparison building; without it the Bronx effect is about −1% (p = 0.84). Staten Island has too few large buildings to estimate.

| Borough | Rule effect | p-value | Placebo (Jan 2024) | Placebo p |
|---|---|---|---|---|
| Manhattan | −16.1% | 0.013 | −4.4% | 0.537 |
| Brooklyn | −17.5% | < 0.001 | −19.3% | < 0.001 |
| Bronx | −15.4% | 0.278 | −11.1% | 0.098 |
| Queens | −7.8% | 0.338 | +18.6% | 0.102 |

**RQ4: Can past complaints forecast complaints?** Tracts are assigned from each complaint's coordinates. The tree models (random forest and gradient boosting) predict the change from last month's count rather than the count itself, so they can follow sudden rises and falls; the random forest had the lowest validation error. On the test set (July–December 2025) it has the lowest error of all methods: MAE 11.7% and RMSE 16.6% lower than last month's count, and 8.7% and 28.7% lower than the 12-month rolling mean. In ranking the top 10 tracts it does as well as last month's count. Adding up the tract forecasts, citywide complaints for January–June 2026 rise from about 1,600 to 2,900 a month, 16–27% below the same months of 2025, and we map the expected complaints by tract for January 2026.

| Model | MAE | RMSE | RMSE without tract 194 | Precision@10 |
|---|---|---|---|---|
| Naive baseline (last month) | 1.090 | 2.338 | 2.007 | **0.38** |
| Rolling mean (12 months) | 1.055 | 2.735 | 1.820 | 0.30 |
| **Random forest (predicts change from last month)** | **0.963** | **1.950** | **1.596** | **0.38** |

Tract 194 (East Harlem North, home of 2400 2nd Avenue) is shown separately because its complaints fell from 189 in July 2025 to zero in October, the largest single source of error for every method.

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
│       ├── A1_same_month_comparison.ipynb          supports RQ1: significance test for the same-month comparison in notebook 02
│       └── A2_did_group_trend.ipynb                 supports RQ2–RQ3: DiD with a separate trend for 1–9 unit lots
├── src/
│   ├── project_data.py          loads the raw CSV once and caches the rodent records; population; monthly counts
│   ├── hypothesis_tests.py      ITS design matrices, OLS with Newey–West standard errors
│   ├── property_did.py          PLUTO download, lot-month panel, DiD terms, Poisson DiD with lot-clustered errors
│   ├── prediction_features.py   tract assignment from coordinates, tract-month panel, lag features, recursive forecast, tract boundaries
│   └── prediction_models.py     feature list, model definitions and the change-from-last-month wrapper for notebook 06
├── tests/                       pytest checks for src (estimators vs. statsmodels, designs, tract assignment, change model, helpers)
├── data/
│   ├── raw/                     input data (not tracked by git)
│   └── processed/               caches created on the first run (not tracked by git)
└── requirements.txt
```

## Data

| Data | Source | How to get it |
|---|---|---|
| 311 housing complaints merged with PLUTO (main input, about 1 GB) | [NYC Housing Complaints and Neighborhoods (Kaggle)](https://www.kaggle.com/datasets/exterminator11/nyc-housing-service-equity) | Download `nyc_housing_merged.csv` manually to `data/raw/` |
| Community district boundaries | [NYC Open Data, Community Districts](https://data.cityofnewyork.us/d/5crt-au7u) | Download [the GeoJSON file](https://data.cityofnewyork.us/resource/5crt-au7u.geojson) (right-click, Save Link As) and save it as `data/raw/nyc_community_districts.geojson` (used for the map in notebook 05) |
| PLUTO tax lots (unit counts, year built) | [NYC Open Data, PLUTO](https://data.cityofnewyork.us/City-Government/Primary-Land-Use-Tax-Lot-Output-PLUTO-/64uk-42ks) | Downloaded automatically on first use (notebook 01 or 04) |
| 2020 census tract boundaries (NYC Planning) | [NYC Open Data](https://data.cityofnewyork.us/resource/63ge-mke6.geojson) | Downloaded automatically on first use (notebook 01 or 06) |
| NYC population (Vintage 2025) | [NYC DCP population estimates](https://s-media.nyc.gov/agencies/dcp/assets/files/pdf/data-tools/population/population-estimates/new-york-city-population-estimates-and-trends-july-2026.pdf) | Stored in `src/project_data.py` |
| Rule details | [DSNY announcement](https://www.nyc.gov/site/dsny/news/24-027/trash-city-no-more-70-percent-nyc-trash-now-covered-bin-rules-first-residential-container) | Background only |

## How to run

1. Use Python 3.11 and install the dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Put `nyc_housing_merged.csv` and `nyc_community_districts.geojson` in `data/raw/`.
3. Open the notebooks from the `code/` folder (or from `code/notebooks/`) and run them in order, 01 to 06. The appendix notebooks are optional. All notebooks are saved with their outputs, so they can be read without running them.
4. Optional: run the tests from the `code/` folder (no data needed, a few seconds):
   ```bash
   pytest tests
   ```
   They check that the hand-written estimators in `src/` match `statsmodels` (Poisson GLM with clustered errors, OLS with Newey–West errors) and that the design helpers build the intended terms.

The first notebook to load the data reads the 1 GB CSV and saves the rodent records to a smaller file in `data/processed/`. After that, each notebook starts in seconds. The first run also needs an internet connection to download PLUTO (in notebook 01 or 04, whichever runs first) and the tract boundaries (notebook 01 or 06). Notebook 01 also queries PLUTO for a sample of lots to check the tract assignment; without a connection it skips that check. The lot-level DiD in notebooks 04 and 05 builds a panel of about 27 million lot-months, so it needs several GB of memory.

## Limitations

* 311 complaints measure what residents report, not the actual number of rats. A change in reporting looks the same as a change in rats.
* The DiD assumes 1–9 unit and 10+ unit buildings would have followed parallel paths without the rule. The January 2024 placebo gives some support for this citywide, but not in every borough. With a separate trend for 1–9 unit lots (appendix A2), the citywide effect is smaller, −11.6% (p = 0.050), and the Brooklyn effect disappears.
* The size of the citywide decline depends on how September–December 2025 is treated (see notebook 03), and its baseline rests on only 22 pre-policy months.
* Two addresses file unusually many complaints. The main analysis keeps them. Without 2400 2nd Avenue the citywide gap is −19.7% instead of −22.6%; without 957 Woodycrest Avenue the RQ2 effect is about −12% instead of −15%, and the Bronx effect disappears.
* The prediction model ranks the very top tracts no better than last month's counts, overpredicts citywide totals when complaints fall quickly (as in late 2025), and the six-month forecast is less certain the further ahead it goes.

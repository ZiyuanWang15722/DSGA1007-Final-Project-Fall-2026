"""Tests for the shared data helpers in ``src/project_data.py``."""

import pandas as pd

from src.project_data import (BOROUGH_POPULATION, CITY_POPULATION, STUDY_MONTHS, monthly_counts,
                              monthly_population)


def test_study_window_is_36_months():
    assert len(STUDY_MONTHS) == 36
    assert str(STUDY_MONTHS[0]) == "2023-01" and str(STUDY_MONTHS[-1]) == "2025-12"


def test_city_population_is_the_sum_of_boroughs():
    assert CITY_POPULATION.loc[2023] == 8_433_834
    assert (CITY_POPULATION == BOROUGH_POPULATION.sum(axis=1)).all()


def test_monthly_population_uses_each_year():
    months = pd.period_range("2024-12", "2025-01", freq="M")
    population = monthly_population(months)
    assert population.iloc[0] == CITY_POPULATION.loc[2024]
    assert population.iloc[1] == CITY_POPULATION.loc[2025]
    assert list(monthly_population(months, area="borough").columns) == list(BOROUGH_POPULATION.columns)


def test_monthly_counts_fills_empty_months_with_zero():
    complaints = pd.DataFrame({
        "month": pd.PeriodIndex(["2023-01", "2023-01", "2023-03"], freq="M"),
        "borough": ["Bronx", "Queens", "Bronx"],
    })
    months = pd.period_range("2023-01", "2023-03", freq="M")
    assert monthly_counts(complaints, months).tolist() == [2, 0, 1]
    by_borough = monthly_counts(complaints, months, by="borough")
    assert by_borough.loc[pd.Period("2023-02", freq="M")].sum() == 0
    assert by_borough["Bronx"].tolist() == [1, 0, 1]

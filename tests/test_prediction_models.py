import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.linear_model import LinearRegression

from src.prediction_models import ChangeFromLastMonth, get_models


def test_change_model_predicts_last_month_plus_change():
    X = pd.DataFrame({"lag_1": [0.0, 5.0, 10.0, 20.0], "x": [1.0, 2.0, 3.0, 4.0]})
    y = X["lag_1"] + 2 * X["x"]  # change = 2x
    model = ChangeFromLastMonth(LinearRegression()).fit(X, y)
    assert np.allclose(model.predict(X), y)
    assert np.allclose(model.estimator_.coef_, [0.0, 2.0])


def test_change_model_floors_at_zero_and_clones():
    X = pd.DataFrame({"lag_1": [3.0, 3.0], "x": [0.0, 1.0]})
    model = ChangeFromLastMonth(LinearRegression()).fit(X, [3.0, 0.0])
    assert (model.predict(pd.DataFrame({"lag_1": [0.0], "x": [1.0]})) == 0).all()
    copy = clone(get_models()["Random Forest"])
    assert isinstance(copy, ChangeFromLastMonth) and not hasattr(copy, "estimator_")

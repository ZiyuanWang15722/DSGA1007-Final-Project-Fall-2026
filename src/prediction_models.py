"""Models for the RQ4 prediction notebook (06).

Defines the feature list and the machine-learning models compared with the
naive and rolling-mean baselines: Poisson regression, random forest, gradient
boosting and Poisson gradient boosting. The random forest and gradient boosting
predict the change from last month's count (ChangeFromLastMonth); the two
Poisson models predict the count itself, because a Poisson loss needs
non-negative targets.
"""

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin, clone

from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import PoissonRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.ensemble import HistGradientBoostingRegressor

FEATURES = [
    "lag_1", "lag_2", "lag_3", "lag_12",
    "rolling_mean_3", "rolling_mean_6", "rolling_mean_12",
    "month_sin", "month_cos"
]


class ChangeFromLastMonth(RegressorMixin, BaseEstimator):
    """
    Fit ``estimator`` to the change from last month's count (complaints - lag_1)
    instead of the count itself; predict lag_1 + predicted change, floored at 0.

    Tree models cannot predict outside the range of their training targets, so a
    forest trained on counts is pulled toward a tract's usual level and reacts slowly
    when complaints suddenly rise or fall. Starting from last month's count lets the
    model follow such changes and only learn the typical month-to-month movement.
    """

    def __init__(self, estimator):
        self.estimator = estimator

    def fit(self, X, y):
        self.estimator_ = clone(self.estimator).fit(X, np.asarray(y) - X["lag_1"].to_numpy())
        return self

    def predict(self, X):
        return np.maximum(X["lag_1"].to_numpy() + self.estimator_.predict(X), 0)

    @property
    def feature_importances_(self):
        return self.estimator_.feature_importances_


def get_models():
    """
    Return forecasting models for comparison.
    """
    models = {
        "Poisson Regression": make_pipeline(
            StandardScaler(),
            PoissonRegressor(alpha=10.0, max_iter=2000, tol=1e-6)
        ),
        # Trained on the change from last month's count.
        "Random Forest": ChangeFromLastMonth(RandomForestRegressor(
            n_estimators=200, max_depth=12, min_samples_leaf=10,
            random_state=42, n_jobs=-1
        )),
        # Trained on the change from last month's count.
        "Gradient Boosting": ChangeFromLastMonth(HistGradientBoostingRegressor(
            loss="squared_error", max_iter=200, learning_rate=0.05,
            max_leaf_nodes=15, l2_regularization=1.0,
            early_stopping=False, random_state=42
        )),
        "Poisson Gradient Boosting": HistGradientBoostingRegressor(
            loss="poisson", max_iter=200, learning_rate=0.05,
            max_leaf_nodes=15, l2_regularization=1.0,
            early_stopping=False, random_state=42
        )
    }

    return models

"""Models for the RQ4 prediction notebook (06).

Defines the feature list and the four machine-learning models compared with the
naive and rolling-mean baselines: Poisson regression, random forest, gradient
boosting and Poisson gradient boosting.
"""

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


def get_models():
    """
    Return forecasting models for comparison.
    """
    models = {
        "Poisson Regression": make_pipeline(
            StandardScaler(),
            PoissonRegressor(alpha=10.0, max_iter=2000, tol=1e-6)
        ),
        "Random Forest": RandomForestRegressor(
            n_estimators=200, max_depth=12, min_samples_leaf=10,
            random_state=42, n_jobs=-1
        ),
        "Gradient Boosting": HistGradientBoostingRegressor(
            loss="squared_error", max_iter=200, learning_rate=0.05,
            max_leaf_nodes=15, l2_regularization=1.0,
            early_stopping=False, random_state=42
        ),
        "Poisson Gradient Boosting": HistGradientBoostingRegressor(
            loss="poisson", max_iter=200, learning_rate=0.05,
            max_leaf_nodes=15, l2_regularization=1.0,
            early_stopping=False, random_state=42
        )
    }

    return models

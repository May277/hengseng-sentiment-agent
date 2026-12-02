"""Consistent estimator construction for the candidate model families."""

from __future__ import annotations

from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline


def make_regressors(random_state: int = 42) -> dict[str, Pipeline]:
    """Create model pipelines; imputation is fit only on each training fold."""
    from lightgbm import LGBMRegressor
    from xgboost import XGBRegressor

    estimators = {
        "random_forest": RandomForestRegressor(
            n_estimators=300, min_samples_leaf=3, max_features=0.8, n_jobs=-1, random_state=random_state
        ),
        "xgboost": XGBRegressor(
            n_estimators=300, max_depth=3, learning_rate=0.03, subsample=0.8,
            colsample_bytree=0.8, reg_lambda=2.0, objective="reg:squarederror",
            n_jobs=-1, random_state=random_state,
        ),
        "lightgbm": LGBMRegressor(
            n_estimators=300, max_depth=-1, num_leaves=15, learning_rate=0.03,
            subsample=0.8, colsample_bytree=0.8, reg_lambda=2.0, verbosity=-1,
            n_jobs=-1, random_state=random_state,
        ),
    }
    return {
        name: Pipeline([("imputer", SimpleImputer(strategy="median", add_indicator=True)), ("model", model)])
        for name, model in estimators.items()
    }

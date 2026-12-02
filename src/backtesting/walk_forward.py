"""Expanding-window walk-forward validation and rolling holdout evaluation."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd
from sklearn.base import clone

from src.backtesting.metrics import evaluate_predictions


def walk_forward_predictions(
    estimator: object,
    x: pd.DataFrame,
    y: pd.Series,
    *,
    initial_train_size: int,
    step_size: int = 1,
    rolling_window: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit on past rows and predict each subsequent chronological block."""
    if initial_train_size < 2 or initial_train_size >= len(x):
        raise ValueError("initial_train_size must be >= 2 and smaller than the dataset")
    if step_size < 1:
        raise ValueError("step_size must be positive")
    predictions = np.full(len(x), np.nan, dtype=float)
    for start in range(initial_train_size, len(x), step_size):
        train_start = 0 if rolling_window is None else max(0, start - rolling_window)
        end = min(start + step_size, len(x))
        model = clone(estimator)
        model.fit(x.iloc[train_start:start], y.iloc[train_start:start])
        predictions[start:end] = model.predict(x.iloc[start:end])
    return np.arange(len(x)), predictions


def evaluate_holdout(
    actual_return: pd.Series,
    predicted_return: np.ndarray,
    previous_close: pd.Series,
) -> dict[str, float]:
    valid = np.isfinite(predicted_return)
    return evaluate_predictions(
        actual_return.to_numpy()[valid],
        predicted_return[valid],
        previous_close.to_numpy()[valid],
    )

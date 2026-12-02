"""Regression and next-day direction evaluation metrics."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, mean_squared_error, precision_score, recall_score


def evaluate_predictions(actual_return: np.ndarray, predicted_return: np.ndarray, previous_close: np.ndarray) -> dict[str, float]:
    """Calculate forecast errors and direction classification metrics."""
    actual_return = np.asarray(actual_return, dtype=float)
    predicted_return = np.asarray(predicted_return, dtype=float)
    previous_close = np.asarray(previous_close, dtype=float)
    actual_close = previous_close * (1 + actual_return)
    predicted_close = previous_close * (1 + predicted_return)
    actual_direction = (actual_return > 0).astype(int)
    predicted_direction = (predicted_return > 0).astype(int)
    mape = np.mean(np.abs((actual_close - predicted_close) / np.maximum(np.abs(actual_close), 1e-8))) * 100
    return {
        "mae": float(mean_absolute_error(actual_close, predicted_close)),
        "rmse": float(np.sqrt(mean_squared_error(actual_close, predicted_close))),
        "mape": float(mape),
        "accuracy": float(accuracy_score(actual_direction, predicted_direction)),
        "precision": float(precision_score(actual_direction, predicted_direction, zero_division=0)),
        "recall": float(recall_score(actual_direction, predicted_direction, zero_division=0)),
        "f1": float(f1_score(actual_direction, predicted_direction, zero_division=0)),
    }

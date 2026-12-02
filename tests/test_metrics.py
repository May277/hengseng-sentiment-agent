import numpy as np

from src.backtesting.metrics import evaluate_predictions


def test_metrics_include_price_errors_and_direction_scores():
    result = evaluate_predictions(np.array([0.1, -0.1]), np.array([0.08, -0.12]), np.array([100, 100]))
    assert set(result) == {"mae", "rmse", "mape", "accuracy", "precision", "recall", "f1"}
    assert result["accuracy"] == 1.0
    assert result["mae"] > 0

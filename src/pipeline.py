"""End-to-end data collection, scoring, model fitting, and report pipeline."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone

from src.backtesting.metrics import evaluate_predictions
from src.backtesting.walk_forward import walk_forward_predictions
from src.collectors.apify import collect_social
from src.collectors.exa import collect_news
from src.collectors.prices import collect_prices
from src.config import ASSETS, Settings
from src.features.engineering import build_feature_frame
from src.models.estimators import make_regressors
from src.reports.final_report import write_final_report
from src.reports.technical import technical_summary
from src.reports.visualizations import save_reports
from src.sentiment.pipeline import score_social_and_news
from src.utils import configure_logging, ensure_directories, write_csv

LOGGER = logging.getLogger(__name__)
TARGET_COLUMNS = {"target_next_return", "target_next_close", "target_next_direction"}


def _load_frame(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Expected input file not found: {path}")
    return pd.read_csv(path)


def collect_and_score(settings: Settings) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, pd.DataFrame]]:
    """Collect configured providers, score text, and persist raw plus processed data."""
    ensure_directories(settings)
    social = pd.DataFrame(collect_social(settings))
    write_csv(social, settings.data_dir / "raw" / "social_posts.csv")
    news = pd.DataFrame(collect_news(settings))
    write_csv(news, settings.data_dir / "raw" / "news.csv")
    prices = collect_prices(settings)
    for ticker, frame in prices.items():
        write_csv(frame, settings.data_dir / "raw" / f"prices_{ticker}.csv")
    scored_social, scored_news = score_social_and_news(social, news, settings)
    write_csv(scored_social, settings.data_dir / "processed" / "social_scored.csv")
    write_csv(scored_news, settings.data_dir / "processed" / "news_scored.csv")
    return scored_social, scored_news, prices


def _features_for_universe(
    social: pd.DataFrame, news: pd.DataFrame, prices: dict[str, pd.DataFrame]
) -> pd.DataFrame:
    frames = [
        build_feature_frame(prices[ticker], social, news, ticker=ticker)
        for exchange_assets in ASSETS.values()
        for ticker in exchange_assets
        if ticker in prices
    ]
    if not frames:
        raise ValueError("No ticker feature frames were generated")
    return pd.concat(frames, ignore_index=True)


def _prediction_rows(
    frame: pd.DataFrame,
    predicted_returns: np.ndarray,
    *,
    model_name: str,
    prediction_type: str,
) -> pd.DataFrame:
    """Represent forecasts against the session they predict, not the signal date."""
    result = frame[
        [
            "date",
            "target_next_date",
            "ticker",
            "close",
            "target_next_close",
            "target_next_return",
            "target_next_direction",
        ]
    ].copy()
    result = result.rename(columns={"target_next_date": "target_date"})
    result["predicted_next_return"] = np.asarray(predicted_returns, dtype=float)
    result["predicted_next_price"] = result["close"] * (1 + result["predicted_next_return"])
    result["actual_direction"] = np.where(result["target_next_return"] > 0, "bullish", "bearish")
    result["predicted_direction"] = np.where(result["predicted_next_return"] > 0, "bullish", "bearish")
    result["model"] = model_name
    result["prediction_type"] = prediction_type
    return result


def train_and_report(
    social: pd.DataFrame,
    news: pd.DataFrame,
    prices: dict[str, pd.DataFrame],
    settings: Settings,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Select on validation data, test once chronologically, and refit for N+1."""
    features = _features_for_universe(social, news, prices)
    write_csv(features, settings.data_dir / "processed" / "features.csv")
    latest_features = features.sort_values("date").groupby("ticker", as_index=False).tail(1)
    features = features.dropna(subset=["target_next_return", "target_next_close", "target_next_direction"])
    feature_columns = [
        column for column in features.select_dtypes(include=[np.number]).columns
        if column not in TARGET_COLUMNS
    ]
    if not feature_columns:
        raise ValueError("No numeric model features available")
    model_dir = settings.output_dir / "models"
    model_dir.mkdir(parents=True, exist_ok=True)
    all_predictions: list[pd.DataFrame] = []
    metric_rows: list[dict[str, Any]] = []
    importance_rows: list[dict[str, Any]] = []
    technical_rows: list[dict[str, Any]] = []
    selected_models: dict[str, str] = {}

    for ticker, frame in features.groupby("ticker", sort=False):
        frame = frame.sort_values("date").reset_index(drop=True)
        if len(frame) < 40:
            LOGGER.warning("Skipping %s: only %d labeled trading sessions", ticker, len(frame))
            continue
        x = frame[feature_columns]
        y = frame["target_next_return"].astype(float)
        train_end = max(2, int(len(frame) * 0.6))
        validation_end = max(train_end + 1, int(len(frame) * 0.8))
        if validation_end >= len(frame):
            LOGGER.warning("Skipping %s: not enough rows for chronological train/validation/test splits", ticker)
            continue
        x_train, y_train = x.iloc[:train_end], y.iloc[:train_end]
        x_validation, y_validation = x.iloc[train_end:validation_end], y.iloc[train_end:validation_end]
        x_development, y_development = x.iloc[:validation_end], y.iloc[:validation_end]
        x_test, y_test = x.iloc[validation_end:], y.iloc[validation_end:]
        test_close = frame["close"].iloc[validation_end:].to_numpy(dtype=float)

        model_results: list[tuple[str, Any, float]] = []
        estimators = make_regressors()
        for model_name, estimator in estimators.items():
            validation_model = clone(estimator).fit(x_train, y_train)
            validation_prediction = validation_model.predict(x_validation)
            validation_metrics = evaluate_predictions(
                y_validation.to_numpy(),
                validation_prediction,
                frame["close"].iloc[train_end:validation_end].to_numpy(dtype=float),
            )
            metric_rows.append(
                {"ticker": ticker, "model": model_name, "split": "validation", **validation_metrics}
            )
            model_results.append((model_name, estimator, validation_metrics["rmse"]))

        best_name, best_estimator, _ = min(model_results, key=lambda result: result[2])
        selected_models[ticker] = best_name
        test_predictions_by_model: dict[str, np.ndarray] = {}
        for model_name, estimator in estimators.items():
            test_model = clone(estimator).fit(x_development, y_development)
            test_prediction = test_model.predict(x_test)
            test_predictions_by_model[model_name] = test_prediction
            test_metrics = evaluate_predictions(y_test.to_numpy(), test_prediction, test_close)
            metric_rows.append(
                {"ticker": ticker, "model": model_name, "split": "out_of_sample_test", **test_metrics}
            )

            _, expanding_predictions = walk_forward_predictions(
                estimator,
                x,
                y,
                initial_train_size=validation_end,
                step_size=5,
            )
            test_mask = (np.arange(len(frame)) >= validation_end) & np.isfinite(expanding_predictions)
            expanding_metrics = evaluate_predictions(
                y.to_numpy()[test_mask],
                expanding_predictions[test_mask],
                frame.loc[test_mask, "close"].to_numpy(dtype=float),
            )
            metric_rows.append(
                {"ticker": ticker, "model": model_name, "split": "walk_forward_expanding", **expanding_metrics}
            )

            rolling_predictions = walk_forward_predictions(
                estimator,
                x,
                y,
                initial_train_size=validation_end,
                step_size=5,
                rolling_window=max(30, train_end),
            )[1]
            rolling_mask = (np.arange(len(frame)) >= validation_end) & np.isfinite(rolling_predictions)
            rolling_metrics = evaluate_predictions(
                y.to_numpy()[rolling_mask],
                rolling_predictions[rolling_mask],
                frame.loc[rolling_mask, "close"].to_numpy(dtype=float),
            )
            metric_rows.append(
                {"ticker": ticker, "model": model_name, "split": "rolling_window", **rolling_metrics}
            )

        selected_test_prediction = test_predictions_by_model[best_name]
        all_predictions.append(
            _prediction_rows(
                frame.iloc[validation_end:].reset_index(drop=True),
                selected_test_prediction,
                model_name=best_name,
                prediction_type="out_of_sample_test",
            )
        )
        final_model = clone(best_estimator).fit(x, y)
        joblib.dump({"model": final_model, "feature_columns": feature_columns, "model_name": best_name},
                    model_dir / f"{ticker}.joblib")
        importance = getattr(final_model.named_steps["model"], "feature_importances_", None)
        if importance is not None:
            imputer_names = final_model.named_steps["imputer"].get_feature_names_out(feature_columns)
            for feature_name, value in zip(imputer_names, importance):
                importance_rows.append({"ticker": ticker, "model": best_name, "feature": feature_name,
                                        "importance": float(value)})

        latest_x = latest_features.loc[latest_features["ticker"] == ticker, feature_columns].tail(1)
        predicted_return = float(final_model.predict(latest_x)[0])
        summary = technical_summary(prices[ticker], predicted_return)
        latest_feature = latest_features.loc[latest_features["ticker"] == ticker].iloc[-1]
        technical_rows.append({"ticker": ticker, "asset_name": next(
            company for group in ASSETS.values() for symbol, company in group.items() if symbol == ticker
        ), "sentiment_score": float(latest_feature["sentiment_score"]),
            "direction": "bullish" if predicted_return > 0 else "bearish",
            **summary, "bullish_probability": float(np.clip(0.5 + predicted_return * 10, 0, 1))})
        forecast_row = pd.DataFrame([{
            "date": latest_feature["date"],
            "ticker": ticker,
            "close": summary["current_price"],
            "target_next_close": np.nan,
            "target_next_return": np.nan,
            "target_next_direction": pd.NA,
            "target_date": pd.NaT,
            "predicted_next_return": predicted_return,
            "predicted_next_price": summary["predicted_next_price"],
            "actual_direction": None,
            "predicted_direction": "bullish" if predicted_return > 0 else "bearish",
            "model": best_name,
            "prediction_type": "next_session_forecast",
        }])
        all_predictions.append(forecast_row)
        LOGGER.info("Selected %s for %s using validation RMSE", best_name, ticker)

    if not all_predictions:
        raise RuntimeError("No ticker had enough history to train; use a longer PRICE_PERIOD")
    predictions = pd.concat(all_predictions, ignore_index=True)
    metrics_frame = pd.DataFrame(metric_rows)
    importance_frame = pd.DataFrame(importance_rows)
    technical_frame = pd.DataFrame(technical_rows)
    write_csv(predictions, settings.output_dir / "predictions.csv")
    write_csv(metrics_frame, settings.output_dir / "metrics.csv")
    write_csv(importance_frame, settings.output_dir / "feature_importance.csv")
    write_csv(technical_frame, settings.output_dir / "technical_analysis.csv")
    mention_counts = social.groupby("ticker").size().rename("social_mention_count")
    ranked = technical_frame.merge(mention_counts, on="ticker", how="left")
    ranked["social_mention_count"] = ranked["social_mention_count"].fillna(0).astype(int)
    ranked["sentiment_score"] = (
        social.groupby("ticker")["sentiment_score"].mean().reindex(ranked["ticker"]).to_numpy()
        if not social.empty else 0.0
    )
    for key, ascending in (("social_mention_count", False), ("sentiment_score", False),
                           ("bullish_probability", False), ("predicted_return_pct", False)):
        write_csv(ranked.sort_values(key, ascending=ascending), settings.output_dir / f"ranking_{key}.csv")
    chart_dir = settings.output_dir / "charts"
    save_reports(features, predictions, importance_frame, technical_frame, prices, social, chart_dir)
    (settings.output_dir / "dashboard_screenshots").mkdir(parents=True, exist_ok=True)
    write_final_report(
        settings,
        social,
        news,
        prices,
        predictions,
        metrics_frame,
        technical_frame,
        selected_models,
    )
    return predictions, metrics_frame, technical_frame


def run_pipeline(settings: Settings, *, collect: bool = True) -> None:
    configure_logging(settings)
    ensure_directories(settings)
    if collect:
        social, news, prices = collect_and_score(settings)
    else:
        social = _load_frame(settings.data_dir / "processed" / "social_scored.csv")
        news = _load_frame(settings.data_dir / "processed" / "news_scored.csv")
        prices = {}
        for exchange_assets in ASSETS.values():
            for ticker in exchange_assets:
                path = settings.data_dir / "raw" / f"prices_{ticker}.csv"
                if path.exists():
                    prices[ticker] = _load_frame(path)
        if len(prices) != sum(len(values) for values in ASSETS.values()):
            raise FileNotFoundError("One or more price files are missing; run collection first")
    train_and_report(social, news, prices, settings)
    LOGGER.info("Pipeline complete. Dashboard data is in %s", settings.output_dir)


def main() -> None:
    parser = argparse.ArgumentParser(description="Sentiment-based HK/KR equity research pipeline")
    parser.add_argument("--no-collect", action="store_true", help="Train from previously collected CSV files")
    args = parser.parse_args()
    run_pipeline(Settings.from_env(), collect=not args.no_collect)


if __name__ == "__main__":
    main()

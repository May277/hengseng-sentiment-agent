"""Build the reproducible, data-backed final assignment report."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import pandas as pd

from src.config import ASSETS, SOCIAL_SOURCES, Settings


def _date_range(frame: pd.DataFrame, column: str) -> str:
    if frame.empty or column not in frame:
        return "Not available"
    values = pd.to_datetime(frame[column], utc=True, errors="coerce").dropna()
    if values.empty:
        return "Not available"
    return f"{values.min().date()} to {values.max().date()}"


def _configured_sources() -> list[str]:
    lines: list[str] = []
    for exchange, sources in SOCIAL_SOURCES.items():
        for source_key, actor_variable in sources.items():
            actor_id = os.getenv(actor_variable)
            if not actor_id:
                continue
            input_variable = actor_variable.replace("ACTOR", "INPUT")
            raw_input = os.getenv(input_variable, "{}")
            channels: list[str] = []
            try:
                payload: dict[str, Any] = json.loads(raw_input)
                raw_channels = payload.get("channels", [])
                if isinstance(raw_channels, list):
                    channels = [str(channel) for channel in raw_channels]
            except json.JSONDecodeError:
                channels = []
            channel_text = f"; channels: {', '.join(channels)}" if channels else ""
            lines.append(f"| {exchange} | {source_key} | `{actor_id}`{channel_text} |")
    return lines


def write_final_report(
    settings: Settings,
    social: pd.DataFrame,
    news: pd.DataFrame,
    prices: dict[str, pd.DataFrame],
    predictions: pd.DataFrame,
    metrics: pd.DataFrame,
    technical: pd.DataFrame,
    selected_models: dict[str, str],
) -> Path:
    """Write observed data, evaluation, forecasts, limitations, and run instructions."""
    path = settings.output_dir / "FINAL_ASSIGNMENT_REPORT.md"
    path.parent.mkdir(parents=True, exist_ok=True)

    ticker_lines = [
        f"| {exchange} | `{ticker}` | {company} |"
        for exchange, assets in ASSETS.items()
        for ticker, company in assets.items()
    ]
    source_lines = _configured_sources()
    if not source_lines:
        source_lines = ["| - | - | No actor IDs configured |"]

    social_summary: list[str] = []
    if not social.empty and {"ticker", "sentiment_score"}.issubset(social.columns):
        for ticker, group in social.groupby("ticker"):
            mean_score = pd.to_numeric(group["sentiment_score"], errors="coerce").mean()
            value = f"{mean_score:.4f}" if pd.notna(mean_score) else "unavailable"
            social_summary.append(f"| `{ticker}` | {len(group)} | {value} |")
    if not social_summary:
        social_summary = ["| - | 0 | No scored social posts collected |"]

    news_summary: list[str] = []
    if not news.empty and {"ticker", "sentiment_score"}.issubset(news.columns):
        for ticker, group in news.groupby("ticker"):
            mean_score = pd.to_numeric(group["sentiment_score"], errors="coerce").mean()
            value = f"{mean_score:.4f}" if pd.notna(mean_score) else "unavailable"
            news_summary.append(f"| `{ticker}` | {len(group)} | {value} |")
    if not news_summary:
        news_summary = ["| - | 0 | No scored news collected |"]

    performance_rows = metrics.to_dict("records") if not metrics.empty else []
    performance_lines = [
        f"| `{row['ticker']}` | {row['model']} | {row['split']} | "
        f"{row.get('mae', float('nan')):.6f} | {row.get('rmse', float('nan')):.6f} | "
        f"{row.get('mape', float('nan')):.4f} | {row.get('accuracy', float('nan')):.4f} | "
        f"{row.get('precision', float('nan')):.4f} | {row.get('recall', float('nan')):.4f} | "
        f"{row.get('f1', float('nan')):.4f} |"
        for row in performance_rows
    ] or ["| - | - | - | unavailable | unavailable | unavailable | unavailable | unavailable | unavailable | unavailable |"]

    forecast_rows = predictions.loc[
        predictions.get("prediction_type", pd.Series(index=predictions.index, dtype=str))
        == "next_session_forecast"
    ] if not predictions.empty else pd.DataFrame()
    forecast_lines = [
        f"| `{row.ticker}` | {row.date} | {row.model} | {row.predicted_direction} | "
        f"{row.predicted_next_price:.4f} | {row.predicted_next_return:.6%} |"
        for row in forecast_rows.itertuples()
    ] or ["| - | - | - | - | unavailable | unavailable |"]

    technical_lines = [
        f"| `{row.ticker}` | {row.asset_name} | {row.current_price:.4f} | "
        f"{row.sentiment_score:.4f} | {row.direction} | {row.support_20d:.4f} / {row.support_60d:.4f} | "
        f"{row.resistance_20d:.4f} / {row.resistance_60d:.4f} | "
        f"{row.predicted_next_price:.4f} | {row.predicted_return_pct:.4f}% |"
        for row in technical.itertuples()
    ] or ["| - | - | unavailable | unavailable | unavailable | unavailable | unavailable | unavailable | unavailable |"]

    market_ranges = [
        f"| `{ticker}` | {_date_range(frame, 'date')} | {len(frame)} |"
        for ticker, frame in sorted(prices.items())
    ] or ["| - | Not available | 0 |"]
    missing_publication_dates = (
        int(pd.to_datetime(news["published_date"], utc=True, errors="coerce").isna().sum())
        if not news.empty and "published_date" in news
        else len(news)
    )
    missing_social_metrics = 0
    if not social.empty:
        metric_columns = ["likes", "comments", "reposts", "views", "author_followers"]
        present = [column for column in metric_columns if column in social]
        missing_social_metrics = int(social[present].isna().sum().sum()) if present else len(social) * len(metric_columns)

    collection_range = _date_range(social, "timestamp")
    news_range = _date_range(news, "published_date")
    llm_status = "enabled" if settings.llm_api_key else "disabled (no LLM_API_KEY configured)"
    best_model_lines = [
        f"| `{ticker}` | {model} |"
        for ticker, model in sorted(selected_models.items())
    ] or ["| - | No model selected |"]
    report = f"""# Final Assignment Report

## Execution status

This report is generated from files produced by `run_pipeline.py`. It does not substitute for actual provider data: when a section says unavailable, no result is asserted.

## Stocks analyzed

| Exchange | Ticker | Company |
|---|---|---|
{chr(10).join(ticker_lines)}

## Data sources and actor configuration

| Market | Source | Apify actor and configured channels |
|---|---|---|
{chr(10).join(source_lines)}

- Market prices: Yahoo Finance daily OHLCV.
- News: Exa relevant, recent, and top-relevance search passes.
- Requested social lookback: {settings.lookback_days} days.
- Observed social timestamp range: {collection_range}.
- Observed news publication-date range: {news_range}.
- Market price date ranges:

| Ticker | Date range | Bars |
|---|---|---:|
{chr(10).join(market_ranges)}

## Sentiment summaries

Social sentiment scorer: FinBERT + VADER; LLM scorer: {llm_status}.

| Ticker | Social posts | Mean social sentiment |
|---|---:|---:|
{chr(10).join(social_summary)}

| Ticker | News articles | Mean news sentiment |
|---|---:|---:|
{chr(10).join(news_summary)}

## Model selection and performance

Per-ticker model selection uses validation RMSE; reported `out_of_sample_test` rows are from the chronological test partition.

| Ticker | Selected model | Selection basis |
|---|---|---|
{chr(10).join(best_model_lines)}

| Ticker | Model | Evaluation split | MAE | RMSE | MAPE (%) | Accuracy | Precision | Recall | F1 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(performance_lines)}

## N+1 forecasts

| Ticker | Signal date | Model | Direction | Predicted next close | Predicted return |
|---|---|---|---|---:|---:|
{chr(10).join(forecast_lines)}

## Technical analysis

Support/resistance levels are trailing 20- and 60-session extrema; predictions are model outputs, not investment advice.

| Ticker | Asset | Current price | Sentiment | Direction | Support 20d / 60d | Resistance 20d / 60d | Predicted next price | Predicted return |
|---|---|---:|---:|---|---:|---:|---:|---:|
{chr(10).join(technical_lines)}

## Limitations

- LLM scoring is {llm_status}; FinBERT and VADER remain available when the LLM key is absent.
- {missing_social_metrics} social engagement cells are missing; missing values are retained as missing in raw records and treated as zero only for engagement feature calculation.
- {missing_publication_dates} news publication dates are unavailable; missing dates are not fabricated.
- Social collection is based on public actor outputs and may have source coverage, permission, and engagement-metric limitations.
- Yahoo Finance history and actor/news responses can change; exchange holidays and market-close cutoffs are approximated through exchange-local date normalization and next-session labels.
- Bullish probability is a score proxy, not a calibrated probability. Forecasts are experimental, and this project is not an execution system or investment advice.

## Reproduction

1. Use Python 3.14.3 and create a fresh virtual environment.
2. Install the exact dependencies from `requirements.txt`.
3. Copy `.env.example` to `.env`; configure Apify, Exa, and optional LLM credentials and actor inputs.
4. Run `python run_pipeline.py` to collect, score, train, evaluate, and generate outputs. Apify actor runs may incur charges.
5. Launch `streamlit run src/dashboard/app.py`.
6. To reproduce modeling from saved inputs without live collection, run `python run_pipeline.py --no-collect`.
7. Run `python -m pytest` and `python -m compileall -q src run_pipeline.py tests`.
"""
    path.write_text(report, encoding="utf-8")
    return path

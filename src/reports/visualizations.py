"""Generate static Plotly HTML charts for the Streamlit dashboard."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go


def save_reports(
    features: pd.DataFrame,
    predictions: pd.DataFrame,
    importance: pd.DataFrame,
    technical: pd.DataFrame,
    prices: dict[str, pd.DataFrame],
    social: pd.DataFrame,
    output_dir: Path,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    if not features.empty and {"date", "sentiment_score", "ticker"}.issubset(features.columns):
        fig = px.line(features, x="date", y="sentiment_score", color="ticker", title="Daily lagged social sentiment")
        fig.write_html(output_dir / "sentiment_trends.html")
        if "news_sentiment" in features:
            fig = px.line(features, x="date", y="news_sentiment", color="ticker", title="Daily lagged news sentiment")
            fig.write_html(output_dir / "news_sentiment.html")
        if not social.empty and {"ticker", "text"}.issubset(social.columns):
            ranking = social.groupby("ticker").size().rename("social_mention_count").sort_values(
                ascending=False
            ).reset_index()
            fig = px.bar(ranking, x="ticker", y="social_mention_count", title="Social mention ranking")
            fig.write_html(output_dir / "social_mentions.html")
    if {"target_date", "target_next_close", "predicted_next_price", "ticker"}.issubset(predictions.columns):
        test_predictions = predictions.loc[
            predictions.get("prediction_type", pd.Series(index=predictions.index, dtype=str))
            == "out_of_sample_test"
        ].dropna(subset=["target_date", "target_next_close", "predicted_next_price"])
        if not test_predictions.empty:
            fig = go.Figure()
            for ticker, frame in test_predictions.groupby("ticker"):
                fig.add_trace(go.Scatter(x=frame["target_date"], y=frame["target_next_close"],
                                         name=f"{ticker} actual"))
                fig.add_trace(go.Scatter(x=frame["target_date"], y=frame["predicted_next_price"],
                                         name=f"{ticker} predicted"))
            fig.update_layout(title="Next-session close: out-of-sample predictions vs actual")
            fig.write_html(output_dir / "prediction_vs_actual.html")
    if not importance.empty:
        grouped = importance.groupby("feature", as_index=False)["importance"].mean().nlargest(20, "importance")
        px.bar(grouped.sort_values("importance"), x="importance", y="feature", orientation="h",
               title="Mean feature importance").write_html(output_dir / "feature_importance.html")
    for ticker, price_frame in prices.items():
        if price_frame.empty or ticker not in set(technical["ticker"]):
            continue
        summary = technical.loc[technical["ticker"] == ticker].iloc[0]
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=price_frame["date"], y=price_frame["close"], name="Close"))
        for field in ("support_20d", "support_60d"):
            fig.add_hline(y=summary[field], line_dash="dash", annotation_text=field.replace("_", " "))
        for field in ("resistance_20d", "resistance_60d"):
            fig.add_hline(y=summary[field], line_dash="dot", annotation_text=field.replace("_", " "))
        fig.update_layout(title=f"{ticker} support and resistance", xaxis_title="Date", yaxis_title="Price")
        fig.write_html(output_dir / f"support_resistance_{ticker}.html")

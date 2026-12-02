"""Interactive Streamlit dashboard for sentiment and next-session forecasts."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "output"
DATA = ROOT / "data" / "processed"

st.set_page_config(page_title="HK / Korea Sentiment Agent", layout="wide")
st.title("Hong Kong & South Korea Equity Sentiment Agent")
st.caption("Research dashboard. Forecasts are experimental and are not investment advice.")


def read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


technical = read_csv(OUTPUT / "technical_analysis.csv")
metrics = read_csv(OUTPUT / "metrics.csv")
predictions = read_csv(OUTPUT / "predictions.csv")
features = read_csv(DATA / "features.csv")
importance = read_csv(OUTPUT / "feature_importance.csv")
if technical.empty:
    st.info("No pipeline results found. Configure .env, install dependencies, and run `python run_pipeline.py`.")
    st.stop()

tickers = technical["ticker"].tolist()
ticker = st.sidebar.selectbox("Ticker", tickers)
selected = technical.loc[technical["ticker"] == ticker].iloc[0]
cols = st.columns(4)
cols[0].metric("Current price", f"{selected['current_price']:.2f}")
cols[1].metric("Predicted next close", f"{selected['predicted_next_price']:.2f}",
               f"{selected['predicted_return_pct']:+.2f}%")
cols[2].metric("Trend", str(selected["trend"]))
cols[3].metric("Forecast status", str(selected["status"]))
st.write(f"**Support:** {selected['support']:.2f}  ·  **Resistance:** {selected['resistance']:.2f}")
price_frame = read_csv(ROOT / "data" / "raw" / f"prices_{ticker}.csv")
if not price_frame.empty:
    price_chart = go.Figure()
    price_chart.add_trace(go.Scatter(x=price_frame["date"], y=price_frame["close"], name="Close"))
    price_chart.add_hline(y=selected["support_20d"], line_dash="dash", annotation_text="20-session support")
    price_chart.add_hline(y=selected["support_60d"], line_dash="dash", annotation_text="60-session support")
    price_chart.add_hline(y=selected["resistance_20d"], line_dash="dot", annotation_text="20-session resistance")
    price_chart.add_hline(y=selected["resistance_60d"], line_dash="dot", annotation_text="60-session resistance")
    price_chart.update_layout(title="Price with trailing support / resistance", xaxis_title="Date", yaxis_title="Price")
    st.plotly_chart(price_chart, use_container_width=True)

left, right = st.columns(2)
with left:
    if not features.empty:
        chart = features[features["ticker"] == ticker]
        st.plotly_chart(px.line(chart, x="date", y="sentiment_score", title="Lagged social sentiment"), use_container_width=True)
        if "news_sentiment" in chart:
            st.plotly_chart(px.line(chart, x="date", y="news_sentiment", title="Lagged news sentiment"), use_container_width=True)
with right:
    if not predictions.empty:
        chart = predictions[
            (predictions["ticker"] == ticker)
            & (predictions["prediction_type"] == "out_of_sample_test")
        ].dropna(subset=["target_date", "target_next_close", "predicted_next_price"])
        chart = chart.melt(id_vars="target_date", value_vars=["target_next_close", "predicted_next_price"],
                           var_name="series", value_name="price")
        st.plotly_chart(px.line(chart, x="target_date", y="price", color="series",
                                title="Out-of-sample prediction vs actual"),
                        use_container_width=True)
    if not importance.empty:
        chart = importance[importance["ticker"] == ticker].nlargest(15, "importance")
        st.plotly_chart(px.bar(chart.sort_values("importance"), x="importance", y="feature", orientation="h",
                               title="Feature importance"), use_container_width=True)

st.subheader("Ranking tables")
ranking_tabs = st.tabs(["Social mentions", "Sentiment", "Bullish probability", "Predicted return"])
ranking_files = [
    ("ranking_social_mention_count.csv", "social_mention_count"),
    ("ranking_sentiment_score.csv", "sentiment_score"),
    ("ranking_bullish_probability.csv", "bullish_probability"),
    ("ranking_predicted_return_pct.csv", "predicted_return_pct"),
]
for tab, (filename, _) in zip(ranking_tabs, ranking_files):
    with tab:
        frame = read_csv(OUTPUT / filename)
        if not frame.empty:
            st.dataframe(frame, use_container_width=True, hide_index=True)
if not metrics.empty:
    st.subheader("Out-of-sample / walk-forward metrics")
    st.dataframe(metrics[metrics["ticker"] == ticker], use_container_width=True, hide_index=True)

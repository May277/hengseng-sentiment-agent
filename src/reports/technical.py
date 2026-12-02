"""Simple, reproducible support/resistance and trend summaries."""

from __future__ import annotations

import pandas as pd


def technical_summary(prices: pd.DataFrame, predicted_return: float | None = None) -> dict[str, float | str | None]:
    """Derive trailing range levels, moving-average trend, and forecast direction."""
    frame = prices.sort_values("date").tail(60)
    if frame.empty:
        raise ValueError("Cannot create technical summary without price data")
    close = frame["close"].astype(float)
    current = float(close.iloc[-1])
    low_20 = float(frame["low"].astype(float).tail(20).min())
    high_20 = float(frame["high"].astype(float).tail(20).max())
    low_60 = float(frame["low"].astype(float).min())
    high_60 = float(frame["high"].astype(float).max())
    sma_short = float(close.tail(5).mean())
    sma_long = float(close.tail(20).mean())
    trend = "uptrend" if sma_short > sma_long else "downtrend" if sma_short < sma_long else "sideways"
    ret = None if predicted_return is None else float(predicted_return)
    return {
        "current_price": current,
        "support": low_20,
        "resistance": high_20,
        "support_20d": low_20,
        "support_60d": low_60,
        "resistance_20d": high_20,
        "resistance_60d": high_60,
        "trend": trend,
        "status": "bullish" if (ret is not None and ret > 0) else "bearish" if ret is not None else trend,
        "predicted_return_pct": None if ret is None else ret * 100,
        "predicted_next_price": None if ret is None else current * (1 + ret),
    }

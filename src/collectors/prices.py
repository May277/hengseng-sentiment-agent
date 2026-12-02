"""Yahoo Finance OHLCV collection."""

from __future__ import annotations

import logging

import pandas as pd
import yfinance as yf

from src.config import ASSETS, Settings

LOGGER = logging.getLogger(__name__)

EXCHANGE_TIMEZONES = {"Hong Kong": "Asia/Hong_Kong", "South Korea": "Asia/Seoul"}


def collect_prices(settings: Settings) -> dict[str, pd.DataFrame]:
    """Download daily adjusted market history for the configured universe."""
    frames: dict[str, pd.DataFrame] = {}
    for exchange, tickers in ASSETS.items():
        for ticker in tickers:
            try:
                frame = yf.Ticker(ticker).history(period=settings.price_period, interval="1d", auto_adjust=True)
            except Exception as exc:
                raise RuntimeError(f"Yahoo Finance download failed for {ticker}: {exc}") from exc
            if frame.empty:
                raise RuntimeError(f"Yahoo Finance returned no price history for {ticker}")
            frame = frame.rename_axis("date").reset_index()
            frame.columns = [str(column).lower().replace(" ", "_") for column in frame.columns]
            timezone_name = EXCHANGE_TIMEZONES[exchange]
            frame["date"] = (
                pd.to_datetime(frame["date"], utc=True, errors="coerce")
                .dt.tz_convert(timezone_name)
                .dt.tz_localize(None)
                .dt.normalize()
            )
            frame = frame.dropna(subset=["date"])
            frame["ticker"] = ticker
            frame["exchange"] = exchange
            frames[ticker] = frame
            LOGGER.info("Downloaded %d daily bars for %s", len(frame), ticker)
    return frames

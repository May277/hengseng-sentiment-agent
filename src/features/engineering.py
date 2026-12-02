"""Build leak-aware daily sentiment, technical, and N+1 target features."""

from __future__ import annotations

import numpy as np
import pandas as pd

SOCIAL_METRICS = (
    "sentiment_score",
    "weighted_sentiment",
    "engagement_weighted_sentiment",
    "social_mention_count",
    "social_sentiment_volatility",
    "social_sentiment_momentum",
    "news_sentiment",
    "news_mention_count",
)


def _market_timezone(ticker: str) -> str:
    if ticker.endswith(".HK"):
        return "Asia/Hong_Kong"
    if ticker.endswith(".KS"):
        return "Asia/Seoul"
    raise ValueError(f"Cannot determine exchange timezone for ticker: {ticker}")


def _as_dates(series: pd.Series, timezone_name: str) -> pd.Series:
    return (
        pd.to_datetime(series, utc=True, errors="coerce")
        .dt.tz_convert(timezone_name)
        .dt.tz_localize(None)
        .dt.normalize()
    )


def _daily_social(frame: pd.DataFrame, timezone_name: str) -> pd.DataFrame:
    columns = ["date", "sentiment_score", "weighted_sentiment", "engagement_weighted_sentiment", "social_mention_count",
               "social_sentiment_volatility", "social_sentiment_momentum"]
    if frame.empty:
        return pd.DataFrame(columns=columns)
    data = frame.copy()
    data["date"] = _as_dates(data["timestamp"], timezone_name)
    data = data.dropna(subset=["date", "sentiment_score"])
    if "confidence" not in data:
        data["confidence"] = 1.0
    data["confidence"] = pd.to_numeric(data["confidence"], errors="coerce").fillna(0).clip(0, 1)
    engagement = (
        data[["likes", "comments", "reposts", "views", "author_followers"]]
        .apply(pd.to_numeric, errors="coerce")
        .fillna(0)
    )
    # Log scaling limits dominance by viral posts while retaining popularity signal.
    data["engagement_weight"] = 1.0 + np.log1p(
        engagement["likes"] + 2 * engagement["comments"] + 2 * engagement["reposts"]
        + 0.05 * engagement["views"] + 0.01 * engagement["author_followers"]
    )
    data["weighted_value"] = data["sentiment_score"] * data["engagement_weight"]
    data["confidence_weighted_value"] = data["sentiment_score"] * data["confidence"]
    daily = data.groupby("date").agg(
        sentiment_score=("sentiment_score", "mean"),
        confidence_weighted_sum=("confidence_weighted_value", "sum"),
        confidence_weight=("confidence", "sum"),
        weighted_sum=("weighted_value", "sum"),
        engagement_weight=("engagement_weight", "sum"),
        social_mention_count=("sentiment_score", "size"),
        social_sentiment_volatility=("sentiment_score", "std"),
    )
    daily["weighted_sentiment"] = (
        daily["confidence_weighted_sum"] / daily["confidence_weight"].replace(0, np.nan)
    )
    daily["engagement_weighted_sentiment"] = daily["weighted_sum"] / daily["engagement_weight"].replace(0, np.nan)
    daily["social_sentiment_volatility"] = daily["social_sentiment_volatility"].fillna(0)
    daily[["weighted_sentiment", "engagement_weighted_sentiment"]] = daily[
        ["weighted_sentiment", "engagement_weighted_sentiment"]
    ].fillna(daily["sentiment_score"])
    daily["social_sentiment_momentum"] = daily["sentiment_score"].diff()
    return daily.reset_index()[columns]


def _daily_news(frame: pd.DataFrame, timezone_name: str) -> pd.DataFrame:
    columns = ["date", "news_sentiment", "news_mention_count"]
    if frame.empty:
        return pd.DataFrame(columns=columns)
    data = frame.copy()
    date_column = "published_date" if "published_date" in data else "timestamp"
    data["date"] = _as_dates(data[date_column], timezone_name)
    data = data.dropna(subset=["date", "sentiment_score"])
    return data.groupby("date").agg(
        news_sentiment=("sentiment_score", "mean"),
        news_mention_count=("sentiment_score", "size"),
    ).reset_index()


def build_feature_frame(
    prices: pd.DataFrame,
    social: pd.DataFrame,
    news: pd.DataFrame,
    *,
    ticker: str,
) -> pd.DataFrame:
    """Create one row per market session and a next-session target."""
    required_price_columns = {"date", "open", "high", "low", "close", "volume"}
    if not required_price_columns.issubset(prices.columns):
        raise ValueError(f"Price data missing columns: {sorted(required_price_columns - set(prices.columns))}")
    timezone_name = _market_timezone(ticker)
    price = prices.copy()
    price["date"] = _as_dates(price["date"], timezone_name)
    price = price.dropna(subset=["date"]).sort_values("date").drop_duplicates("date", keep="last")
    price = price[["date", "open", "high", "low", "close", "volume"]].copy()
    price["ticker"] = ticker
    for name in ("open", "high", "low", "close", "volume"):
        price[name] = pd.to_numeric(price[name], errors="coerce")
    social_daily = _daily_social(
        social[social["ticker"] == ticker] if not social.empty else social,
        timezone_name,
    )
    news_daily = _daily_news(
        news[news["ticker"] == ticker] if not news.empty else news,
        timezone_name,
    )

    # Make each calendar day's complete sentiment observable on the following day,
    # then carry the latest known observation through weekends and market holidays.
    sentiment = social_daily.merge(news_daily, on="date", how="outer").sort_values("date")
    for name in ("sentiment_score", "weighted_sentiment", "engagement_weighted_sentiment", "social_mention_count",
                 "social_sentiment_volatility", "social_sentiment_momentum", "news_sentiment", "news_mention_count"):
        if name not in sentiment:
            sentiment[name] = 0.0
    sentiment[list(SOCIAL_METRICS)] = sentiment[list(SOCIAL_METRICS)].fillna(0)
    sentiment["date"] = sentiment["date"] + pd.Timedelta(days=1)
    result = pd.merge_asof(
        price.sort_values("date"),
        sentiment.sort_values("date"),
        on="date",
        direction="backward",
        allow_exact_matches=True,
    )
    result[list(SOCIAL_METRICS)] = result[list(SOCIAL_METRICS)].fillna(0)
    result["return_1d"] = result["close"].pct_change()
    result["return_5d"] = result["close"].pct_change(5)
    result["volatility_5d"] = result["return_1d"].rolling(5, min_periods=2).std()
    result["sma_5"] = result["close"].rolling(5, min_periods=1).mean()
    result["sma_20"] = result["close"].rolling(20, min_periods=1).mean()
    result["volume_change"] = result["volume"].pct_change().replace([np.inf, -np.inf], np.nan)
    for column in (
        "sentiment_score",
        "weighted_sentiment",
        "engagement_weighted_sentiment",
        "news_sentiment",
        "social_mention_count",
    ):
        result[f"{column}_ma_3"] = result[column].rolling(3, min_periods=1).mean()
        result[f"{column}_lag_1"] = result[column].shift(1)
    result["target_next_close"] = result["close"].shift(-1)
    result["target_next_date"] = result["date"].shift(-1)
    result["target_next_return"] = result["target_next_close"] / result["close"] - 1
    result["target_next_direction"] = (result["target_next_return"] > 0).astype("Int64")
    result.loc[result["target_next_return"].isna(), "target_next_direction"] = pd.NA
    result = result.replace([np.inf, -np.inf], np.nan)
    return result

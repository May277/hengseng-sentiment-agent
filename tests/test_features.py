import pandas as pd

from src.features.engineering import build_feature_frame


def test_sentiment_is_lagged_and_targets_are_next_session():
    dates = pd.date_range("2025-01-02", periods=4, freq="B")
    prices = pd.DataFrame({
        "date": dates, "open": [10, 11, 12, 13], "high": [11, 12, 13, 14],
        "low": [9, 10, 11, 12], "close": [10, 11, 12, 13], "volume": [100] * 4,
    })
    social = pd.DataFrame({
        "ticker": ["0700.HK"] * 2, "timestamp": [dates[0], dates[1]],
        "sentiment_score": [0.8, -0.4], "likes": [1, 2], "comments": [0, 0],
        "reposts": [0, 0], "views": [0, 0], "author_followers": [0, 0],
    })
    features = build_feature_frame(prices, social, pd.DataFrame(), ticker="0700.HK")
    assert features.loc[0, "sentiment_score"] == 0
    assert features.loc[1, "sentiment_score"] == 0.8
    assert features.loc[1, "weighted_sentiment"] == 0.8
    assert features.loc[0, "target_next_close"] == 11
    assert features.loc[0, "target_next_date"] == dates[1]
    assert features.loc[2, "target_next_return"] > 0
    assert pd.isna(features.loc[3, "target_next_return"])


def test_empty_sentiment_preserves_price_rows():
    prices = pd.DataFrame({
        "date": pd.date_range("2025-01-02", periods=2, freq="B"),
        "open": [10, 10], "high": [11, 11], "low": [9, 9], "close": [10, 10], "volume": [5, 6],
    })
    result = build_feature_frame(prices, pd.DataFrame(), pd.DataFrame(), ticker="0700.HK")
    assert len(result) == 2
    assert result["sentiment_score"].sum() == 0

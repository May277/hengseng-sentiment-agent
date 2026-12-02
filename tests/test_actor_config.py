import json

from src.config import actor_configuration


def test_telegram_inputs_include_channels_window_and_ticker_terms(monkeypatch):
    monkeypatch.setenv("APIFY_ACTOR_HK_TELEGRAM", "automation-lab~telegram-scraper")
    monkeypatch.setenv(
        "APIFY_INPUT_HK_TELEGRAM",
        json.dumps({"channels": ["hkexnews", "marketfeed"], "maxMessages": 100}),
    )

    actor_id, payload = actor_configuration(
        "telegram_hk",
        "0700.HK",
        "2026-11-22T00:00:00+00:00",
        "2026-12-02T00:00:00+00:00",
    )

    assert actor_id == "automation-lab~telegram-scraper"
    assert payload["channels"] == ["hkexnews", "marketfeed"]
    assert payload["lastNDays"] == 10
    assert "Tencent" in payload["keywords"]


def test_naver_defaults_use_market_stock_code_and_date_window(monkeypatch):
    monkeypatch.setenv("APIFY_ACTOR_KR_NAVER", "hgservices~naver-stock-discussion-scraper")
    monkeypatch.setenv("APIFY_INPUT_KR_NAVER", '{"maxResults":100}')

    actor_id, payload = actor_configuration(
        "naver",
        "005930.KS",
        "2026-11-22T00:00:00+00:00",
        "2026-12-02T00:00:00+00:00",
    )

    assert actor_id == "hgservices~naver-stock-discussion-scraper"
    assert payload["stocks"] == ["005930"]
    assert payload["dateFrom"] == "2026-11-22"
    assert payload["maxResults"] == 100

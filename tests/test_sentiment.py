import pytest

from dataclasses import replace

from src.config import Settings
from src.sentiment import scorers


def test_llm_scorer_is_disabled_without_api_key():
    settings = replace(Settings.from_env(), llm_api_key=None)
    assert scorers.score_llm("A sample financial headline", settings) is None


def test_score_text_works_without_llm(monkeypatch):
    settings = replace(Settings.from_env(), llm_api_key=None)
    monkeypatch.setattr(scorers, "score_finbert", lambda _text: 0.8)
    monkeypatch.setattr(scorers, "score_vader", lambda _text: 0.4)

    result = scorers.score_text("Positive financial headline", settings)

    assert result["sentiment_score"] == pytest.approx(0.6)
    assert result["sentiment_label"] == "bullish"
    assert result["llm_score"] is None
    assert 0 <= result["confidence"] <= 1

"""Apply sentiment models to social posts and news."""

from __future__ import annotations

import logging
from typing import Any

import pandas as pd
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from src.config import Settings
from src.sentiment.scorers import score_text

LOGGER = logging.getLogger(__name__)


@retry(
    retry=retry_if_exception_type(RuntimeError),
    wait=wait_exponential(multiplier=1, min=1, max=8),
    stop=stop_after_attempt(2),
    reraise=True,
)
def _score(text: str, settings: Settings) -> dict[str, Any]:
    return score_text(text, settings)


def score_frame(frame: pd.DataFrame, text_column: str, settings: Settings) -> pd.DataFrame:
    """Score text rows, deduplicating repeated exact text within a batch."""
    if frame.empty:
        return frame.assign(
            sentiment_score=pd.Series(dtype=float),
            sentiment_label=pd.Series(dtype=str),
            confidence=pd.Series(dtype=float),
        )
    if text_column not in frame:
        raise ValueError(f"Missing sentiment text column: {text_column}")
    cache: dict[str, dict[str, Any]] = {}
    rows = []
    for text in frame[text_column].fillna("").astype(str):
        if text not in cache:
            cache[text] = _score(text, settings)
        rows.append(cache[text])
    return pd.concat([frame.reset_index(drop=True), pd.DataFrame(rows)], axis=1)


def score_social_and_news(
    social: pd.DataFrame, news: pd.DataFrame, settings: Settings
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Score both source types using the same model configuration."""
    scored_social = score_frame(social, "text", settings)
    scored_news = score_frame(news, "text", settings)
    LOGGER.info("Scored %d social posts and %d news articles", len(scored_social), len(scored_news))
    return scored_social, scored_news

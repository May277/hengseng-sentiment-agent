"""FinBERT, VADER, and optional OpenAI-compatible LLM sentiment scorers."""

from __future__ import annotations

import json
import logging
import re
from typing import Any

import requests
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

from src.config import Settings

LOGGER = logging.getLogger(__name__)
_FINBERT_PIPELINE: Any = None
_VADER = SentimentIntensityAnalyzer()
_LABELS = {"positive": 1.0, "neutral": 0.0, "negative": -1.0, "bullish": 1.0, "bearish": -1.0}


def score_vader(text: str) -> float:
    """Return VADER's compound score in [-1, 1]."""
    return float(_VADER.polarity_scores(text)["compound"])


def score_finbert(text: str) -> float:
    """Return FinBERT's signed class probability; model loads lazily on first use."""
    global _FINBERT_PIPELINE
    if _FINBERT_PIPELINE is None:
        try:
            from transformers import pipeline
        except ImportError as exc:
            raise RuntimeError("FinBERT requires the transformers and torch dependencies") from exc
        _FINBERT_PIPELINE = pipeline(
            "text-classification",
            model="ProsusAI/finbert",
            tokenizer="ProsusAI/finbert",
            top_k=None,
            truncation=True,
            max_length=512,
        )
    output = _FINBERT_PIPELINE(text[:4000])[0]
    probabilities = {str(item["label"]).lower(): float(item["score"]) for item in output}
    return probabilities.get("positive", 0.0) - probabilities.get("negative", 0.0)


def score_llm(text: str, settings: Settings) -> float | None:
    """Classify sentiment with an optional OpenAI-compatible chat endpoint."""
    if not settings.llm_api_key:
        return None
    response = requests.post(
        f"{settings.llm_base_url}/chat/completions",
        headers={"Authorization": f"Bearer {settings.llm_api_key}", "Content-Type": "application/json"},
        json={
            "model": settings.llm_model,
            "temperature": 0,
            "response_format": {"type": "json_object"},
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "Classify the financial-market sentiment expressed by the text. "
                        "Return JSON only with label (bullish, bearish, neutral) and confidence (0 to 1)."
                    ),
                },
                {"role": "user", "content": text[:4000]},
            ],
        },
        timeout=settings.request_timeout_seconds,
    )
    response.raise_for_status()
    try:
        content = response.json()["choices"][0]["message"]["content"]
        result = json.loads(content)
        label = str(result["label"]).lower()
        confidence = float(result["confidence"])
    except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
        raise ValueError("LLM returned an invalid sentiment response") from exc
    if label not in {"bullish", "bearish", "neutral"} or not 0 <= confidence <= 1:
        raise ValueError("LLM sentiment label or confidence is outside the expected range")
    return _LABELS[label] * confidence


def score_text(text: str, settings: Settings) -> dict[str, Any]:
    """Combine available scorers and derive class and scorer-agreement confidence."""
    if not isinstance(text, str) or not text.strip():
        return {"sentiment_score": 0.0, "sentiment_label": "neutral", "confidence": 0.0,
                "finbert_score": None, "vader_score": None, "llm_score": None}

    finbert = score_finbert(text)
    vader = score_vader(text)
    try:
        llm = score_llm(text, settings)
    except (requests.RequestException, ValueError):
        LOGGER.exception("LLM sentiment request failed; retaining FinBERT/VADER scores")
        llm = None
    values = [value for value in (finbert, vader, llm) if value is not None]
    combined = sum(values) / len(values)
    labels = [1 if value > 0.05 else -1 if value < -0.05 else 0 for value in values]
    agreement = sum(label == (1 if combined > 0.05 else -1 if combined < -0.05 else 0) for label in labels)
    confidence = min(1.0, abs(combined) * 0.65 + (agreement / len(labels)) * 0.35)
    label = "bullish" if combined > 0.05 else "bearish" if combined < -0.05 else "neutral"
    return {
        "sentiment_score": combined,
        "sentiment_label": label,
        "confidence": confidence,
        "finbert_score": finbert,
        "vader_score": vader,
        "llm_score": llm,
    }

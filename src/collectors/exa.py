"""Exa news search with relevance and recency retrieval passes."""

from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone
from typing import Any

from src.config import ASSETS, Settings
from src.utils import request_json

LOGGER = logging.getLogger(__name__)


def _parse_results(
    results: list[dict[str, Any]],
    ticker: str,
    exchange: str,
    company: str,
    search_type: str,
) -> list[dict[str, Any]]:
    parsed: list[dict[str, Any]] = []
    for result in results:
        url = result.get("url")
        title = result.get("title") or ""
        if not url or not title:
            continue
        parsed.append(
            {
                "ticker": ticker,
                "exchange": exchange,
                "company": company,
                "title": title,
                "text": result.get("text") or result.get("summary") or title,
                "url": url,
                "published_date": result.get("publishedDate") or result.get("published_date"),
                "source": result.get("author") or result.get("source") or "",
                "retrieval_type": search_type,
            }
        )
    return parsed


def _search(
    settings: Settings,
    ticker: str,
    exchange: str,
    company: str,
    *,
    search_type: str,
    published_after: str | None = None,
) -> list[dict[str, Any]]:
    query = f'"{company}" OR "{ticker}" stock news'
    body: dict[str, Any] = {
        "query": query,
        "type": "neural" if search_type == "top_relevance" else "auto",
        "category": "news",
        "numResults": 10,
        "contents": {"text": {"maxCharacters": 2500}},
        "useAutoprompt": True,
    }
    if published_after:
        body["startPublishedDate"] = published_after
    response = request_json(
        "POST",
        "https://api.exa.ai/search",
        timeout=settings.request_timeout_seconds,
        headers={"x-api-key": settings.exa_api_key or "", "Content-Type": "application/json"},
        json_body=body,
    )
    results = response.get("results", [])
    if not isinstance(results, list):
        raise ValueError("Unexpected Exa response: results must be a list")
    return _parse_results(results, ticker, exchange, company, search_type)


def collect_news(settings: Settings) -> list[dict[str, Any]]:
    """Retrieve relevant, recent, and top-relevance news for each research asset."""
    if not settings.exa_api_key:
        raise RuntimeError("EXA_API_KEY is required to collect news")
    since = (datetime.now(timezone.utc) - timedelta(days=settings.lookback_days)).isoformat()
    gathered: dict[tuple[str, str], dict[str, Any]] = {}
    for exchange, tickers in ASSETS.items():
        for ticker, company in tickers.items():
            # The first pass is an unbounded relevance search; the second is recent news.
            passes = (
                ("relevant", None),
                ("recent", since),
                ("top_relevance", None),
            )
            for search_type, published_after in passes:
                for item in _search(
                    settings,
                    ticker,
                    exchange,
                    company,
                    search_type=search_type,
                    published_after=published_after,
                ):
                    key = (ticker, item["url"])
                    if key not in gathered:
                        gathered[key] = item
                    else:
                        gathered[key]["retrieval_type"] += f",{search_type}"
            LOGGER.info("Retrieved %d unique news articles for %s", sum(k[0] == ticker for k in gathered), ticker)
    return list(gathered.values())

"""Apify actor integration for configurable social discussion sources."""

from __future__ import annotations

import logging
import math
from datetime import datetime, timedelta, timezone
from typing import Any
from urllib.parse import quote

import pandas as pd

from src.config import ASSETS, SOCIAL_SOURCES, Settings, actor_configuration
from src.utils import request_json

LOGGER = logging.getLogger(__name__)

ALIASES: dict[str, tuple[str, ...]] = {
    "text": ("own_text", "text", "postText", "content", "message", "body", "title"),
    "timestamp": ("timestamp", "writtenAt", "createdAt", "created_at", "publishedAt", "date", "time"),
    "likes": ("likes", "like_count", "likeCount", "upvotes", "totalReactions", "reactions"),
    "comments": ("comments", "commentCount", "reply_count", "replyCount", "replies"),
    "reposts": ("reposts", "shares", "shareCount", "retweets", "forwardCount", "forwards"),
    "views": ("views", "viewCount", "impressions"),
    "author_followers": (
        "authorFollowers", "followers", "followerCount", "author_followers", "channelSubscribers", "subscribers"
    ),
    "author": ("author", "username", "userName", "user", "authorName"),
    "url": ("url", "thread_url", "postUrl", "permalink", "link"),
}


def _first(item: dict[str, Any], names: tuple[str, ...], default: Any = None) -> Any:
    for name in names:
        if item.get(name) is not None and item.get(name) != "":
            return item[name]
    return default


def normalize_post(item: dict[str, Any], *, ticker: str, exchange: str, source: str) -> dict[str, Any] | None:
    """Map common actor output variants to a stable social-post schema."""
    text = _first(item, ALIASES["text"])
    timestamp = _first(item, ALIASES["timestamp"])
    if not text or not timestamp:
        return None
    author_data = item.get("author") if isinstance(item.get("author"), dict) else {}
    followers = _first(item, ALIASES["author_followers"])
    if followers is None:
        followers = _first(author_data, ("followers", "followerCount"))
    return {
        "ticker": ticker,
        "exchange": exchange,
        "source": source,
        "source_channel": _first(item, ("channelUsername", "channelTitle", "channel")),
        "text": str(text).strip(),
        "timestamp": timestamp,
        "likes": _numeric(_first(item, ALIASES["likes"])),
        "comments": _numeric(_first(item, ALIASES["comments"])),
        "reposts": _numeric(_first(item, ALIASES["reposts"])),
        "views": _numeric(_first(item, ALIASES["views"])),
        "author_followers": _numeric(followers),
        "author": _first(item, ALIASES["author"], author_data.get("name", "")),
        "url": _first(item, ALIASES["url"], ""),
    }


def _numeric(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return None
    return max(0.0, numeric) if math.isfinite(numeric) else None


def collect_social(settings: Settings) -> list[dict[str, Any]]:
    """Collect configured actor datasets for the previous lookback window."""
    if not settings.apify_token:
        raise RuntimeError("APIFY_TOKEN is required to collect social data")
    until_dt = datetime.now(timezone.utc)
    since_dt = until_dt - timedelta(days=settings.lookback_days)
    since, until = since_dt.isoformat(), until_dt.isoformat()
    collected: list[dict[str, Any]] = []
    missing: list[str] = []
    for exchange, sources in SOCIAL_SOURCES.items():
        tickers = ASSETS[exchange]
        for source_key, _actor_env in sources.items():
            for ticker in tickers:
                actor_id, actor_input = actor_configuration(source_key, ticker, since, until)
                if not actor_id:
                    missing.append(f"{exchange}/{source_key}")
                    continue
                actor_path = quote(actor_id.replace("/", "~"), safe="~")
                url = f"https://api.apify.com/v2/acts/{actor_path}/run-sync-get-dataset-items"
                payload = request_json(
                    "POST",
                    url,
                    timeout=settings.request_timeout_seconds,
                    params={
                        "token": settings.apify_token,
                        "timeout": settings.request_timeout_seconds,
                        "format": "json",
                        "clean": "true",
                    },
                    json_body=actor_input,
                )
                if not isinstance(payload, list):
                    raise ValueError(f"Apify actor {actor_id} returned a non-list dataset")
                for item in payload:
                    if not isinstance(item, dict):
                        continue
                    normalized = normalize_post(item, ticker=ticker, exchange=exchange, source=source_key)
                    if normalized:
                        collected.append(normalized)
                LOGGER.info("Collected %d social items for %s via %s", len(payload), ticker, source_key)
    if missing:
        LOGGER.warning("No Apify actor configured for: %s", ", ".join(sorted(set(missing))))
    if collected:
        timestamps = pd.to_datetime([post["timestamp"] for post in collected], utc=True, errors="coerce")
        window_start = pd.Timestamp(since_dt)
        window_end = pd.Timestamp(until_dt)
        collected = [
            post for post, timestamp in zip(collected, timestamps)
            if not pd.isna(timestamp) and window_start <= timestamp <= window_end
        ]
    if not collected:
        raise RuntimeError("No social posts in the configured lookback window; check actor inputs and output timestamps")
    return collected

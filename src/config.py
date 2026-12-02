"""Project settings and the default research universe."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parents[1]
load_dotenv(ROOT_DIR / ".env")

ASSETS: dict[str, dict[str, str]] = {
    "Hong Kong": {
        "0700.HK": "Tencent Holdings",
        "9988.HK": "Alibaba Group",
        "3690.HK": "Meituan",
        "1810.HK": "Xiaomi",
        "1299.HK": "AIA Group",
    },
    "South Korea": {
        "005930.KS": "Samsung Electronics",
        "000660.KS": "SK Hynix",
        "035420.KS": "NAVER",
        "005380.KS": "Hyundai Motor",
        "035720.KS": "Kakao",
    },
}

ASSET_SEARCH_TERMS: dict[str, list[str]] = {
    "0700.HK": ["0700", "Tencent", "騰訊", "腾讯"],
    "9988.HK": ["9988", "Alibaba", "阿里巴巴"],
    "3690.HK": ["3690", "Meituan", "美團", "美团"],
    "1810.HK": ["1810", "Xiaomi", "小米"],
    "1299.HK": ["1299", "AIA", "友邦"],
    "005930.KS": ["005930", "Samsung Electronics", "삼성전자"],
    "000660.KS": ["000660", "SK Hynix", "SK하이닉스"],
    "035420.KS": ["035420", "NAVER", "네이버"],
    "005380.KS": ["005380", "Hyundai Motor", "현대차"],
    "035720.KS": ["035720", "Kakao", "카카오"],
}

SOCIAL_SOURCES: dict[str, dict[str, str]] = {
    "Hong Kong": {
        "lihkg": "APIFY_ACTOR_HK_LIHKG",
        "futu": "APIFY_ACTOR_HK_FUTU",
        "aastocks": "APIFY_ACTOR_HK_AASTOCKS",
        "telegram_hk": "APIFY_ACTOR_HK_TELEGRAM",
    },
    "South Korea": {
        "naver": "APIFY_ACTOR_KR_NAVER",
        "daum": "APIFY_ACTOR_KR_DAUM",
        "blind": "APIFY_ACTOR_KR_BLIND",
        "telegram_kr": "APIFY_ACTOR_KR_TELEGRAM",
    },
}


@dataclass(frozen=True)
class Settings:
    """Environment-backed runtime configuration."""

    apify_token: str | None
    exa_api_key: str | None
    llm_api_key: str | None
    llm_base_url: str
    llm_model: str
    lookback_days: int
    price_period: str
    request_timeout_seconds: int
    log_level: str
    data_dir: Path
    output_dir: Path

    @classmethod
    def from_env(cls) -> "Settings":
        return cls(
            apify_token=os.getenv("APIFY_TOKEN") or None,
            exa_api_key=os.getenv("EXA_API_KEY") or None,
            llm_api_key=os.getenv("LLM_API_KEY") or None,
            llm_base_url=os.getenv("LLM_BASE_URL", "https://api.openai.com/v1").rstrip("/"),
            llm_model=os.getenv("LLM_MODEL", "gpt-4o-mini"),
            lookback_days=int(os.getenv("LOOKBACK_DAYS", "10")),
            price_period=os.getenv("PRICE_PERIOD", "2y"),
            request_timeout_seconds=int(os.getenv("REQUEST_TIMEOUT_SECONDS", "45")),
            log_level=os.getenv("LOG_LEVEL", "INFO").upper(),
            data_dir=ROOT_DIR / os.getenv("DATA_DIR", "data"),
            output_dir=ROOT_DIR / os.getenv("OUTPUT_DIR", "output"),
        )


def actor_configuration(source_key: str, ticker: str, since: str, until: str) -> tuple[str | None, dict[str, Any]]:
    """Return a configured Apify actor and source-specific input payload."""
    actor_env = next(
        (env_name for group in SOCIAL_SOURCES.values() for key, env_name in group.items() if key == source_key),
        None,
    )
    if actor_env is None:
        raise ValueError(f"Unknown social source: {source_key}")
    actor_id = os.getenv(actor_env) or None
    raw_input = os.getenv(actor_env.replace("ACTOR", "INPUT"), "{}")
    try:
        payload = json.loads(raw_input)
    except json.JSONDecodeError as exc:
        raise ValueError(f"{actor_env.replace('ACTOR', 'INPUT')} must contain valid JSON") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"{actor_env.replace('ACTOR', 'INPUT')} must be a JSON object")
    replacements = {"ticker": ticker, "symbol": ticker.split(".")[0], "query": ticker, "since": since, "until": until}
    payload = _format_values(payload, replacements)
    if source_key == "lihkg":
        payload.setdefault("mode", "search")
        payload.setdefault("keywords", ASSET_SEARCH_TERMS[ticker])
        payload.setdefault("order", "desc_reply_time")
        payload.setdefault("dateFrom", f"{int(os.getenv('LOOKBACK_DAYS', '10'))}d")
        payload.setdefault("maxItems", 50)
        payload.setdefault("aiLabels", False)
    elif source_key == "naver":
        payload.setdefault("stocks", [ticker.split(".")[0]])
        payload.setdefault("dateFrom", since[:10])
        payload.setdefault("maxResults", 100)
    if source_key in {"telegram_hk", "telegram_kr"}:
        payload.setdefault("keywords", ASSET_SEARCH_TERMS[ticker])
        payload.setdefault("lastNDays", int(os.getenv("LOOKBACK_DAYS", "10")))
    return actor_id, payload


def _format_values(value: Any, replacements: dict[str, str]) -> Any:
    if isinstance(value, str):
        for key, replacement in replacements.items():
            value = value.replace("{" + key + "}", replacement)
        return value
    if isinstance(value, list):
        return [_format_values(item, replacements) for item in value]
    if isinstance(value, dict):
        return {key: _format_values(item, replacements) for key, item in value.items()}
    return value

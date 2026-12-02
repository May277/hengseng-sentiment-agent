"""Shared logging, CSV persistence, and resilient HTTP helpers."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import pandas as pd
import requests
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from src.config import Settings


def configure_logging(settings: Settings) -> None:
    logging.basicConfig(
        level=getattr(logging, settings.log_level, logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )


def ensure_directories(settings: Settings) -> None:
    for path in (
        settings.data_dir / "raw",
        settings.data_dir / "processed",
        settings.output_dir,
    ):
        path.mkdir(parents=True, exist_ok=True)


@retry(
    retry=retry_if_exception_type((requests.RequestException, ValueError)),
    wait=wait_exponential(multiplier=1, min=1, max=8),
    stop=stop_after_attempt(3),
    reraise=True,
)
def request_json(
    method: str,
    url: str,
    *,
    timeout: int,
    headers: dict[str, str] | None = None,
    params: dict[str, Any] | None = None,
    json_body: dict[str, Any] | None = None,
) -> Any:
    """Call a JSON HTTP endpoint with bounded retries and explicit errors."""
    response = requests.request(
        method,
        url,
        timeout=timeout,
        headers=headers,
        params=params,
        json=json_body,
    )
    response.raise_for_status()
    try:
        return response.json()
    except requests.JSONDecodeError as exc:
        raise ValueError(f"Expected JSON response from {url}") from exc


def write_csv(frame: pd.DataFrame, path: Path) -> None:
    """Persist a dataframe, creating its parent directory."""
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, encoding="utf-8")

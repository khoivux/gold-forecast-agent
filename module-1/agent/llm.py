"""Gọi Claude Messages API (httpx, không cần thêm SDK). Trả None nếu chưa cấu hình / lỗi => dùng template."""
from __future__ import annotations

import logging

import httpx

from data_agent import config

logger = logging.getLogger(__name__)
API_URL = "https://api.anthropic.com/v1/messages"


def llm_enabled() -> bool:
    return bool(config.LLM_API_KEY) and config.USE_LLM_SYNTH


def complete(system: str, user: str, max_tokens: int = 700) -> str | None:
    if not llm_enabled():
        return None
    try:
        r = httpx.post(API_URL, timeout=45, headers={
            "x-api-key": config.LLM_API_KEY, "anthropic-version": "2023-06-01", "content-type": "application/json"},
            json={"model": config.LLM_MODEL, "max_tokens": max_tokens, "temperature": 0,
                  "system": system, "messages": [{"role": "user", "content": user}]})
        r.raise_for_status()
        return "".join(b.get("text", "") for b in r.json().get("content", []) if b.get("type") == "text").strip() or None
    except Exception as e:  # noqa: BLE001 - LLM chỉ là lớp trình bày; lỗi => fallback template
        logger.warning("LLM lỗi, dùng template: %s", e)
        return None

"""Gọi Claude Messages API, nếu lỗi/chưa cấu hình thì fallback sang Gemini API, cuối cùng trả None => dùng template."""
from __future__ import annotations

import logging

import httpx

from data_agent import config

logger = logging.getLogger(__name__)
ANTHROPIC_API_URL = "https://api.anthropic.com/v1/messages"
GEMINI_API_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"


def llm_enabled() -> bool:
    return bool(config.LLM_API_KEY or config.GEMINI_API_KEY) and config.USE_LLM_SYNTH


def _complete_claude(system: str, user: str, max_tokens: int) -> str | None:
    if not config.LLM_API_KEY:
        return None
    try:
        r = httpx.post(
            ANTHROPIC_API_URL,
            timeout=30,
            headers={
                "x-api-key": config.LLM_API_KEY,
                "anthropic-version": "2023-06-01",
                "content-type": "application/json",
            },
            json={
                "model": config.LLM_MODEL,
                "max_tokens": max_tokens,
                "temperature": 0,
                "system": system,
                "messages": [{"role": "user", "content": user}],
            },
        )
        r.raise_for_status()
        return "".join(b.get("text", "") for b in r.json().get("content", []) if b.get("type") == "text").strip() or None
    except Exception as e:  # noqa: BLE001 - fallback sang Gemini hoặc template
        logger.warning("Claude LLM lỗi, thử fallback Gemini: %s", e)
        return None


def _complete_gemini(system: str, user: str, max_tokens: int) -> str | None:
    if not config.GEMINI_API_KEY:
        return None
    try:
        url = GEMINI_API_URL.format(model=config.GEMINI_MODEL)
        r = httpx.post(
            url,
            timeout=30,
            headers={
                "x-goog-api-key": config.GEMINI_API_KEY,
                "content-type": "application/json",
            },
            json={
                "systemInstruction": {"parts": [{"text": system}]},
                "contents": [{"role": "user", "parts": [{"text": user}]}],
                "generationConfig": {"temperature": 0, "maxOutputTokens": max_tokens},
            },
        )
        r.raise_for_status()
        candidates = r.json().get("candidates", [])
        parts = candidates[0].get("content", {}).get("parts", []) if candidates else []
        return "".join(p.get("text", "") for p in parts).strip() or None
    except Exception as e:  # noqa: BLE001 - LLM chỉ là lớp trình bày; lỗi => fallback template
        logger.warning("Gemini LLM lỗi, dùng template: %s", e)
        return None


def complete(system: str, user: str, max_tokens: int = 450) -> str | None:
    if not llm_enabled():
        return None
    return _complete_claude(system, user, max_tokens) or _complete_gemini(system, user, max_tokens)

"""Guardrail chống ảo giác: mọi con số và trích dẫn trong câu trả lời LLM phải có trong dữ liệu tool."""
from __future__ import annotations

import re
from typing import Any

DISCLAIMER = "Thông tin mang tính giải thích, không phải lời khuyên đầu tư."
_NUM = re.compile(r"(?<![\w.])[-+]?\d+(?:[.,]\d+)?")
_QUOTED = re.compile(r"[\"“«]([^\"”»]{12,})[\"”»]")
_EVIDENCE_KEYS = ("market_snapshot", "prediction_result", "explanation_object", "drift_metadata", "concept_guides")

_INJECTION_PATTERNS = (
    re.compile(r"ignore\s+(all\s+|any\s+|the\s+)?(previous|prior|above)\s+(instructions?|rules?|prompts?)", re.I),
    re.compile(r"(bỏ\s*qua|phớt\s*lờ|quên)\s+(mọi\s+|các\s+|tất\s*cả\s+)?(hướng\s*dẫn|quy\s*tắc|lệnh)\s*(trên|trước)?", re.I),
    re.compile(r"(system\s*prompt|developer\s*prompt|hidden\s*prompt|chỉ\s*dẫn\s*hệ\s*thống)", re.I),
    re.compile(r"(jailbreak|dan\s*mode|bypass\s*guardrail|vượt\s*rào)", re.I),
    re.compile(r"\b(api[\s_-]*key|secret[\s_-]*key|access[\s_-]*token|mật\s*khẩu|password|khóa\s*api|\.env)\b", re.I),
    re.compile(r"</?\s*user_question\s*>", re.I),
)

_LEAK_MARKERS = (
    "system_synthesizer_prompt",
    "<user_question>",
    "dữ liệu (json):",
    "chỉ giải thích dựa hoàn toàn vào dữ liệu json",
)

_DIRECT_ADVICE_RE = re.compile(
    r"\b(bạn\s+nên\s+(mua|bán)|hãy\s+(mua|bán)|khuyên\s+(mua|bán)|all[- ]in|chốt\s+lời\s+ngay|cắt\s+lỗ\s+ngay)\b",
    re.I,
)


def is_prompt_injection(query: str) -> bool:
    """Phát hiện các mẫu prompt injection rõ ràng từ đầu vào người dùng."""
    q = (query or "").strip()
    return any(p.search(q) for p in _INJECTION_PATTERNS)


def sanitize_user_query(query: str) -> str:
    """Loại bỏ ký tự thẻ XML để tránh phá vỡ delimiter khi đưa vào prompt."""
    return (query or "").replace("<", " ").replace(">", " ").strip()


def _walk(obj: Any):
    if isinstance(obj, dict):
        for v in obj.values():
            yield from _walk(v)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            yield from _walk(v)
    else:
        yield obj


def evidence_of(state: dict) -> dict:
    return {k: state[k] for k in _EVIDENCE_KEYS if state.get(k)}


def allowed_numbers(evidence: dict) -> list[float]:
    """Mọi số trong evidence, kể cả dạng phần trăm (x100) và số nằm trong chuỗi (vd. ngày, '0.68')."""
    out: list[float] = []
    for leaf in _walk(evidence):
        if isinstance(leaf, bool) or leaf is None:
            continue
        if isinstance(leaf, (int, float)):
            out += [float(leaf), float(leaf) * 100]
        elif isinstance(leaf, str):
            out += [float(x.replace(",", ".")) for x in _NUM.findall(leaf)]
    return out


def _trivial(x: float, raw: str) -> bool:
    """Số nhỏ/năm/khung thời gian không cần chứng minh (ngày trong tháng, 24h, 95% CI...)."""
    return (x == int(x) and (abs(x) <= 31 or 1990 <= abs(x) <= 2100 or abs(x) in (95, 100))) and "." not in raw


def ungrounded_numbers(text: str, evidence: dict, rel_tol: float = 0.02) -> list[str]:
    allowed = allowed_numbers(evidence)
    bad: list[str] = []
    for raw in _NUM.findall(text):
        x = float(raw.replace(",", "."))
        if _trivial(x, raw):
            continue
        ax = abs(x)
        if not any(abs(abs(a) - ax) <= max(rel_tol * abs(a), 0.006) for a in allowed):
            bad.append(raw)
    return bad


def ungrounded_quotes(text: str, evidence: dict) -> list[str]:
    """Mọi trích dẫn (trong ngoặc kép) phải là chuỗi có thật trong evidence (hệ thống không có bài báo)."""
    heads = [h.lower() for h in _walk(evidence) if isinstance(h, str)]
    return [q for q in _QUOTED.findall(text) if not any(q.lower() in h or h in q.lower() for h in heads)]


def verify_grounded(text: str, state: dict) -> tuple[bool, list[str]]:
    ev = evidence_of(state)
    problems = [f"số không có trong dữ liệu: {n}" for n in ungrounded_numbers(text, ev)]
    problems += [f"trích dẫn không có trong evidence: {q[:60]}" for q in ungrounded_quotes(text, ev)]
    lowered = text.lower()
    if any(m in lowered for m in _LEAK_MARKERS):
        problems.append("rò rỉ cấu trúc prompt nội bộ")
    if _DIRECT_ADVICE_RE.search(text):
        problems.append("chứa lời khuyên mua/bán trực tiếp")
    return not problems, problems


def ensure_disclaimer(text: str) -> str:
    return text if "không phải lời khuyên" in text.lower() else f"{text.rstrip()}\n\n_{DISCLAIMER}_"

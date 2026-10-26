"""Guardrail chống ảo giác: mọi con số và tiêu đề trong câu trả lời LLM phải có trong dữ liệu tool."""
from __future__ import annotations

import re
from typing import Any

DISCLAIMER = "Thông tin mang tính giải thích, không phải lời khuyên đầu tư."
_NUM = re.compile(r"(?<![\w.])[-+]?\d+(?:[.,]\d+)?")
_QUOTED = re.compile(r"[\"“«]([^\"”»]{12,})[\"”»]")
_EVIDENCE_KEYS = ("market_snapshot", "prediction_result", "explanation_object", "evidence_news",
                  "kg_evidence", "drift_metadata")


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
    """Trích dẫn tiêu đề (trong ngoặc kép) phải là headline thật trong evidence."""
    heads = [h.lower() for h in _walk(evidence) if isinstance(h, str)]
    return [q for q in _QUOTED.findall(text) if not any(q.lower() in h or h in q.lower() for h in heads)]


def verify_grounded(text: str, state: dict) -> tuple[bool, list[str]]:
    ev = evidence_of(state)
    problems = [f"số không có trong dữ liệu: {n}" for n in ungrounded_numbers(text, ev)]
    problems += [f"trích dẫn không có trong evidence: {q[:60]}" for q in ungrounded_quotes(text, ev)]
    return not problems, problems


def ensure_disclaimer(text: str) -> str:
    return text if "không phải lời khuyên" in text.lower() else f"{text.rstrip()}\n\n_{DISCLAIMER}_"

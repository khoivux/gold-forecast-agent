"""Giải thích bằng ngôn ngữ tự nhiên (chuyển từ ``module-2/xai/llm_explanation.py``, đổi OpenAI → Claude).

Giữ nguyên nguyên tắc của module-2: LLM chỉ diễn đạt lại Explanation Object, không tự thêm số liệu hay nguyên
nhân, không khuyên đầu tư, phải nói độ bất định và có disclaimer. Thêm một lớp chống bịa số: mọi con số trong
câu trả lời phải có trong dữ liệu gửi đi (``ungrounded_numbers``); có số lạ thì bỏ câu của LLM, dùng template.

Cấu hình qua biến môi trường: ``ANTHROPIC_API_KEY`` (không có thì luôn dùng template), ``LLM_MODEL`` (mặc định
``claude-opus-5-5``), ``LLM_EFFORT`` (mặc định ``low``: đoạn văn ngắn, không cần suy luận sâu).
"""

from __future__ import annotations

import json
import logging
import os
import re
from typing import Any

logger = logging.getLogger(__name__)

DEFAULT_MODEL = "claude-opus-5-5"
FALLBACK_BETA = "server-side-fallback-2026-07-01"

SYSTEM_PROMPT = """Bạn là chuyên gia phân tích thị trường vàng, viết cho người dùng phổ thông.
Dựa HOÀN TOÀN vào Explanation Object (JSON) được gửi kèm, viết một bản giải thích ngắn gọn (tối đa 180 từ).

Quy tắc NGHIÊM NGẶT:
1. KHÔNG tự thêm số liệu, sự kiện hay nguyên nhân không có trong JSON. Chỉ dùng đúng các con số có trong JSON
   (được làm tròn, được đổi sang phần trăm).
2. KHÔNG đưa ra lời khuyên đầu tư (mua, bán, nắm giữ).
3. Phải nói rõ độ bất định (trường uncertainty và khoảng tin cậy nếu có): dự báo theo ngày của giá vàng rất nhiễu.
4. Phân biệt "cách mô hình dùng tín hiệu" với "nguyên nhân thật"; đây là giải thích mô hình, không phải nhân quả.
5. Chỉ trình bày chi tiết các context có strength "strong" hoặc "moderate"; context "weak" chỉ nhắc tóm tắt nếu cần.
6. Nếu explanation_drift.detected là true, nói ngắn gọn rằng một số quan hệ mô hình học được đang ngược với lý
   thuyết (dấu hiệu thị trường đổi chế độ).
7. Viết tiếng Việt, mạch lạc, theo đúng khung:
**Dự đoán:** ...
**Bối cảnh thị trường:** ...
**Độ tin cậy:** ...
⚠️ <disclaimer>"""

USER_TEMPLATE = """Explanation Object:
{payload}

Hãy diễn giải kết quả dự đoán trên cho người dùng."""


# ─────────────────────────────────────────── dữ liệu gửi LLM ──

def llm_payload(obj: dict, max_contexts: int = 5) -> dict:
    """Bản rút gọn của Explanation Object gửi cho LLM: đủ để giải thích, bỏ phần kỹ thuật."""
    contexts = []
    for c in obj.get("contexts", [])[:max_contexts]:
        contexts.append({
            "name": c["name"], "description": c.get("description", ""), "strength": c["strength"],
            "direction": c.get("direction"), "share_pct": c.get("share_pct"), "evidence": c.get("evidence", []),
            "agrees_with_theory": c.get("agrees_with_theory"),
        })
    p = obj.get("prediction", {})
    return {
        "as_of": obj.get("as_of"),
        "prediction": {k: p.get(k) for k in ("horizon", "expected_return", "direction", "confidence_interval_95",
                                             "model_version", "gold_price", "implied_price")},
        "contexts": contexts,
        "uncertainty": obj.get("uncertainty"),
        "drift_status": obj.get("drift_status", {}),
        "explanation_drift": {"detected": obj.get("explanation_drift", {}).get("detected", False)},
        "disclaimer": obj.get("disclaimer"),
    }


# ─────────────────────────────────────────── chống bịa số ──

_NUMBER = re.compile(r"[-+]?\d+(?:[.,]\d+)*")


def _numbers_in(text: str) -> list[float]:
    out = []
    for raw in _NUMBER.findall(text):
        s = raw
        if "," in s and "." in s:                       # 1,234.5 hoặc 1.234,5
            s = s.replace(",", "") if s.rfind(".") > s.rfind(",") else s.replace(".", "").replace(",", ".")
        elif "," in s:
            s = s.replace(",", ".")                     # thập phân kiểu Việt Nam
        try:
            out.append(float(s))
        except ValueError:
            continue
    return out


def _walk(node: Any):
    if isinstance(node, dict):
        for v in node.values():
            yield from _walk(v)
    elif isinstance(node, (list, tuple)):
        for v in node:
            yield from _walk(v)
    else:
        yield node


def allowed_numbers(payload: dict) -> list[float]:
    """Mọi số trong dữ liệu gửi LLM, cả dạng ×100 (phần trăm) và số nằm trong chuỗi (ngày, evidence)."""
    allowed: list[float] = [95.0]                       # mức tin cậy của "khoảng 95%"
    for leaf in _walk(payload):
        if isinstance(leaf, bool) or leaf is None:
            continue
        if isinstance(leaf, (int, float)):
            allowed += [float(leaf), float(leaf) * 100]
        elif isinstance(leaf, str):
            allowed += _numbers_in(leaf)
    return allowed


def ungrounded_numbers(text: str, payload: dict, rel_tol: float = 0.02, abs_tol: float = 0.0051) -> list[float]:
    """Các số trong ``text`` không khớp (sau làm tròn) với số nào trong ``payload``. Bỏ qua số nhỏ 0–10 nguyên
    (đánh số, "24h", "1 phiên")."""
    allowed = allowed_numbers(payload)
    bad = []
    for v in _numbers_in(text):
        if v.is_integer() and 0 <= abs(v) <= 10:
            continue
        ok = any(abs(abs(v) - abs(a)) <= max(abs_tol, rel_tol * abs(a)) for a in allowed)
        if not ok:
            bad.append(v)
    return bad


def validate_output(text: str, payload: dict) -> dict:
    """Kiểm tra câu trả lời (mở rộng ``validate_output`` của module-2)."""
    low = text.lower()
    checks = {
        "has_uncertainty": any(k in low for k in ("bất định", "tin cậy", "không chắc", "uncertainty")),
        "has_disclaimer": any(k in low for k in ("không phải lời khuyên", "⚠️", "disclaimer")),
        "ungrounded_numbers": ungrounded_numbers(text, payload),
    }
    checks["all_passed"] = checks["has_uncertainty"] and checks["has_disclaimer"] and not checks["ungrounded_numbers"]
    return checks


# ─────────────────────────────────────────── template (không cần LLM) ──

_STRENGTH_VI = {"strong": "mạnh", "moderate": "vừa phải", "weak": "yếu"}
_DIRECTION_VI = {"bullish": "hỗ trợ giá vàng", "bearish": "gây áp lực lên giá vàng", "neutral": "trung tính"}


def template_explanation(obj: dict) -> str:
    """Giải thích bằng template (chuyển từ ``generate_template_explanation`` của module-2)."""
    p = obj["prediction"]
    trend = {"bullish": "tăng", "bearish": "giảm"}.get(p["direction"], "đi ngang")
    lines = [f"**Dự đoán:** Mô hình {p['model_version']} dự báo giá vàng {trend} khoảng "
             f"{abs(p['expected_return']) * 100:.2f}% trong {p['horizon']} tới"
             + (f" (tính đến phiên {obj['as_of']})." if obj.get("as_of") else "."),
             "", "**Bối cảnh thị trường:**"]
    shown = [c for c in obj["contexts"] if c["strength"] != "weak"] or obj["contexts"][:2]
    for i, c in enumerate(shown, 1):
        ev = "; ".join(c.get("evidence", [])[:3])
        lines.append(f"{i}. **{c['name']}** ({_STRENGTH_VI[c['strength']]}, {c['share_pct']:.0f}% đóng góp, "
                     f"{_DIRECTION_VI.get(c.get('direction'), '')}): {ev}")
    if obj.get("explanation_drift", {}).get("detected"):
        names = ", ".join(x["concept"] for x in obj["explanation_drift"]["concepts_against_theory"])
        lines.append(f"- Một số quan hệ mô hình học được đang ngược với lý thuyết ({names}): dấu hiệu thị trường "
                     "đổi chế độ.")
    u = obj.get("uncertainty", 1.0)
    label = "thấp" if u >= 0.6 else "trung bình" if u >= 0.3 else "khá"
    ci = p.get("confidence_interval_95")
    ci_text = f", khoảng 95%: {ci[0] * 100:+.2f}% đến {ci[1] * 100:+.2f}%" if ci else ""
    lines += ["", f"**Độ tin cậy:** {label} (uncertainty = {u}{ci_text}). Lợi suất vàng theo ngày rất nhiễu.",
              "", f"⚠️ *{obj.get('disclaimer', '')}*"]
    return "\n".join(lines)


# ─────────────────────────────────────────── Claude ──

def llm_enabled() -> bool:
    """Có cấu hình gọi Claude không (key qua biến môi trường)."""
    return bool(os.getenv("ANTHROPIC_API_KEY", "").strip() or os.getenv("ANTHROPIC_AUTH_TOKEN", "").strip())


def call_claude(payload: dict, client: Any = None) -> str | None:
    """Gửi bản rút gọn cho Claude; trả văn bản, hoặc None khi không gọi được (caller dùng template)."""
    try:
        import anthropic
    except ImportError:
        logger.warning("Chưa cài gói anthropic: dùng template")
        return None
    client = client or anthropic.Anthropic(timeout=60.0, max_retries=2)
    try:
        response = client.beta.messages.create(
            model=os.getenv("LLM_MODEL", DEFAULT_MODEL),
            max_tokens=4000,
            system=SYSTEM_PROMPT,
            messages=[{"role": "user", "content": USER_TEMPLATE.format(
                payload=json.dumps(payload, indent=2, ensure_ascii=False, default=str))}],
            betas=[FALLBACK_BETA],
            extra_body={"fallbacks": "default",
                        "output_config": {"effort": os.getenv("LLM_EFFORT", "low")}},
        )
    except anthropic.APIConnectionError as e:
        logger.warning("Không kết nối được Claude: %s", e)
        return None
    except anthropic.RateLimitError as e:
        logger.warning("Claude giới hạn tốc độ: %s", e)
        return None
    except anthropic.APIStatusError as e:
        logger.warning("Claude trả lỗi %s: %s", e.status_code, e)
        return None
    if response.stop_reason == "refusal":
        logger.warning("Claude từ chối trả lời: dùng template")
        return None
    text = "".join(b.text for b in response.content if b.type == "text").strip()
    return text or None


def explain_in_words(obj: dict, use_llm: bool = True, client: Any = None) -> dict:
    """Explanation Object → ``{natural_language, llm_used, validation}``.

    Dùng Claude khi có key và ``use_llm``; câu trả lời có số không có trong dữ liệu thì bỏ, trả template.
    """
    payload = llm_payload(obj)
    text, used, validation = None, False, None
    if use_llm and (client is not None or llm_enabled()):
        text = call_claude(payload, client=client)
        if text:
            validation = validate_output(text, payload)
            if validation["ungrounded_numbers"]:
                logger.warning("Câu trả lời của Claude có số không có trong dữ liệu %s: dùng template",
                               validation["ungrounded_numbers"])
                text = None
            else:
                used = True
    if text is None:
        text = template_explanation(obj)
    return {"natural_language": text, "llm_used": used, "validation": validation}

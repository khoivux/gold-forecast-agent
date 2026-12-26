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
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

DEFAULT_MODEL = "claude-opus-5-5"
DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"
FALLBACK_BETA = "server-side-fallback-2026-07-01"

CONCEPT_VI: dict[str, str] = {
    "Market Momentum": "Động lượng giá vàng",
    "Precious Metals": "Nhóm kim loại quý",
    "Real Yield Pressure": "Áp lực lợi suất thực",
    "Monetary Policy": "Chính sách tiền tệ (Fed)",
    "USD Strength": "Sức mạnh đồng USD",
    "Inflation Pressure": "Áp lực lạm phát",
    "Risk Sentiment": "Tâm lý rủi ro thị trường",
    "Geopolitical Risk": "Rủi ro địa chính trị",
    "Investment Demand": "Dòng tiền đầu tư vàng (ETF)",
    "Speculative Positioning": "Vị thế đầu cơ",
}


def concept_vi(name: str) -> str:
    """Tên tiếng Việt thân thiện của một concept thị trường."""
    return CONCEPT_VI.get(name, name)


def localize_concepts(text: str) -> str:
    """Thay mọi tên concept tiếng Anh còn sót trong văn bản thành tiếng Việt."""
    out = text
    for en, vi in CONCEPT_VI.items():
        out = out.replace(en, vi)
    return out


SYSTEM_PROMPT = """Bạn là chuyên gia phân tích thị trường vàng, viết lời giải thích thật đơn giản, dễ hiểu cho người dùng phổ thông.
Dựa HOÀN TOÀN vào Explanation Object (JSON) được gửi kèm, viết một bản giải thích ngắn gọn (tối đa 140 từ).

Quy tắc NGHIÊM NGẶT:
1. DÙNG TIẾNG VIỆT 100% cho tên các bối cảnh thị trường (dùng trường `name_vi` trong JSON, ví dụ "Động lượng giá vàng", "Tâm lý rủi ro thị trường"...; TUYỆT ĐỐI KHÔNG để tên tiếng Anh như Market Momentum, Risk Sentiment, USD Strength...).
2. BỎ BỚT CÁC CON SỐ để người đọc không bị rối:
   - KHÔNG nêu mã mô hình kỹ thuật (như sgd_p3), KHÔNG nêu % tỷ trọng đóng góp (share_pct), KHÔNG nêu độ bất định (uncertainty) hay khoảng tin cậy 95%.
   - Ở phần bối cảnh thị trường, ưu tiên diễn đạt xu hướng bằng lời tự nhiên (tăng/giảm, cao/thấp, hỗ trợ hay gây áp lực lên giá vàng) thay vì liệt kê hàng loạt số phần trăm lẻ của từng chỉ báo. Nếu nêu mức dự báo tổng thì chỉ dùng đúng con số có trong JSON.
3. KHÔNG tự bịa thêm sự kiện, tin tức hay nguyên nhân ngoài JSON. KHÔNG đưa lời khuyên đầu tư (mua, bán, nắm giữ).
4. Phân biệt "tín hiệu mô hình ghi nhận" với "nguyên nhân thật"; chỉ trình bày 2–3 bối cảnh nổi bật nhất (strength "strong" hoặc "moderate").
5. Nếu explanation_drift.detected là true, chỉ ghi gọn 1 câu rằng phản ứng gần đây của thị trường với một số yếu tố đang khác với quy luật thông thường.
6. Viết tiếng Việt mạch lạc theo đúng khung:
**Dự đoán:** ...
**Bối cảnh thị trường:** ...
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
            "name": c["name"], "name_vi": concept_vi(c["name"]),
            "description": c.get("description", ""), "strength": c["strength"],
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

_STRENGTH_VI = {"strong": "tác động mạnh", "moderate": "tác động vừa phải", "weak": "tác động nhẹ"}
_DIRECTION_VI = {"bullish": "hỗ trợ giá vàng", "bearish": "gây áp lực lên giá vàng", "neutral": "trung tính"}


def _simplify_evidence(ev: str) -> str:
    """Rút gọn câu bằng chứng sang nhận định định tính, lược bớt con số chi tiết cho dễ đọc."""
    s = ev.strip()
    if s.startswith("Biến động vàng"):
        return "Biến động giá vàng gần đây ở mức cao" if "cao" in s else "Biến động giá vàng gần đây ở mức thấp"
    if s.startswith("Thị trường chờ Fed"):
        return "Thị trường nghiêng về khả năng Fed tăng lãi suất" if "tăng" in s else "Thị trường nghiêng về khả năng Fed hạ lãi suất"
    if s.startswith("Kỳ vọng nghiêng về"):
        return "Kỳ vọng lãi suất tăng trong tuần" if "tăng" in s else "Kỳ vọng lãi suất giảm trong tuần"
    if s.startswith("Rủi ro địa chính trị"):
        return "Rủi ro địa chính trị cao hơn mức bình thường" if "cao" in s else "Rủi ro địa chính trị thấp hơn mức bình thường"
    if s.startswith("Căng thẳng đang leo thang"):
        return "Căng thẳng địa chính trị đang leo thang"
    if s.startswith("Sự kiện đã xảy ra"):
        return "Căng thẳng địa chính trị tạm lắng dịu"
    if s.startswith("Quỹ GLD"):
        return "Quỹ vàng ETF hút thêm dòng tiền trong tuần" if "hút" in s else "Quỹ vàng ETF bị rút vốn trong tuần"
    if s.startswith("Đầu cơ ròng"):
        return "Giới đầu cơ duy trì vị thế mua ròng" if "mua" in s else "Giới đầu cơ đang giữ vị thế bán ròng"
    if s.startswith("Đầu cơ tăng cược") or s.startswith("Đầu cơ giảm cược"):
        return "Giới đầu cơ gia tăng vị thế trong tháng" if "tăng" in s else "Giới đầu cơ thu hẹp vị thế trong tháng"

    s = (s.replace("S&P 500", "Chứng khoán Mỹ")
          .replace("DXY", "Đồng USD")
          .replace("Dầu WTI", "Giá dầu")
          .replace("Lợi suất thực 10Y", "Lợi suất thực trái phiếu Mỹ")
          .replace("Lợi suất 2 năm", "Lợi suất trái phiếu ngắn hạn")
          .replace("Kỳ vọng lạm phát 10Y", "Kỳ vọng lạm phát")
          .replace("trong 1 tuần", "trong tuần")
          .replace("trong 2 phiên", "trong ngắn hạn"))
    s = re.sub(r"\s+[-+]?\d+(?:[.,]\d+)?\s*(?:%|điểm %)", "", s)
    s = re.sub(r"\s*:\s*[-+]?\d+(?:[.,]\d+)?%?/ngày", "", s)
    s = re.sub(r"\s*\([^)]*\)", "", s)
    s = re.sub(r"phiên gần nhất$", "trong phiên gần nhất", s).replace("trong trong", "trong")
    return re.sub(r"\s{2,}", " ", s).strip()


def template_explanation(obj: dict) -> str:
    """Giải thích bằng template tiếng Việt đơn giản, lược bớt con số kỹ thuật cho người dùng phổ thông."""
    p = obj["prediction"]
    ret = p.get("expected_return")
    if ret is None:
        ret = p.get("log_return", 0.0)
    pct = abs(float(ret)) * 100
    trend = {"bullish": "tăng", "bearish": "giảm"}.get(p["direction"], "đi ngang")
    trend_label = f"{trend} nhẹ" if (pct < 0.25 and trend != "đi ngang") else trend
    lines = [
        f"**Dự đoán:** Mô hình dự báo giá vàng có xu hướng **{trend_label}** (khoảng {pct:.2f}%) trong phiên giao dịch tới.",
        "",
        "**Bối cảnh thị trường:**",
    ]
    shown = [c for c in obj["contexts"] if c["strength"] != "weak"] or obj["contexts"][:2]
    for i, c in enumerate(shown, 1):
        ev = "; ".join(_simplify_evidence(e) for e in c.get("evidence", [])[:3])
        vi_name = concept_vi(c["name"])
        lines.append(
            f"{i}. **{vi_name}** ({_STRENGTH_VI[c['strength']]}, "
            f"{_DIRECTION_VI.get(c.get('direction'), '')}): {ev}."
        )
    if obj.get("explanation_drift", {}).get("detected"):
        lines.append(
            "- *Lưu ý:* Phản ứng của giá vàng với một số yếu tố gần đây đang khác với quy luật thông thường "
            "(dấu hiệu thị trường chuyển trạng thái)."
        )
    lines += ["", f"⚠️ *{obj.get('disclaimer', '')}*"]
    return "\n".join(lines)


# ─────────────────────────────────────────── Claude & Gemini ──

def _read_m1_env(key: str) -> str:
    """Đọc biến từ data-pipeline/.env nếu chạy trực tiếp ocl-xai mà chưa nạp env."""
    if "PYTEST_CURRENT_TEST" in os.environ:
        return ""
    env_file = Path(__file__).resolve().parents[3] / "data-pipeline" / ".env"
    if not env_file.exists():
        return ""
    for line in env_file.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        if k.strip() == key:
            return v.strip()
    return ""


def _gemini_key() -> str:
    return os.getenv("GEMINI_API_KEY", "").strip() or _read_m1_env("GEMINI_API_KEY")


def llm_enabled() -> bool:
    """Có cấu hình gọi Claude hoặc Gemini không."""
    return bool(
        os.getenv("ANTHROPIC_API_KEY", "").strip()
        or os.getenv("ANTHROPIC_AUTH_TOKEN", "").strip()
        or _gemini_key()
    )


def call_gemini(payload: dict) -> str | None:
    """Fallback gọi Gemini REST API khi Claude không khả dụng."""
    api_key = _gemini_key()
    if not api_key:
        return None
    model = os.getenv("GEMINI_MODEL", "").strip() or _read_m1_env("GEMINI_MODEL") or DEFAULT_GEMINI_MODEL
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    body = json.dumps({
        "systemInstruction": {"parts": [{"text": SYSTEM_PROMPT}]},
        "contents": [{"role": "user", "parts": [{"text": USER_TEMPLATE.format(
            payload=json.dumps(payload, indent=2, ensure_ascii=False, default=str))}]}],
        "generationConfig": {"temperature": 0, "maxOutputTokens": 450},
    }).encode("utf-8")
    req = urllib.request.Request(
        url, data=body, method="POST",
        headers={"x-goog-api-key": api_key, "content-type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        candidates = data.get("candidates", [])
        parts = candidates[0].get("content", {}).get("parts", []) if candidates else []
        text = "".join(p.get("text", "") for p in parts).strip()
        return text or None
    except (urllib.error.URLError, TimeoutError, KeyError, ValueError) as e:
        logger.warning("Gemini lỗi, dùng template: %s", e)
        return None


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

    Dùng Claude (hoặc fallback Gemini) khi có key và ``use_llm``; câu trả lời có số không có trong dữ liệu thì bỏ, trả template.
    """
    payload = llm_payload(obj)
    text, used, validation = None, False, None
    if use_llm and (client is not None or llm_enabled()):
        if client is not None:
            text = call_claude(payload, client=client)
        else:
            has_claude = bool(os.getenv("ANTHROPIC_API_KEY", "").strip() or os.getenv("ANTHROPIC_AUTH_TOKEN", "").strip())
            text = (call_claude(payload) if has_claude else None) or call_gemini(payload)
            if text:
                text = localize_concepts(text)
        if text:
            validation = validate_output(text, payload)
            if validation["ungrounded_numbers"]:
                logger.warning("Câu trả lời của LLM có số không có trong dữ liệu %s: dùng template",
                               validation["ungrounded_numbers"])
                text = None
            else:
                used = True
    if text is None:
        text = template_explanation(obj)
    return {"natural_language": text, "llm_used": used, "validation": validation}

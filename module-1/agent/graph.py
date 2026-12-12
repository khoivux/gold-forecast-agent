"""Đồ thị LangGraph: intent_analyzer → gather (đa intent) → synthesizer.

Synthesizer: template luôn khả dụng; nếu có ANTHROPIC_API_KEY thì LLM diễn đạt lại và câu trả lời phải qua
guardrail (mọi số/tiêu đề phải có trong dữ liệu tool), không đạt thì dùng template.
"""
from __future__ import annotations

import functools
import json
import logging
import re

import yaml
from langgraph.graph import END, StateGraph

from agent import guardrails, llm, tools
from agent.prompts import SYSTEM_SYNTHESIZER_PROMPT
from agent.state import AgentState
from data_agent import config

logger = logging.getLogger(__name__)

_KEYWORDS = {
    "DRIFT": ("drift", "trôi", "mô hình", "model", "retrain", "huấn luyện lại", "ổn định", "thích nghi", "continual"),
    "EXPLAIN_PREDICTION": (
        "tại sao", "vì sao", "giải thích", "dự đoán", "dự báo", "why", "explain", "predict",
        "dxy", "lãi suất", "real yield", "gpr", "địa chính trị", "concept", "yếu tố",
        "tín hiệu", "tác động", "ảnh hưởng", "bất định", "uncertainty", "khoảng tin cậy",
        "xu hướng", "tăng", "giảm", "shap",
    ),
}

_DOMAIN_HINT_RE = re.compile(
    r"(vàng|gold|giá|dxy|lãi\s*suất|gpr|dự\s*báo|dự\s*đoán|xai|concept|drift|mô\s*hình|model|thị\s*trường|phiên|sp500|real\s*yield)",
    re.I,
)
_GREETING_RE = re.compile(
    r"^(xin\s*)?(chào(\s+bạn|\s+ad|\s+bot|\s+ai)?|hello|hi|hey|alo|cảm\s*ơn|thanks?|thank\s*you|tạm\s*biệt|bye)[\s!?.]*$",
    re.I,
)
_HELP_RE = re.compile(
    r"(bạn\s+là\s+ai|bạn\s+làm\s+được\s+gì|hỗ\s+trợ\s+gì|hỏi\s+được\s+gì|chức\s+năng|hướng\s+dẫn|help)",
    re.I,
)


_CONCEPT_ALIASES = {
    "Market Momentum": ("momentum", "đà giá", "biến động", "ret_1", "mom_2", "mom_5", "vol_20"),
    "Precious Metals": ("bạc", "silver", "kim loại quý", "gold_silver"),
    "Real Yield Pressure": ("lợi suất thực", "lãi suất thực", "real yield", "tips", "real_yield"),
    "Monetary Policy": ("fed", "chính sách tiền tệ", "lãi suất", "effr", "y2_diff", "fed_expect"),
    "USD Strength": ("dxy", "usd", "đô la", "đồng đô"),
    "Inflation Pressure": ("lạm phát", "breakeven", "dầu", "oil", "wti"),
    "Risk Sentiment": ("s&p", "sp500", "chứng khoán", "cổ phiếu", "risk-off", "rủi ro thị trường"),
    "Geopolitical Risk": ("gpr", "địa chính trị", "chiến tranh", "xung đột", "căng thẳng"),
    "Investment Demand": ("gld", "etf", "quỹ vàng", "dòng tiền"),
    "Speculative Positioning": ("cftc", "comex", "đầu cơ", "vị thế"),
}


@functools.lru_cache(maxsize=1)
def _load_concepts() -> dict:
    if not config.CONCEPTS_FILE.exists():
        return {}
    data = yaml.safe_load(config.CONCEPTS_FILE.read_text(encoding="utf-8")) or {}
    return data.get("concepts", {})


_SYSTEM_GLOSSARY = (
    {
        "keys": ("d1", "d2", "tín hiệu", "trạng thái mô hình", "drift", "trôi", "replay", "continual", "online"),
        "items": [
            {
                "name": "D1 feature (Dữ liệu đầu vào)",
                "description": "Theo dõi biến động bất thường của dữ liệu thị trường đầu vào so với lịch sử; mức warning chỉ là cảnh báo sớm biến động dữ liệu, chưa hẳn làm sai số dự báo tăng",
                "positive_direction": "monitoring",
            },
            {
                "name": "D2 concept (Quy luật dự báo)",
                "description": "Theo dõi độ ổn định quan hệ giữa các yếu tố và giá vàng dựa trên sai số dự báo; khi D2 báo drift, mô hình học tăng cường để thích nghi",
                "positive_direction": "monitoring",
            },
            {
                "name": "P3 online + continual (Replay)",
                "description": "Mô hình học liên tục qua từng phiên mới, luôn bật replay để giữ kiến thức lịch sử và chỉ tăng tốc học khi phát hiện drift",
                "positive_direction": "monitoring",
            },
        ],
    },
)


def _match_concept_guides(query: str) -> list[dict]:
    """Trích các concept liên quan từ concepts.yaml (và giải thích D1/D2/drift) để trả lời không cần LLM."""
    q = (query or "").lower()
    concepts = _load_concepts()
    matched: list[dict] = []
    for name, info in concepts.items():
        aliases = _CONCEPT_ALIASES.get(name, ()) + tuple(info.get("features", [])) + (name.lower(),)
        if any(a in q for a in aliases):
            matched.append({
                "name": name,
                "description": info.get("description", ""),
                "positive_direction": info.get("positive_direction", ""),
                "features": info.get("features", []),
            })
    for entry in _SYSTEM_GLOSSARY:
        if any(k in q for k in entry["keys"]):
            matched.extend(entry["items"])
    return matched


def _basic_reply(query: str) -> str | None:
    """Trả lời nhanh chào hỏi / hỏi chức năng cơ bản (không tốn tool hay LLM) nếu không kèm câu hỏi nghiệp vụ."""
    q = (query or "").strip()
    if _DOMAIN_HINT_RE.search(q):
        return None
    if _GREETING_RE.match(q):
        if re.search(r"cảm\s*ơn|thanks?|thank\s*you", q, re.I):
            return "Rất vui được hỗ trợ bạn! Nếu cần xem giá vàng, giải thích dự báo (XAI) hay kiểm tra drift mô hình, bạn cứ nhắn nhé."
        if re.search(r"tạm\s*biệt|bye", q, re.I):
            return "Tạm biệt bạn! Chúc bạn một ngày tốt lành."
        return (
            "Xin chào! Tôi là Trợ lý AI Phân tích Giá Vàng. Bạn có thể hỏi tôi về:\n"
            "- **Giá vàng & chỉ số thị trường** mới nhất (DXY, lãi suất thực, S&P 500, GPR)\n"
            "- **Giải thích dự báo (XAI)** và các yếu tố/concept tác động đến phiên tới\n"
            "- **Trạng thái mô hình & drift** (có đang thích nghi sau drift hay không)"
        )
    if _HELP_RE.search(q):
        return (
            "Tôi hỗ trợ tra cứu và giải thích dữ liệu của hệ thống dự báo giá vàng, gồm:\n"
            "- Dữ liệu giá vàng và các chỉ số vĩ mô mới nhất\n"
            "- Giải thích lý do dự báo tăng/giảm, độ bất định và khoảng tin cậy 95%\n"
            "- Trạng thái mô hình học online + continual và tín hiệu drift"
        )
    return None


def analyze_intent(state: AgentState) -> AgentState:
    """Một câu hỏi có thể chứa nhiều ý (vd. 'dự báo và tin tức'): trả về tất cả intent khớp."""
    q = state["user_query"].lower()
    intents = [name for name, kws in _KEYWORDS.items() if any(k in q for k in kws)]
    if not intents:
        intents = ["MARKET_DATA"]
    return {"intents": intents, "next_action": intents[0]}


def market_node(state: AgentState) -> AgentState:
    return {"market_snapshot": tools.get_latest_market_data()}


def xai_node(state: AgentState) -> AgentState:
    return {
        "market_snapshot": tools.get_latest_market_data(),
        "explanation_object": tools.get_xai_explanation(tools._latest_features_row()),
    }


def drift_node(state: AgentState) -> AgentState:
    return {"drift_metadata": tools.check_drift_status()}


_NODES = {"MARKET_DATA": market_node, "EXPLAIN_PREDICTION": xai_node, "DRIFT": drift_node}


def gather(state: AgentState) -> AgentState:
    """Chạy tool cho mọi intent; một tool lỗi không làm hỏng các tool khác (ghi vào errors)."""
    q = state.get("user_query", "")
    if guardrails.is_prompt_injection(q) or _basic_reply(q) is not None:
        return {"errors": []}
    out: dict = {}
    errors: list[str] = []
    for intent in state.get("intents", ["MARKET_DATA"]):
        try:
            out.update({k: v for k, v in _NODES[intent](state).items() if v is not None})
        except Exception as e:  # noqa: BLE001
            logger.exception("Tool cho intent %s lỗi", intent)
            errors.append(f"{intent}: {e!r}")
    if "market_snapshot" not in out:  # luôn kèm bối cảnh thị trường nếu có
        try:
            out["market_snapshot"] = tools.get_latest_market_data()
        except Exception as e:  # noqa: BLE001
            errors.append(f"MARKET_DATA: {e!r}")
    if guides := _match_concept_guides(q):
        out["concept_guides"] = guides
    return {**out, "errors": errors}


def template_response(state: AgentState) -> str:
    parts: list[str] = []
    if snap := state.get("market_snapshot"):
        parts.append(f"📊 Phiên {snap.get('date')}: Vàng đóng cửa {snap.get('gold_price')} USD/oz, "
                     f"log return {snap.get('ret_1')}, GPR so mức nền {snap.get('gpr_ratio_30')} lần.")
    if exp := state.get("explanation_object"):
        if exp.get("is_mock"):
            parts.append("⚠️ Dự báo/giải thích dưới đây là DỮ LIỆU MÔ PHỎNG (Module 2 chưa kết nối), không phải kết quả mô hình thật.")
        p = exp["prediction"]
        parts.append(f"🔮 Mô hình dự báo {p['direction']} ({p['expected_return']:+.2%}) cho {p['horizon']}.")
        for c in exp.get("contexts", []):
            parts.append(f"  • {c['name']} ({c['strength']}): {'; '.join(c.get('evidence', []))}")
    if d := state.get("drift_metadata"):
        if d.get("is_mock"):
            parts.append("⚠️ Trạng thái drift là DỮ LIỆU MÔ PHỎNG (Module 3 chưa kết nối).")
        parts.append(f"🛰️ Model: {d.get('champion_model')}, drift: {d.get('drift_detected')}")
    if guides := state.get("concept_guides"):
        parts.append("📘 Cơ chế & khái niệm liên quan:")
        for g in guides:
            pdir = g.get("positive_direction")
            if pdir == "monitoring":
                parts.append(f"  • {g['name']}: {g['description']}")
            else:
                impact = "tích cực cho vàng khi tăng" if pdir == "gold_bullish" else "bất lợi cho vàng khi tăng"
                parts.append(f"  • {g['name']} ({impact}): {g['description']}")
    if errs := state.get("errors"):
        parts.append(f"⚠️ Một số nguồn dữ liệu không khả dụng: {'; '.join(errs)}")
    parts.append(f"_{guardrails.DISCLAIMER}_")
    return "\n".join(parts)


def synthesize(state: AgentState) -> AgentState:
    q = state.get("user_query", "")
    if guardrails.is_prompt_injection(q):
        return {"llm_synthesized_response": guardrails.ensure_disclaimer(
            "Tôi chỉ hỗ trợ phân tích thị trường vàng, giải thích dự báo (XAI) và trạng thái mô hình dựa trên dữ liệu hệ thống."
        )}
    if (basic := _basic_reply(q)) is not None:
        return {"llm_synthesized_response": guardrails.ensure_disclaimer(basic)}
    base = template_response(state)
    if llm.llm_enabled():
        evidence = guardrails.evidence_of(state)
        clean_q = guardrails.sanitize_user_query(state["user_query"])
        user = (
            f"<user_question>\n{clean_q}\n</user_question>\n\n"
            f"DỮ LIỆU (JSON):\n{json.dumps(evidence, ensure_ascii=False, default=str)}"
        )
        text = llm.complete(SYSTEM_SYNTHESIZER_PROMPT, user)
        if text:
            ok, problems = guardrails.verify_grounded(text, state)
            if ok:
                return {"llm_synthesized_response": guardrails.ensure_disclaimer(text)}
            logger.warning("LLM bị guardrail chặn (%s) – dùng template", problems)
    return {"llm_synthesized_response": base}


def build_graph():
    g = StateGraph(AgentState)
    g.add_node("intent_analyzer", analyze_intent)
    g.add_node("gather", gather)
    g.add_node("synthesizer", synthesize)
    g.set_entry_point("intent_analyzer")
    g.add_edge("intent_analyzer", "gather")
    g.add_edge("gather", "synthesizer")
    g.add_edge("synthesizer", END)
    return g.compile()


agent_app = build_graph()


def ask(query: str) -> str:
    return agent_app.invoke({"user_query": query, "errors": []})["llm_synthesized_response"]


if __name__ == "__main__":
    print(ask("Tại sao dự đoán vàng tăng?"))

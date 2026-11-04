"""Đồ thị LangGraph: intent_analyzer → gather (đa intent) → synthesizer.

Synthesizer: template luôn khả dụng; nếu có ANTHROPIC_API_KEY thì LLM diễn đạt lại và câu trả lời phải qua
guardrail (mọi số/tiêu đề phải có trong dữ liệu tool), không đạt thì dùng template.
"""
from __future__ import annotations

import json
import logging

from langgraph.graph import END, StateGraph

from agent import guardrails, llm, tools
from agent.prompts import SYSTEM_SYNTHESIZER_PROMPT
from agent.state import AgentState

logger = logging.getLogger(__name__)

_KEYWORDS = {
    "DRIFT": ("drift", "trôi", "mô hình", "model", "retrain", "huấn luyện lại"),
    "EXPLAIN_PREDICTION": ("tại sao", "vì sao", "giải thích", "dự đoán", "dự báo", "why", "explain", "predict"),
    "NEWS": ("tin", "news", "địa chính trị", "bài báo", "headline"),
}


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
    snap = tools.get_latest_market_data()
    exp = tools.get_xai_explanation(tools._latest_features_row())
    top_concept = "geopolitics"
    if exp and exp.get("contexts"):
        top_concept = exp["contexts"][0].get("name", "geopolitics")  # tên concept của M2, KG tự ánh xạ
    return {
        "market_snapshot": snap,
        "explanation_object": exp,
        "evidence_news": tools.get_top_news(limit=3),
        "kg_evidence": tools.query_knowledge_graph(date=snap.get("date"), concept=top_concept),
    }


def news_node(state: AgentState) -> AgentState:
    snap = tools.get_latest_market_data()
    return {
        "evidence_news": tools.get_top_news(limit=5),
        "kg_evidence": tools.query_knowledge_graph(date=snap.get("date")),
    }


def drift_node(state: AgentState) -> AgentState:
    return {"drift_metadata": tools.check_drift_status()}


_NODES = {"MARKET_DATA": market_node, "EXPLAIN_PREDICTION": xai_node, "NEWS": news_node, "DRIFT": drift_node}


def gather(state: AgentState) -> AgentState:
    """Chạy tool cho mọi intent; một tool lỗi không làm hỏng các tool khác (ghi vào errors)."""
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
    return {**out, "errors": errors}


def template_response(state: AgentState) -> str:
    parts: list[str] = []
    if snap := state.get("market_snapshot"):
        parts.append(f"📊 Phiên {snap.get('date')}: Vàng đóng cửa {snap.get('gold_close')} USD/oz, "
                     f"biến động {snap.get('gold_return_24h')}, GPR chuẩn hóa {snap.get('geopolitical_risk_score')}.")
    if exp := state.get("explanation_object"):
        if exp.get("is_mock"):
            parts.append("⚠️ Dự báo/giải thích dưới đây là DỮ LIỆU MÔ PHỎNG (Module 2 chưa kết nối), không phải kết quả mô hình thật.")
        p = exp["prediction"]
        parts.append(f"🔮 Mô hình dự báo {p['direction']} ({p['expected_return']:+.2%}) cho {p['horizon']}.")
        for c in exp.get("contexts", []):
            parts.append(f"  • {c['name']} ({c['strength']}): {'; '.join(c.get('evidence', []))}")
    kg = state.get("kg_evidence") or {}
    if ev_list := kg.get("evidence_events"):
        parts.append("🧠 Chuỗi suy luận Đồ thị Tri thức (Knowledge Graph):")
        for ev in ev_list[:3]:
            ent_str = f" [Thực thể: {', '.join(ev['entities'])}]" if ev.get("entities") else ""
            parts.append(f"  • {ev['headline']}{ent_str}")
    elif news := state.get("evidence_news"):
        parts.append("📰 Bằng chứng tin tức:")
        parts += [f"  • {n['headline']} — {n.get('source')}" for n in news]
    if d := state.get("drift_metadata"):
        if d.get("is_mock"):
            parts.append("⚠️ Trạng thái drift là DỮ LIỆU MÔ PHỎNG (Module 3 chưa kết nối).")
        parts.append(f"🛰️ Model: {d.get('champion_model')}, drift: {d.get('drift_detected')}")
    if errs := state.get("errors"):
        parts.append(f"⚠️ Một số nguồn dữ liệu không khả dụng: {'; '.join(errs)}")
    parts.append(f"_{guardrails.DISCLAIMER}_")
    return "\n".join(parts)


def synthesize(state: AgentState) -> AgentState:
    base = template_response(state)
    if llm.llm_enabled():
        evidence = guardrails.evidence_of(state)
        user = f"Câu hỏi: {state['user_query']}\n\nDỮ LIỆU (JSON):\n{json.dumps(evidence, ensure_ascii=False, default=str)}"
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

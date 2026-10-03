"""Đồ thị LangGraph: intent → tool → synthesizer.

Synthesizer hiện dùng template (không cần LLM key). Có thể thay bằng LLM + SYSTEM_SYNTHESIZER_PROMPT.
"""
from __future__ import annotations

from langgraph.graph import END, StateGraph

from agent import tools
from agent.state import AgentState


def analyze_intent(state: AgentState) -> AgentState:
    q = state["user_query"].lower()
    if any(k in q for k in ("drift", "mô hình", "model", "retrain")):
        action = "DRIFT"
    elif any(k in q for k in ("tại sao", "vì sao", "giải thích", "dự đoán", "dự báo", "why")):
        action = "EXPLAIN_PREDICTION"
    elif any(k in q for k in ("tin", "news", "địa chính trị")):
        action = "NEWS"
    else:
        action = "MARKET_DATA"
    return {"next_action": action}


def market_node(state: AgentState) -> AgentState:
    return {"market_snapshot": tools.get_latest_market_data()}


def xai_node(state: AgentState) -> AgentState:
    return {"market_snapshot": tools.get_latest_market_data(),
            "explanation_object": tools.get_xai_explanation(),
            "evidence_news": tools.get_top_news(limit=3)}


def news_node(state: AgentState) -> AgentState:
    return {"evidence_news": tools.get_top_news(limit=5)}


def drift_node(state: AgentState) -> AgentState:
    return {"drift_metadata": tools.check_drift_status()}


def synthesize(state: AgentState) -> AgentState:
    parts: list[str] = []
    if snap := state.get("market_snapshot"):
        parts.append(f"📊 Phiên {snap.get('date')}: Vàng đóng cửa {snap.get('gold_close')} USD/oz, "
                     f"biến động {snap.get('gold_return_24h')}, GPR chuẩn hóa {snap.get('geopolitical_risk_score')}.")
    if exp := state.get("explanation_object"):
        p = exp["prediction"]
        parts.append(f"🔮 Mô hình dự báo {p['direction']} ({p['expected_return']:+.2%}) cho {p['horizon']}.")
        for c in exp.get("contexts", []):
            parts.append(f"  • {c['name']} ({c['strength']}): {'; '.join(c.get('evidence', []))}")
    if news := state.get("evidence_news"):
        parts.append("📰 Bằng chứng tin tức:")
        parts += [f"  • {n['headline']} — {n.get('source')}" for n in news]
    if d := state.get("drift_metadata"):
        parts.append(f"🛰️ Model: {d.get('champion_model')}, drift: {d.get('drift_detected')}")
    parts.append("_Thông tin mang tính giải thích, không phải lời khuyên đầu tư._")
    return {"llm_synthesized_response": "\n".join(parts)}


def build_graph():
    g = StateGraph(AgentState)
    g.add_node("intent_analyzer", analyze_intent)
    g.add_node("market_fetcher", market_node)
    g.add_node("xai_fetcher", xai_node)
    g.add_node("news_fetcher", news_node)
    g.add_node("drift_fetcher", drift_node)
    g.add_node("synthesizer", synthesize)
    g.set_entry_point("intent_analyzer")
    g.add_conditional_edges("intent_analyzer", lambda s: s["next_action"], {
        "MARKET_DATA": "market_fetcher", "EXPLAIN_PREDICTION": "xai_fetcher",
        "NEWS": "news_fetcher", "DRIFT": "drift_fetcher"})
    for n in ("market_fetcher", "xai_fetcher", "news_fetcher", "drift_fetcher"):
        g.add_edge(n, "synthesizer")
    g.add_edge("synthesizer", END)
    return g.compile()


agent_app = build_graph()


def ask(query: str) -> str:
    return agent_app.invoke({"user_query": query, "errors": []})["llm_synthesized_response"]


if __name__ == "__main__":
    print(ask("Tại sao dự đoán vàng tăng?"))

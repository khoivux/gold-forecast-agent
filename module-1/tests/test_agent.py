"""Test Agent: đa intent, cô lập lỗi tool, guardrail chống ảo giác, LLM có fallback."""
from __future__ import annotations


from agent import graph, guardrails, llm

STATE = {
    "user_query": "Tại sao dự đoán vàng tăng?",
    "market_snapshot": {"date": "2026-10-23", "gold_close": 4012.5, "gold_return_24h": -0.01293},
    "explanation_object": {"prediction": {"direction": "bullish", "expected_return": 0.0045, "horizon": "24h"},
                           "contexts": [{"name": "USD Weakness", "strength": "moderate", "evidence": ["DXY giảm"]}]},
    "evidence_news": [{"headline": "Fed signals patience on rate cuts as inflation cools", "risk_score": 0.2}],
}


def test_multi_intent_detected():
    out = graph.analyze_intent({"user_query": "Dự báo vàng và tin tức địa chính trị, model có drift không?"})
    assert set(out["intents"]) == {"DRIFT", "EXPLAIN_PREDICTION", "NEWS"}
    assert graph.analyze_intent({"user_query": "giá vàng hôm nay"})["intents"] == ["MARKET_DATA"]


def test_gather_isolates_tool_failures(monkeypatch):
    def boom(_state):
        raise RuntimeError("M3 down")
    monkeypatch.setitem(graph._NODES, "DRIFT", boom)
    monkeypatch.setitem(graph._NODES, "NEWS", lambda s: {"evidence_news": [{"headline": "x"}]})
    monkeypatch.setattr(graph.tools, "get_latest_market_data", lambda: {"date": "2026-10-23"})
    out = graph.gather({"intents": ["DRIFT", "NEWS"]})
    assert out["evidence_news"] == [{"headline": "x"}]
    assert any("DRIFT" in e for e in out["errors"])


def test_guardrail_accepts_grounded_text():
    text = ('Vàng đóng cửa 4012.5 USD/oz (-1.29%). Mô hình dự báo +0.45% trong 24h. '
            'Tin: "Fed signals patience on rate cuts as inflation cools".')
    ok, problems = guardrails.verify_grounded(text, STATE)
    assert ok, problems


def test_guardrail_blocks_invented_number_and_headline():
    ok, problems = guardrails.verify_grounded("Vàng sẽ lên 4500 USD/oz, theo bài \"Gold hits record on war fears today\".", STATE)
    assert not ok
    assert any("4500" in p for p in problems) and any("trích dẫn" in p for p in problems)


def _enable_llm(monkeypatch, reply):
    monkeypatch.setattr(llm, "llm_enabled", lambda: True)
    monkeypatch.setattr(llm, "complete", lambda *a, **k: reply)


def test_synthesize_uses_grounded_llm_text(monkeypatch):
    _enable_llm(monkeypatch, "Vàng đóng cửa 4012.5 USD/oz, mô hình dự báo +0.45% (bullish).")
    out = graph.synthesize(STATE)["llm_synthesized_response"]
    assert out.startswith("Vàng đóng cửa 4012.5") and "không phải lời khuyên" in out  # tự thêm miễn trừ


def test_synthesize_falls_back_to_template_when_llm_hallucinates(monkeypatch):
    _enable_llm(monkeypatch, "Vàng sẽ đạt 5200 USD/oz vào tuần sau.")
    out = graph.synthesize(STATE)["llm_synthesized_response"]
    assert "5200" not in out and "4012.5" in out


def test_template_flags_mock_data():
    st = {**STATE, "explanation_object": {**STATE["explanation_object"], "is_mock": True}}
    assert "MÔ PHỎNG" in graph.template_response(st)


def test_llm_disabled_without_key(monkeypatch):
    monkeypatch.setattr(llm.config, "LLM_API_KEY", "")
    assert llm.complete("s", "u") is None

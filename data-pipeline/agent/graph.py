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

_TYPO_MAP = {
    "ditft": "drift",
    "drfit": "drift",
    "driff": "drift",
    "dift": "drift",
    "drif": "drift",
    "shpa": "shap",
    "xiai": "xai",
}

_DEFINITION_RE = re.compile(
    r"(là\s+gì|nghĩa\s+là\s+gì|có\s+nghĩa\s+là|khái\s+niệm|giải\s+thích\s+(từ|thuật\s+ngữ|khái\s+niệm)|hiểu\s+(thế\s+nào|sao)\s+về|what\s+is\b)",
    re.I,
)


def _normalize_query(query: str) -> str:
    q = (query or "").lower()
    for wrong, right in _TYPO_MAP.items():
        q = re.sub(rf"\b{re.escape(wrong)}\b", right, q)
    return q


def _is_definition_query(query: str) -> bool:
    return bool(_DEFINITION_RE.search(_normalize_query(query)))


_DOMAIN_HINT_RE = re.compile(
    r"(vàng|gold|giá|dxy|lãi\s*suất|gpr|dự\s*báo|dự\s*đoán|xai|shap|concept|drift|ditft|drfit|replay|online|continual|mô\s*hình|model|thị\s*trường|phiên|sp500|real\s*yield|lợi\s*suất|bất\s*định|cftc|etf|gld)",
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


_CONCEPT_VI = {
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


def _localize_concepts(text: str) -> str:
    out = text
    for en, vi in _CONCEPT_VI.items():
        out = out.replace(en, vi)
    return out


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
        "keys": ("drift", "trôi", "concept drift", "đổi chế độ"),
        "items": [
            {
                "name": "Drift (Trôi khái niệm / Thay đổi quy luật thị trường)",
                "description": (
                    "Là hiện tượng mối quan hệ giữa các yếu tố thị trường và giá vàng thay đổi theo thời gian "
                    "(ví dụ khi có cú sốc lãi suất, lạm phát hay địa chính trị, quy luật cũ không còn đúng như trước). "
                    "Khi phát hiện drift, hệ thống sẽ tự tăng tốc học trên dữ liệu mới để thích nghi với bối cảnh thị trường hiện tại."
                ),
                "positive_direction": "monitoring",
            },
        ],
    },
    {
        "keys": ("d1", "d2"),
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
        ],
    },
    {
        "keys": ("xai", "explainable", "trí tuệ nhân tạo có thể giải thích"),
        "items": [
            {
                "name": "XAI (Trí tuệ nhân tạo có thể giải thích)",
                "description": (
                    "Là nhóm kỹ thuật giúp làm rõ lý do vì sao mô hình AI đưa ra một dự báo cụ thể thay vì hoạt động như 'hộp đen'. "
                    "Trong hệ thống này, XAI chỉ ra nhóm yếu tố thị trường nào đang kéo dự báo giá vàng lên hay xuống và mức đóng góp tương ứng."
                ),
                "positive_direction": "monitoring",
            },
        ],
    },
    {
        "keys": ("shap", "shapley"),
        "items": [
            {
                "name": "SHAP (Giá trị Shapley)",
                "description": (
                    "Là phương pháp phân bổ mức đóng góp công bằng của từng yếu tố đầu vào (như USD, lãi suất thực, chứng khoán, địa chính trị...) "
                    "vào kết quả dự báo. Giá trị SHAP dương nghĩa là yếu tố đó đang đẩy dự báo tăng, còn âm là đang kéo dự báo giảm."
                ),
                "positive_direction": "monitoring",
            },
        ],
    },
    {
        "keys": ("concept", "context engine", "khái niệm thị trường"),
        "items": [
            {
                "name": "Concept thị trường & Context Engine",
                "description": (
                    "Hệ thống gom 21 chỉ báo kỹ thuật và vĩ mô thành 10 nhóm khái niệm thị trường dễ hiểu "
                    "(như Sức mạnh USD, Lãi suất thực, Tâm lý rủi ro, Rủi ro địa chính trị, Vị thế đầu cơ...) "
                    "nhờ bộ Context Engine để người dùng nắm nhanh nguyên nhân chính của dự báo."
                ),
                "positive_direction": "monitoring",
            },
        ],
    },
    {
        "keys": ("online learning", "học trực tuyến", "online"),
        "items": [
            {
                "name": "Học trực tuyến (Online Learning)",
                "description": (
                    "Là cơ chế mô hình tự cập nhật kiến thức ngay sau mỗi phiên giao dịch mới (dự báo trước, nhận giá đóng cửa thật rồi học thêm), "
                    "thay vì đóng băng sau một lần huấn luyện."
                ),
                "positive_direction": "monitoring",
            },
        ],
    },
    {
        "keys": ("continual", "học liên tục", "replay", "quên nghiêm trọng", "catastrophic forgetting", "p3"),
        "items": [
            {
                "name": "Học liên tục (Continual Learning) & Replay",
                "description": (
                    "Giúp mô hình vừa thích nghi với biến động mới vừa hạn chế quên các quy luật lịch sử hữu ích. "
                    "Cơ chế Replay lưu lại một số mẫu lịch sử đại diện để mô hình ôn tập xen kẽ khi cập nhật phiên mới, "
                    "và chỉ tăng tốc học khi phát hiện thị trường đổi chế độ (drift)."
                ),
                "positive_direction": "monitoring",
            },
        ],
    },
    {
        "keys": ("log return", "lợi suất", "bất định", "uncertainty", "khoảng tin cậy", "khoảng 95"),
        "items": [
            {
                "name": "Lợi suất log (Log Return) & Độ bất định",
                "description": (
                    "Log return đo mức tăng/giảm tương đối của giá vàng giữa hai phiên liên tiếp. "
                    "Độ bất định và khoảng tin cậy 95% cho biết biên độ dao động có thể xảy ra — biến động giá vàng theo ngày rất nhiễu nên độ bất định thường cao."
                ),
                "positive_direction": "monitoring",
            },
        ],
    },
    {
        "keys": ("ngược lý thuyết", "trái lý thuyết", "explanation drift"),
        "items": [
            {
                "name": "Cảnh báo ngược lý thuyết (Explanation Drift)",
                "description": (
                    "Xuất hiện khi chiều tác động ngắn hạn mà mô hình học được từ dữ liệu gần đây khác với quy luật kinh tế dài hạn "
                    "(ví dụ chứng khoán giảm mạnh trong tuần kích hoạt dòng tiền trú ẩn sang vàng trong 1 phiên). Đây là dấu hiệu nhắc người dùng thận trọng khi tham khảo."
                ),
                "positive_direction": "monitoring",
            },
        ],
    },
)


def _match_concept_guides(query: str) -> list[dict]:
    """Trích các concept liên quan từ concepts.yaml và thuật ngữ hệ thống để giải thích không cần LLM."""
    q = _normalize_query(query)
    concepts = _load_concepts()
    matched: list[dict] = []
    seen: set[str] = set()
    for name, info in concepts.items():
        aliases = _CONCEPT_ALIASES.get(name, ()) + tuple(info.get("features", [])) + (name.lower(),)
        if any(a in q for a in aliases):
            if name not in seen:
                seen.add(name)
                matched.append({
                    "name": name,
                    "description": info.get("description", ""),
                    "positive_direction": info.get("positive_direction", ""),
                    "features": info.get("features", []),
                })
    for entry in _SYSTEM_GLOSSARY:
        if any(k in q for k in entry["keys"]):
            for item in entry["items"]:
                if item["name"] not in seen:
                    seen.add(item["name"])
                    matched.append(item)
    return matched


def _basic_reply(query: str) -> str | None:
    """Trả lời nhanh chào hỏi / hỏi chức năng cơ bản (không tốn tool hay LLM) nếu không kèm câu hỏi nghiệp vụ."""
    q = (query or "").strip()
    if _DOMAIN_HINT_RE.search(q):
        return None
    if _GREETING_RE.match(q):
        if re.search(r"cảm\s*ơn|thanks?|thank\s*you", q, re.I):
            return "Rất vui được hỗ trợ bạn! Nếu cần xem giá vàng hoặc giải thích dự báo, bạn cứ nhắn nhé."
        if re.search(r"tạm\s*biệt|bye", q, re.I):
            return "Tạm biệt bạn! Chúc bạn một ngày tốt lành."
        return (
            "Xin chào! Tôi là Trợ lý AI Phân tích Giá Vàng. Bạn có thể hỏi tôi về:\n"
            "- **Giá vàng** và biến động thị trường mới nhất\n"
            "- **Giải thích dự báo** (vì sao dự báo tăng/giảm và yếu tố nào tác động mạnh nhất)\n"
            "- **Giải thích các khái niệm** liên quan đến hệ thống và thị trường vàng"
        )
    if _HELP_RE.search(q):
        return (
            "Tôi hỗ trợ tra cứu và giải thích thông tin dự báo giá vàng, gồm:\n"
            "- Giá vàng và các chỉ số thị trường mới nhất\n"
            "- Giải thích lý do dự báo tăng/giảm và mức độ tin cậy\n"
            "- Giải thích các thuật ngữ, khái niệm dùng trên trang web"
        )
    return None


def analyze_intent(state: AgentState) -> AgentState:
    """Một câu hỏi có thể chứa nhiều ý (vd. 'dự báo và tin tức'): trả về tất cả intent khớp."""
    q = _normalize_query(state["user_query"])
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


def _format_market_line(snap: dict) -> str:
    date = snap.get("date")
    price = snap.get("gold_price")
    price_str = f"{float(price):.2f}" if isinstance(price, (int, float)) else str(price)
    line = f"📊 Phiên gần nhất ({date}): Giá vàng đóng cửa ở mức **{price_str} USD/oz**"
    ret = snap.get("ret_1")
    if isinstance(ret, (int, float)):
        pct = ret * 100.0
        if pct > 0:
            line += f" (tăng +{pct:.2f}% so với phiên trước)."
        elif pct < 0:
            line += f" (giảm {pct:.2f}% so với phiên trước)."
        else:
            line += " (đi ngang so với phiên trước)."
    else:
        line += "."
    return line


_DIR_VI = {"bullish": "tăng", "bearish": "giảm", "neutral": "đi ngang"}
_STRENGTH_VI = {"strong": "tác động mạnh", "moderate": "tác động vừa", "weak": "tác động nhẹ"}


def template_response(state: AgentState) -> str:
    q = state.get("user_query", "")
    guides = state.get("concept_guides") or []
    is_def = _is_definition_query(q) and bool(guides)
    parts: list[str] = []

    if is_def:
        parts.append("📘 Giải thích khái niệm:")
        for g in guides:
            pdir = g.get("positive_direction")
            gname = f"{_CONCEPT_VI[g['name']]} ({g['name']})" if g["name"] in _CONCEPT_VI else g["name"]
            if pdir == "monitoring":
                parts.append(f"  • **{gname}**: {g['description']}")
            else:
                impact = "tích cực cho vàng khi tăng" if pdir == "gold_bullish" else "bất lợi cho vàng khi tăng"
                parts.append(f"  • **{gname}** ({impact}): {g['description']}")
        if d := state.get("drift_metadata"):
            status = "đang phát hiện drift" if d.get("drift_detected") else "hiện chưa phát hiện drift"
            parts.append(f"🛰️ Trạng thái hiện tại: mô hình SGD + Online Continual Learning {status}.")
        parts.append(f"_{guardrails.DISCLAIMER}_")
        return "\n".join(parts)

    if snap := state.get("market_snapshot"):
        parts.append(_format_market_line(snap))
    if exp := state.get("explanation_object"):
        if exp.get("is_mock"):
            parts.append("⚠️ Dự báo/giải thích dưới đây là DỮ LIỆU MÔ PHỎNG (Module 2 chưa kết nối), không phải kết quả mô hình thật.")
        p = exp["prediction"]
        dir_vi = _DIR_VI.get(p.get("direction", ""), p.get("direction", ""))
        parts.append(f"🔮 Dự báo phiên tới: giá vàng có xu hướng **{dir_vi}** ({p['expected_return']:+.2%}) trong {p['horizon']}.")
        contexts = exp.get("contexts", [])
        shown = [c for c in contexts if c.get("strength") != "weak"] or contexts[:3]
        for c in shown:
            st_vi = _STRENGTH_VI.get(c.get("strength", ""), c.get("strength", ""))
            vi_name = _CONCEPT_VI.get(c.get("name", ""), c.get("name", ""))
            parts.append(f"  • **{vi_name}** ({st_vi}): {'; '.join(c.get('evidence', []))}")
    if d := state.get("drift_metadata"):
        if d.get("is_mock"):
            parts.append("⚠️ Trạng thái drift là DỮ LIỆU MÔ PHỎNG (Module 3 chưa kết nối).")
        status = "đang phát hiện thay đổi quy luật (drift) và tự thích nghi" if d.get("drift_detected") else "ổn định, chưa phát hiện thay đổi quy luật (drift)"
        parts.append(f"🛰️ Trạng thái mô hình (SGD + Online Continual Learning): {status}.")
    if guides:
        parts.append("📘 Khái niệm liên quan:")
        for g in guides:
            pdir = g.get("positive_direction")
            gname = f"{_CONCEPT_VI[g['name']]} ({g['name']})" if g["name"] in _CONCEPT_VI else g["name"]
            if pdir == "monitoring":
                parts.append(f"  • **{gname}**: {g['description']}")
            else:
                impact = "tích cực cho vàng khi tăng" if pdir == "gold_bullish" else "bất lợi cho vàng khi tăng"
                parts.append(f"  • **{gname}** ({impact}): {g['description']}")
    if errs := state.get("errors"):
        parts.append(f"⚠️ Một số nguồn dữ liệu không khả dụng: {'; '.join(errs)}")
    parts.append(f"_{guardrails.DISCLAIMER}_")
    return "\n".join(parts)


def synthesize(state: AgentState) -> AgentState:
    q = state.get("user_query", "")
    if guardrails.is_prompt_injection(q):
        return {"llm_synthesized_response": guardrails.ensure_disclaimer(
            "⛔ Yêu cầu bị từ chối vì lý do bảo mật (không cung cấp khóa API hoặc chỉ dẫn nội bộ). "
            "Tôi chỉ hỗ trợ phân tích thị trường vàng và giải thích dự báo dựa trên dữ liệu hệ thống."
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
            text = _localize_concepts(text)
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

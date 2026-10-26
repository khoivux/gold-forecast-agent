"""Knowledge Graph Query: Công cụ truy vấn ngữ nghĩa, trích xuất đường đi nhân quả phục vụ XAI & Agent."""
from __future__ import annotations

from typing import Any

from knowledge_graph.graph_store import GraphStore
from knowledge_graph.schema import NodeLabel, RelationType, SubGraph


# Tên concept phía M2 (concepts.yaml) / từ khoá tự do -> concept id trong KG.
CONCEPT_ALIASES: dict[str, str] = {
    "usd weakness": "concept:usd_strength", "usd strength": "concept:usd_strength",
    "usd": "concept:usd_strength", "dxy": "concept:usd_strength",
    "real yield": "concept:monetary_policy", "monetary": "concept:monetary_policy",
    "fed": "concept:monetary_policy", "interest": "concept:monetary_policy",
    "safe-haven": "concept:safe_haven", "safe haven": "concept:safe_haven", "risk-off": "concept:safe_haven",
    "geopolit": "concept:geopolitics", "war": "concept:geopolitics", "conflict": "concept:geopolitics",
    "energy": "concept:commodities", "oil": "concept:commodities", "commodit": "concept:commodities",
    "inflation": "concept:commodities",
    "gold": "concept:gold_market", "precious": "concept:gold_market", "silver": "concept:gold_market",
}


def resolve_concept(query: str) -> str | None:
    """Chuẩn hoá tên concept (M2 hoặc tự do) về concept id của KG; None nếu không nhận ra."""
    q = (query or "").lower().strip().replace("_", " ")
    if not q:
        return None
    for cid in ("concept:monetary_policy", "concept:geopolitics", "concept:safe_haven",
                "concept:usd_strength", "concept:commodities", "concept:gold_market"):
        if cid.split(":")[-1].replace("_", " ") == q:
            return cid
    for alias, cid in CONCEPT_ALIASES.items():
        if alias in q:
            return cid
    return None


class KGQueryEngine:
    """Truy vấn đồ thị tri thức phục vụ giải thích đa tầng."""

    def __init__(self, store: GraphStore | None = None) -> None:
        self.store = store or GraphStore()

    def get_day_subgraph(self, date_str: str) -> SubGraph:
        """Lấy toàn bộ SubGraph xoay quanh 1 ngày (bao gồm sự kiện, thực thể, chỉ số, concept)."""
        date_id = f"date:{date_str}"
        return self.store.find_subgraph(start_node_id=date_id, max_depth=3)

    def explain_concept_for_date(self, date_str: str, concept_query: str) -> dict[str, Any]:
        """Tìm các bằng chứng (Event, Entity, Metric) kết nối trực tiếp đến Concept trong ngày `date_str`.

        Ví dụ: concept_query="monetary_policy" hoặc "safe_haven".
        """
        date_id = f"date:{date_str}"
        # Chuẩn hóa query
        concept_target = resolve_concept(concept_query)

        # Lấy các sự kiện trong ngày
        events_in_day = self.store.get_neighbors(date_id, direction="out", relation=RelationType.OCCURRED_ON)
        metrics_in_day = self.store.get_neighbors(date_id, direction="out", relation=RelationType.RECORDED_METRIC)

        evidences = []
        for _, ev_node in events_in_day:
            # Xem event này nối tới concept nào hoặc entity nào
            out_edges = self.store.get_neighbors(ev_node.id, direction="out")
            matched = False
            entities_mentioned = []

            for edge, target in out_edges:
                if target.label == NodeLabel.ENTITY:
                    entities_mentioned.append(target.name)
                if concept_target and target.id == concept_target:
                    matched = True
                elif not concept_target and target.label == NodeLabel.CONCEPT:
                    matched = True

            if matched or not concept_target:
                evidences.append({
                    "event_id": ev_node.id,
                    "headline": ev_node.name,
                    "source": ev_node.properties.get("source"),
                    "risk_score": ev_node.properties.get("risk_score"),
                    "tone": ev_node.properties.get("tone"),
                    "entities": entities_mentioned,
                    "url": ev_node.properties.get("url"),
                })

        # Sắp xếp theo risk_score và mức độ quan trọng
        evidences.sort(key=lambda x: (x.get("risk_score") or 0.0), reverse=True)

        # Lấy metric liên quan
        relevant_metrics = []
        for _, m_node in metrics_in_day:
            relevant_metrics.append({
                "metric": m_node.name,
                "value": m_node.properties.get("value"),
            })

        return {
            "date": date_str,
            "concept_queried": concept_query,
            "concept_target": concept_target,
            # False => concept không nhận ra, kết quả là TẤT CẢ sự kiện trong ngày (không lọc theo concept)
            "concept_resolved": concept_target is not None,
            "evidence_events": evidences,
            "metrics": relevant_metrics,
        }

    def get_visualization_data(self, date_str: str) -> dict[str, Any]:
        """Xuất dữ liệu định dạng Nodes & Links chuẩn để vẽ trên frontend (Streamlit / Cytoscape / D3)."""
        subgraph = self.get_day_subgraph(date_str)
        nodes = []
        for n in subgraph.nodes:
            nodes.append({
                "id": n.id,
                "label": n.name,
                "group": n.label,
                "properties": n.properties,
            })

        links = []
        for e in subgraph.edges:
            links.append({
                "source": e.source_id,
                "target": e.target_id,
                "label": e.relation,
                "weight": e.weight,
            })

        return {"nodes": nodes, "links": links}

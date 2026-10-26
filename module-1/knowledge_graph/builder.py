"""Knowledge Graph Builder: Xây dựng và liên kết các node/edge từ tin tức, vĩ mô và giá thị trường."""
from __future__ import annotations

import hashlib
import logging
import re
from typing import Any

import pandas as pd

from knowledge_graph.graph_store import GraphStore
from knowledge_graph.schema import KGEdge, KGNode, NodeLabel, RelationType

logger = logging.getLogger(__name__)

# Từ điển thực thể tài chính & địa chính trị chuẩn
KNOWN_ENTITIES: dict[str, dict[str, Any]] = {
    "entity:fed": {
        "name": "Federal Reserve (Fed)",
        "keywords": ["fed", "federal reserve", "jerome powell", "fomc", "interest rate", "rate hike", "rate cut"],
        "concept": "concept:monetary_policy",
    },
    "entity:us_treasury": {
        "name": "US Treasury & Yields",
        "keywords": ["treasury", "yield", "bond", "10-year", "tips", "breakeven"],
        "concept": "concept:monetary_policy",
    },
    "entity:middle_east": {
        "name": "Middle East Conflict",
        "keywords": ["israel", "gaza", "iran", "middle east", "red sea", "houthi", "lebanon"],
        "concept": "concept:geopolitics",
    },
    "entity:russia_nato": {
        "name": "Russia & NATO Geopolitics",
        "keywords": ["russia", "ukraine", "nato", "sanctions", "missile", "military escalation", "invasion"],
        "concept": "concept:geopolitics",
    },
    "entity:oil_market": {
        "name": "Crude Oil & Energy",
        "keywords": ["oil", "wti", "brent", "opec", "crude"],
        "concept": "concept:commodities",
    },
    "entity:us_dollar": {
        "name": "US Dollar (DXY)",
        "keywords": ["dollar", "usd", "dxy", "greenback"],
        "concept": "concept:usd_strength",
    },
    "entity:safe_haven": {
        "name": "Safe-Haven Flow",
        "keywords": ["safe-haven", "safe haven", "flight to safety", "geopolitical risk", "crisis"],
        "concept": "concept:safe_haven",
    },
    "entity:gold_market": {
        "name": "Gold & Bullion Market",
        "keywords": ["gold", "bullion", "xau", "precious metal", "gold futures"],
        "concept": "concept:gold_market",
    },
}

# Khái niệm tổng quát (Concept) ánh xạ với XAI
CONCEPTS: dict[str, str] = {
    "concept:monetary_policy": "Chính sách tiền tệ & Lãi suất Fed",
    "concept:geopolitics": "Rủi ro địa chính trị & Chiến tranh",
    "concept:safe_haven": "Nhu cầu trú ẩn an toàn (Safe-Haven)",
    "concept:usd_strength": "Sức mạnh đồng USD",
    "concept:commodities": "Thị trường hàng hóa & Năng lượng",
    "concept:gold_market": "Thị trường Vàng COMEX",
}


class KGBuilder:
    """Tự động phân tích, trích xuất thực thể và liên kết vào Knowledge Graph."""

    def __init__(self, store: GraphStore | None = None) -> None:
        self.store = store or GraphStore()
        self._bootstrap_concepts()

    def _bootstrap_concepts(self) -> None:
        """Đảm bảo các Node Concept và Target Gold luôn có sẵn trong đồ thị."""
        nodes: list[KGNode] = [
            KGNode(id=cid, label=NodeLabel.CONCEPT, name=cname)
            for cid, cname in CONCEPTS.items()
        ]
        target_gold = KGNode(
            id="target:gold_return",
            label=NodeLabel.MARKET_METRIC,
            name="Tỷ suất sinh lời Vàng (Target Return)",
        )
        nodes.append(target_gold)
        self.store.upsert_nodes(nodes)

        # Các cạnh tác động mặc định từ Concept tới Target Gold
        edges: list[KGEdge] = [
            KGEdge(source_id="concept:monetary_policy", target_id="target:gold_return", relation=RelationType.IMPACTS, weight=0.8),
            KGEdge(source_id="concept:geopolitics", target_id="target:gold_return", relation=RelationType.IMPACTS, weight=0.7),
            KGEdge(source_id="concept:safe_haven", target_id="target:gold_return", relation=RelationType.IMPACTS, weight=0.9),
            KGEdge(source_id="concept:usd_strength", target_id="target:gold_return", relation=RelationType.IMPACTS, weight=-0.85),
        ]
        self.store.upsert_edges(edges)

    def _extract_entities(self, text: str) -> list[str]:
        """Trích xuất danh sách entity_id xuất hiện trong tiêu đề/văn bản."""
        text_lower = text.lower()
        matched = []
        for eid, meta in KNOWN_ENTITIES.items():
            for kw in meta["keywords"]:
                # Tìm theo từ hoặc cụm từ
                pattern = r"\b" + re.escape(kw) + r"\b"
                if re.search(pattern, text_lower):
                    matched.append(eid)
                    break
        return matched

    def ingest_article(
        self,
        date_str: str,
        headline: str,
        topic: str = "geopolitics",
        tone: float | None = None,
        risk_score: float | None = None,
        source: str = "",
        url: str = "",
    ) -> str:
        """Thêm 1 bài báo và thiết lập toàn bộ liên kết đồ thị ngữ nghĩa."""
        # 1. Node Date
        date_id = f"date:{date_str}"
        self.store.upsert_node(KGNode(id=date_id, label=NodeLabel.DATE, name=date_str))

        # 2. Node Event/Article
        h_hash = hashlib.md5(f"{date_str}:{headline}".encode()).hexdigest()[:10]
        event_id = f"event:{h_hash}"
        event_node = KGNode(
            id=event_id,
            label=NodeLabel.EVENT,
            name=headline,
            properties={
                "date": date_str,
                "topic": topic,
                "tone": tone,
                "risk_score": risk_score,
                "source": source,
                "url": url,
            },
        )
        self.store.upsert_node(event_node)

        nodes_to_add: list[KGNode] = []
        edges_to_add: list[KGEdge] = []

        # Cạnh: Date -> Event
        edges_to_add.append(
            KGEdge(source_id=date_id, target_id=event_id, relation=RelationType.OCCURRED_ON, weight=1.0)
        )

        # Ánh xạ topic sang Concept
        concept_map = {
            "monetary_policy": "concept:monetary_policy",
            "geopolitics": "concept:geopolitics",
            "gold_market": "concept:gold_market",
        }
        main_concept = concept_map.get(topic, "concept:geopolitics")
        edges_to_add.append(
            KGEdge(source_id=event_id, target_id=main_concept, relation=RelationType.CLASSIFIED_AS, weight=1.0)
        )

        # 3. Trích xuất Entity
        entities = self._extract_entities(headline)
        for eid in entities:
            emeta = KNOWN_ENTITIES[eid]
            nodes_to_add.append(KGNode(id=eid, label=NodeLabel.ENTITY, name=emeta["name"]))
            # Cạnh: Event -> Entity
            edges_to_add.append(
                KGEdge(source_id=event_id, target_id=eid, relation=RelationType.MENTIONS, weight=1.0)
            )
            # Cạnh: Entity -> Concept của thực thể đó
            if related_concept := emeta.get("concept"):
                edges_to_add.append(
                    KGEdge(source_id=eid, target_id=related_concept, relation=RelationType.RELATES_TO, weight=1.0)
                )

        if nodes_to_add:
            self.store.upsert_nodes(nodes_to_add)
        if edges_to_add:
            self.store.upsert_edges(edges_to_add)

        return event_id

    def ingest_news_dataframe(self, df: pd.DataFrame) -> int:
        """Nạp nhiều bài báo từ DataFrame vào đồ thị tri thức."""
        if df is None or df.empty:
            return 0
        count = 0
        for _, row in df.iterrows():
            d = str(row.get("date", ""))
            if not d:
                continue
            hl = str(row.get("headline", ""))
            self.ingest_article(
                date_str=d,
                headline=hl,
                topic=str(row.get("topic", "geopolitics")),
                tone=float(row["tone"]) if "tone" in row and pd.notna(row["tone"]) else None,
                risk_score=float(row["risk_score"]) if "risk_score" in row and pd.notna(row["risk_score"]) else None,
                source=str(row.get("source", "")),
                url=str(row.get("url", "")),
            )
            count += 1
        return count

    def ingest_market_snapshot(self, date_str: str, metrics: dict[str, Any]) -> int:
        """Ghi nhận các chỉ số thị trường trong ngày vào đồ thị."""
        date_id = f"date:{date_str}"
        self.store.upsert_node(KGNode(id=date_id, label=NodeLabel.DATE, name=date_str))

        nodes: list[KGNode] = []
        edges: list[KGEdge] = []

        metric_relations = {
            "gold_return_24h": ("Tỷ suất sinh lời Vàng 24h", "target:gold_return"),
            "dxy_return_24h": ("Biến động DXY", "concept:usd_strength"),
            "us10y_yield_change_24h": ("Biến động Lợi suất 10Y", "concept:monetary_policy"),
            "vix_change_24h": ("Biến động VIX", "concept:safe_haven"),
            "geopolitical_risk_score": ("Chỉ số Rủi ro Địa chính trị (GPR)", "concept:geopolitics"),
        }

        for k, val in metrics.items():
            if k in metric_relations and val is not None and not pd.isna(val):
                disp_name, concept_id = metric_relations[k]
                m_node_id = f"metric:{date_str}:{k}"
                m_node = KGNode(
                    id=m_node_id,
                    label=NodeLabel.MARKET_METRIC,
                    name=f"{disp_name}: {val:+.4f}" if isinstance(val, (int, float)) else f"{disp_name}: {val}",
                    properties={"metric_key": k, "value": float(val) if isinstance(val, (int, float)) else val},
                )
                nodes.append(m_node)
                # Date -> Metric
                edges.append(KGEdge(source_id=date_id, target_id=m_node_id, relation=RelationType.RECORDED_METRIC, weight=1.0))
                # Metric -> Concept
                edges.append(KGEdge(source_id=m_node_id, target_id=concept_id, relation=RelationType.RELATES_TO, weight=1.0))

        if nodes:
            self.store.upsert_nodes(nodes)
        if edges:
            self.store.upsert_edges(edges)

        return len(nodes)

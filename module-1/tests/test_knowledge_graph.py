"""Unit test cho package Knowledge Graph (Module 1)."""
from __future__ import annotations


from knowledge_graph.builder import KGBuilder
from knowledge_graph.graph_store import GraphStore
from knowledge_graph.query import KGQueryEngine
from knowledge_graph.schema import KGEdge, KGNode, NodeLabel, RelationType


def test_schema_and_graph_store():
    store = GraphStore()
    
    # 1. Thêm Node
    n1 = KGNode(id="test:date1", label=NodeLabel.DATE, name="2026-10-10")
    n2 = KGNode(id="test:event1", label=NodeLabel.EVENT, name="Fed raises rate", properties={"source": "Reuters"})
    store.upsert_nodes([n1, n2])
    
    assert store.get_node("test:date1") is not None
    assert store.get_node("test:date1").name == "2026-10-10"
    
    # 2. Thêm Cạnh
    edge = KGEdge(source_id="test:date1", target_id="test:event1", relation=RelationType.OCCURRED_ON, weight=1.0)
    store.upsert_edges([edge])
    
    # 3. Truy vấn lân cận
    neighbors = store.get_neighbors("test:date1", direction="out", relation=RelationType.OCCURRED_ON)
    assert len(neighbors) == 1
    e, target = neighbors[0]
    assert e.relation == RelationType.OCCURRED_ON
    assert target.id == "test:event1"


def test_builder_entity_extraction_and_linking():
    store = GraphStore()
    builder = KGBuilder(store=store)
    
    # Ingest 1 bài báo có thực thể Fed và chiến sự
    headline = "Federal Reserve chair Powell warns of geopolitical risk amid missile tests"
    ev_id = builder.ingest_article(
        date_str="2026-10-10",
        headline=headline,
        topic="monetary_policy",
        tone=-0.45,
        risk_score=0.8,
        source="Bloomberg",
        url="https://example.com/fed-missile"
    )
    assert ev_id.startswith("event:")
    
    # Kiểm tra liên kết từ Event tới Thực thể đã được tự động bóc tách
    neighbors = store.get_neighbors(ev_id, direction="out")
    target_ids = {node.id for _, node in neighbors}
    
    # Phải bắt được entity:fed và concept:monetary_policy
    assert "entity:fed" in target_ids
    assert "concept:monetary_policy" in target_ids


def test_query_engine():
    store = GraphStore()
    KGBuilder(store=store).ingest_article(
        date_str="2026-10-10", headline="Federal Reserve chair Powell warns of geopolitical risk amid missile tests",
        topic="monetary_policy", tone=-0.45, risk_score=0.8, source="Bloomberg", url="https://example.com/fed-missile")
    engine = KGQueryEngine(store)
    
    # Query theo ngày
    res = engine.explain_concept_for_date("2026-10-10", concept_query="monetary_policy")
    assert res["date"] == "2026-10-10"
    assert len(res["evidence_events"]) >= 1
    ev = res["evidence_events"][0]
    assert "Federal Reserve" in ev["headline"] or "Powell" in ev["headline"]
    assert "Federal Reserve (Fed)" in ev["entities"]
    
    # Query đồ thị visualization
    viz = engine.get_visualization_data("2026-10-10")
    assert "nodes" in viz and "links" in viz
    assert len(viz["nodes"]) > 0

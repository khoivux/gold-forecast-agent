"""Graph Store: Tầng lưu trữ Property Graph trên SQLite phục vụ Knowledge Graph."""
from __future__ import annotations

import json
from typing import Any, Iterable

from data_agent.storage import get_conn, init_db
from knowledge_graph.schema import KGEdge, KGNode, SubGraph

KG_SCHEMA = """
CREATE TABLE IF NOT EXISTS kg_nodes (
    id TEXT PRIMARY KEY,
    label TEXT NOT NULL,
    name TEXT NOT NULL,
    properties TEXT DEFAULT '{}'
);
CREATE INDEX IF NOT EXISTS idx_kg_nodes_label ON kg_nodes(label);

CREATE TABLE IF NOT EXISTS kg_edges (
    source_id TEXT NOT NULL,
    target_id TEXT NOT NULL,
    relation TEXT NOT NULL,
    weight REAL DEFAULT 1.0,
    properties TEXT DEFAULT '{}',
    PRIMARY KEY (source_id, target_id, relation)
);
CREATE INDEX IF NOT EXISTS idx_kg_edges_source ON kg_edges(source_id, relation);
CREATE INDEX IF NOT EXISTS idx_kg_edges_target ON kg_edges(target_id, relation);
CREATE INDEX IF NOT EXISTS idx_kg_edges_relation ON kg_edges(relation);
"""


def init_kg_tables() -> None:
    """Khởi tạo các bảng kg_nodes và kg_edges."""
    init_db()
    with get_conn() as conn:
        conn.executescript(KG_SCHEMA)


class GraphStore:
    """Quản lý đọc/ghi và duyệt đồ thị tri thức trên SQLite."""

    def __init__(self) -> None:
        init_kg_tables()

    def upsert_nodes(self, nodes: Iterable[KGNode]) -> int:
        node_list = list(nodes)
        if not node_list:
            return 0
        rows = [
            (n.id, n.label, n.name, json.dumps(n.properties, ensure_ascii=False))
            for n in node_list
        ]
        sql = """
        INSERT INTO kg_nodes (id, label, name, properties)
        VALUES (?, ?, ?, ?)
        ON CONFLICT(id) DO UPDATE SET
            label = excluded.label,
            name = excluded.name,
            properties = excluded.properties
        """
        with get_conn() as conn:
            conn.executemany(sql, rows)
        return len(rows)

    def upsert_node(self, node: KGNode) -> None:
        self.upsert_nodes([node])

    def upsert_edges(self, edges: Iterable[KGEdge]) -> int:
        edge_list = list(edges)
        if not edge_list:
            return 0
        rows = [
            (
                e.source_id,
                e.target_id,
                e.relation,
                e.weight,
                json.dumps(e.properties, ensure_ascii=False),
            )
            for e in edge_list
        ]
        sql = """
        INSERT INTO kg_edges (source_id, target_id, relation, weight, properties)
        VALUES (?, ?, ?, ?, ?)
        ON CONFLICT(source_id, target_id, relation) DO UPDATE SET
            weight = excluded.weight,
            properties = excluded.properties
        """
        with get_conn() as conn:
            conn.executemany(sql, rows)
        return len(rows)

    def upsert_edge(self, edge: KGEdge) -> None:
        self.upsert_edges([edge])

    def get_node(self, node_id: str) -> KGNode | None:
        with get_conn() as conn:
            cur = conn.execute(
                "SELECT id, label, name, properties FROM kg_nodes WHERE id = ?",
                (node_id,),
            )
            row = cur.fetchone()
            return KGNode.from_row(row) if row else None

    def get_nodes_by_label(self, label: str) -> list[KGNode]:
        with get_conn() as conn:
            cur = conn.execute(
                "SELECT id, label, name, properties FROM kg_nodes WHERE label = ?",
                (label,),
            )
            return [KGNode.from_row(r) for r in cur.fetchall()]

    def get_neighbors(
        self,
        node_id: str,
        direction: str = "out",
        relation: str | None = None,
    ) -> list[tuple[KGEdge, KGNode]]:
        """Lấy danh sách các lân cận và cạnh nối tương ứng.

        direction: 'out' (source -> target), 'in' (target -> source), hoặc 'both'.
        """
        results: list[tuple[KGEdge, KGNode]] = []
        with get_conn() as conn:
            if direction in ("out", "both"):
                query = """
                SELECT e.source_id, e.target_id, e.relation, e.weight, e.properties,
                       n.id, n.label, n.name, n.properties
                FROM kg_edges e
                JOIN kg_nodes n ON e.target_id = n.id
                WHERE e.source_id = ?
                """
                params: list[Any] = [node_id]
                if relation:
                    query += " AND e.relation = ?"
                    params.append(relation)
                cur = conn.execute(query, tuple(params))
                for row in cur.fetchall():
                    edge = KGEdge.from_row(row[:5])
                    node = KGNode.from_row(row[5:])
                    results.append((edge, node))

            if direction in ("in", "both"):
                query = """
                SELECT e.source_id, e.target_id, e.relation, e.weight, e.properties,
                       n.id, n.label, n.name, n.properties
                FROM kg_edges e
                JOIN kg_nodes n ON e.source_id = n.id
                WHERE e.target_id = ?
                """
                params = [node_id]
                if relation:
                    query += " AND e.relation = ?"
                    params.append(relation)
                cur = conn.execute(query, tuple(params))
                for row in cur.fetchall():
                    edge = KGEdge.from_row(row[:5])
                    node = KGNode.from_row(row[5:])
                    results.append((edge, node))

        return results

    def find_subgraph(self, start_node_id: str, max_depth: int = 2) -> SubGraph:
        """Duyệt BFS từ start_node_id tới độ sâu max_depth để lấy SubGraph."""
        visited_nodes: dict[str, KGNode] = {}
        visited_edges: dict[tuple[str, str, str], KGEdge] = {}

        start_node = self.get_node(start_node_id)
        if not start_node:
            return SubGraph()

        visited_nodes[start_node.id] = start_node
        current_level = {start_node.id}

        for _ in range(max_depth):
            if not current_level:
                break
            next_level = set()
            for nid in current_level:
                neighbors = self.get_neighbors(nid, direction="out")
                for edge, node in neighbors:
                    edge_key = (edge.source_id, edge.target_id, edge.relation)
                    visited_edges[edge_key] = edge
                    if node.id not in visited_nodes:
                        visited_nodes[node.id] = node
                        next_level.add(node.id)
            current_level = next_level

        return SubGraph(
            nodes=list(visited_nodes.values()),
            edges=list(visited_edges.values()),
        )

    def count(self) -> dict[str, int]:
        with get_conn() as conn:
            n_nodes = conn.execute("SELECT COUNT(*) FROM kg_nodes").fetchone()[0]
            n_edges = conn.execute("SELECT COUNT(*) FROM kg_edges").fetchone()[0]
            return {"nodes": n_nodes, "edges": n_edges}

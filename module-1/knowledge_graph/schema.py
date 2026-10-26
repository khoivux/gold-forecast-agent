"""Knowledge Graph Schema: Định nghĩa các loại Node, Edge và Data Models."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from typing import Any


class NodeLabel:
    DATE = "Date"
    EVENT = "Event"
    ENTITY = "Entity"
    CONCEPT = "Concept"
    MARKET_METRIC = "MarketMetric"


class RelationType:
    OCCURRED_ON = "OCCURRED_ON"        # (Date) -> (Event)
    RECORDED_METRIC = "RECORDED_METRIC" # (Date) -> (MarketMetric)
    MENTIONS = "MENTIONS"              # (Event) -> (Entity)
    CLASSIFIED_AS = "CLASSIFIED_AS"    # (Event) -> (Concept)
    RELATES_TO = "RELATES_TO"          # (Entity) -> (Concept)
    IMPACTS = "IMPACTS"                # (Concept/Metric) -> (Gold / Market)


@dataclass
class KGNode:
    id: str
    label: str
    name: str
    properties: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_row(cls, row: tuple) -> KGNode:
        node_id, label, name, props_raw = row
        props = json.loads(props_raw) if props_raw else {}
        return cls(id=node_id, label=label, name=name, properties=props)


@dataclass
class KGEdge:
    source_id: str
    target_id: str
    relation: str
    weight: float = 1.0
    properties: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_row(cls, row: tuple) -> KGEdge:
        source_id, target_id, relation, weight, props_raw = row
        props = json.loads(props_raw) if props_raw else {}
        return cls(
            source_id=source_id,
            target_id=target_id,
            relation=relation,
            weight=float(weight or 1.0),
            properties=props,
        )


@dataclass
class SubGraph:
    nodes: list[KGNode] = field(default_factory=list)
    edges: list[KGEdge] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "nodes": [n.to_dict() for n in self.nodes],
            "edges": [e.to_dict() for e in self.edges],
        }

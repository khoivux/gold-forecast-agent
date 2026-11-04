from __future__ import annotations

import operator
from typing import Annotated, Any, Optional, TypedDict


class AgentState(TypedDict, total=False):
    user_query: str
    chat_history: list[dict[str, str]]
    next_action: str
    intents: list[str]
    market_snapshot: Optional[dict[str, Any]]
    prediction_result: Optional[dict[str, Any]]
    explanation_object: Optional[dict[str, Any]]
    evidence_news: Optional[list[dict[str, Any]]]
    kg_evidence: Optional[dict[str, Any]]
    drift_metadata: Optional[dict[str, Any]]
    llm_synthesized_response: Optional[str]
    errors: Annotated[list[str], operator.add]


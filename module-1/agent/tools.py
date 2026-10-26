"""6 tools của Agent. Khi chưa cấu hình URL của M2/M3 => trả về mock theo đúng contract."""
from __future__ import annotations

from typing import Any

import httpx
import pandas as pd

from data_agent import config
from features.evidence_store import get_top_news as _get_top_news


def _load_features() -> pd.DataFrame:
    if not config.FEATURE_STORE_PATH.exists():
        return pd.DataFrame()
    return pd.read_parquet(config.FEATURE_STORE_PATH)


def _latest_features_row() -> dict[str, Any]:
    """Hàng feature mới nhất (JSON-safe) để gửi cho M2 explain."""
    df = _load_features()
    if df.empty:
        return {}
    row = df.iloc[-1].drop(labels=["date", "timestamp_utc", "target_return_next_24h"], errors="ignore")
    return {k: (None if pd.isna(v) else float(v)) for k, v in row.items()}


def get_latest_market_data() -> dict[str, Any]:
    df = _load_features()
    if df.empty:
        return {"error": "Feature Store chưa có dữ liệu"}
    last = df.iloc[-1]
    keys = ["gold_close", "gold_return_24h", "dxy_return_24h", "vix_change_24h",
            "us10y_yield_change_24h", "geopolitical_risk_score", "gold_rsi_14"]
    return {"date": str(pd.Timestamp(last["date"]).date()),
            **{k: (None if pd.isna(last.get(k)) else round(float(last[k]), 5)) for k in keys if k in last}}


def get_top_news(date: str | None = None, topic: str = "all", limit: int = 3) -> list[dict[str, Any]]:
    if date is None:
        snap = get_latest_market_data()
        date = snap.get("date")
    return _get_top_news(date, topic, limit) if date else []


def get_xai_explanation(features_row: dict[str, Any] | None = None) -> dict[str, Any]:
    if config.M2_XAI_URL:
        r = httpx.post(f"{config.M2_XAI_URL}/api/v1/xai/explain", json={"features": features_row or {}}, timeout=30)
        r.raise_for_status()
        return r.json()
    return {  # Mock theo contract v1.0
        "is_mock": True, "contract_version": "1.0", "prediction_id": "mock",
        "prediction": {"horizon": "24h", "expected_return": 0.0045, "direction": "bullish",
                       "confidence_interval_95": [-0.002, 0.011], "model_version": "mock"},
        "contexts": [
            {"name": "USD Weakness", "score": 0.0021, "strength": "moderate",
             "evidence": ["DXY giảm trong phiên gần nhất"]},
            {"name": "Safe-Haven Demand", "score": 0.0015, "strength": "moderate",
             "evidence": ["Chỉ số GPR ở mức cao"]},
        ],
        "uncertainty": 0.4,
        "disclaimer": "Giải thích thể hiện cách mô hình sử dụng tín hiệu thị trường, không phải lời khuyên đầu tư.",
    }


def get_gold_prediction() -> dict[str, Any]:
    exp = get_xai_explanation(_latest_features_row())
    return {**exp["prediction"], **({"is_mock": True} if exp.get("is_mock") else {})}


def check_drift_status() -> dict[str, Any]:
    if config.M3_CONTINUAL_URL:
        r = httpx.get(f"{config.M3_CONTINUAL_URL}/api/v1/continual/drift-status", timeout=15)
        r.raise_for_status()
        return r.json()
    return {"is_mock": True, "champion_model": "mock", "drift_detected": False, "signals": {"D1": "ok", "D2": "ok", "D3": "ok", "D4": "ok"}}


def trigger_retrain_task() -> dict[str, Any]:
    if config.M3_CONTINUAL_URL:
        r = httpx.post(f"{config.M3_CONTINUAL_URL}/api/v1/continual/retrain", timeout=15)
        r.raise_for_status()
        return r.json()
    return {"is_mock": True, "status": "accepted (mock)"}


def query_knowledge_graph(date: str | None = None, concept: str | None = None) -> dict[str, Any]:
    """Truy vấn đồ thị tri thức để tìm liên kết nhân quả (Date -> Event -> Entity -> Concept)."""
    if date is None:
        snap = get_latest_market_data()
        date = snap.get("date")
    if not date:
        return {"error": "Chưa có thông tin ngày giao dịch"}
    from knowledge_graph.query import KGQueryEngine
    return KGQueryEngine().explain_concept_for_date(date, concept or "geopolitics")


def get_kg_visualization(date: str | None = None) -> dict[str, Any]:
    """Xuất cấu trúc đồ thị dạng Nodes/Links để hiển thị trực quan."""
    if date is None:
        snap = get_latest_market_data()
        date = snap.get("date")
    if not date:
        return {"nodes": [], "links": []}
    from knowledge_graph.query import KGQueryEngine
    return KGQueryEngine().get_visualization_data(date)


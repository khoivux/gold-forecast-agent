"""5 tools của Agent. Khi chưa cấu hình URL của M2/M3 => trả về mock theo đúng contract."""
from __future__ import annotations

import time
from typing import Any

import httpx
import pandas as pd

from data_agent import config

_CACHE: dict[str, tuple[float, Any]] = {}
_CACHE_TTL_SEC = 30.0


def _cached_get(key: str, loader):
    now = time.monotonic()
    hit = _CACHE.get(key)
    if hit and (now - hit[0]) < _CACHE_TTL_SEC:
        return hit[1]
    val = loader()
    _CACHE[key] = (now, val)
    return val


def _load_features() -> pd.DataFrame:
    if not config.FEATURE_STORE_PATH.exists():
        return pd.DataFrame()
    return pd.read_parquet(config.FEATURE_STORE_PATH)


def _latest_features_row() -> dict[str, Any]:
    """Hàng feature mới nhất (JSON-safe) để gửi cho M2 explain."""
    df = _load_features()
    if df.empty:
        return {}
    row = df.iloc[-1].drop(labels=["date", "timestamp", "gold_price", "target_return"], errors="ignore")
    return {k: (None if pd.isna(v) else float(v)) for k, v in row.items()}


def get_latest_market_data() -> dict[str, Any]:
    df = _load_features()
    if df.empty:
        return {"error": "Feature Store chưa có dữ liệu"}
    last = df.iloc[-1]
    keys = ["gold_price", "ret_1", "mom_5", "dxy_ret_5", "real_yield_diff_5", "sp500_ret_5", "gpr_ratio_30"]
    return {"date": str(pd.Timestamp(last["date"]).date()),
            **{k: (None if pd.isna(last.get(k)) else round(float(last[k]), 5)) for k in keys if k in last}}


def get_xai_explanation(features_row: dict[str, Any] | None = None) -> dict[str, Any]:
    if config.M2_XAI_URL:
        def _fetch():
            r = httpx.post(f"{config.M2_XAI_URL}/api/v1/xai/explain", json={"features": features_row or {}}, timeout=30)
            r.raise_for_status()
            return r.json()
        if features_row is None:
            return _cached_get(f"xai:{config.M2_XAI_URL}", _fetch)
        return _fetch()
    return {  # Mock theo contract v1.0
        "is_mock": True, "contract_version": "1.0", "prediction_id": "mock",
        "prediction": {"horizon": "24h", "expected_return": 0.0045, "direction": "bullish",
                       "confidence_interval_95": [-0.002, 0.011], "model_version": "mock"},
        "contexts": [
            {"name": "USD Strength", "score": 0.0021, "strength": "moderate",
             "evidence": ["DXY giảm trong tuần"]},
            {"name": "Geopolitical Risk", "score": 0.0015, "strength": "moderate",
             "evidence": ["Rủi ro địa chính trị cao hơn mức nền"]},
        ],
        "uncertainty": 0.4,
        "disclaimer": "Giải thích thể hiện cách mô hình sử dụng tín hiệu thị trường, không phải lời khuyên đầu tư.",
    }


def get_gold_prediction() -> dict[str, Any]:
    exp = get_xai_explanation(_latest_features_row())
    return {**exp["prediction"], **({"is_mock": True} if exp.get("is_mock") else {})}


def check_drift_status() -> dict[str, Any]:
    if config.M3_CONTINUAL_URL:
        def _fetch():
            r = httpx.get(f"{config.M3_CONTINUAL_URL}/api/v1/continual/drift-status", timeout=15)
            r.raise_for_status()
            return r.json()
        return _cached_get(f"drift:{config.M3_CONTINUAL_URL}", _fetch)
    return {"is_mock": True, "champion_model": "mock", "drift_detected": False, "signals": {"D1": "ok", "D2": "ok", "D3": "ok", "D4": "ok"}}


def trigger_retrain_task() -> dict[str, Any]:
    if config.M3_CONTINUAL_URL:
        r = httpx.post(f"{config.M3_CONTINUAL_URL}/api/v1/continual/retrain", timeout=15)
        r.raise_for_status()
        return r.json()
    return {"is_mock": True, "status": "accepted (mock)"}

"""Đối soát nhãn đáo hạn 24h và gửi sang Member 3."""
from __future__ import annotations

import logging
import uuid
from datetime import datetime, timedelta, timezone

import httpx

from data_agent import config
from data_agent.storage import get_conn, init_db, read_sql

logger = logging.getLogger(__name__)


def register_prediction(base_price: float, predicted_return: float, horizon_hours: int = 24) -> str:
    init_db()
    now = datetime.now(timezone.utc)
    pid = f"pred_{now:%Y%m%d_%H%M%S}_{uuid.uuid4().hex[:6]}"
    with get_conn() as conn:
        conn.execute(
            "INSERT INTO unmatured_predictions (prediction_id, ts_prediction_utc, ts_maturity_utc, "
            "base_price, predicted_return) VALUES (?, ?, ?, ?, ?)",
            (pid, now.isoformat(), (now + timedelta(hours=horizon_hours)).isoformat(), base_price, predicted_return))
    return pid


async def process_matured_predictions(latest_gold_close: float) -> int:
    now = datetime.now(timezone.utc).isoformat()
    due = read_sql("SELECT * FROM unmatured_predictions WHERE is_matured = 0 AND ts_maturity_utc <= ?", (now,))
    if due.empty:
        return 0
    payload = []
    with get_conn() as conn:
        for r in due.itertuples():
            actual = latest_gold_close / r.base_price - 1
            conn.execute("UPDATE unmatured_predictions SET actual_return = ?, is_matured = 1 WHERE prediction_id = ?",
                         (actual, r.prediction_id))
            payload.append({"prediction_id": r.prediction_id, "y_pred": r.predicted_return,
                            "y_true": actual, "ts_maturity_utc": r.ts_maturity_utc})
    if config.M3_CONTINUAL_URL:
        async with httpx.AsyncClient(timeout=15) as client:
            resp = await client.post(f"{config.M3_CONTINUAL_URL}/api/v1/continual/labels", json={"labels": payload})
            logger.info("Gửi %d nhãn sang M3 → HTTP %s", len(payload), resp.status_code)
    else:
        logger.info("Chưa cấu hình M3_CONTINUAL_URL – %d nhãn chỉ lưu local", len(payload))
    return len(payload)

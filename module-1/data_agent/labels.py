"""Đối soát nhãn đáo hạn 24h và gửi sang Member 3."""
from __future__ import annotations

import logging
import math
import uuid
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import pandas as pd

import httpx

from data_agent import config
from data_agent.storage import get_conn, init_db, read_sql

logger = logging.getLogger(__name__)


def next_maturity_utc(now: datetime | None = None) -> datetime:
    """Thời điểm đáo hạn = chốt phiên (17:00 NY) của ngày làm việc kế tiếp sau phiên tham chiếu.

    Khớp định nghĩa target huấn luyện `ln(close(t+1)/close(t))` theo phiên (không phải +24h đồng hồ),
    nên dự đoán chiều thứ Sáu đáo hạn vào chốt phiên thứ Hai.
    """
    tz = ZoneInfo(config.SESSION_TZ)
    local = (now or datetime.now(timezone.utc)).astimezone(tz)
    ref = local.date()
    if local.hour < config.SESSION_CLOSE_HOUR:
        ref -= timedelta(days=1)  # phiên hôm nay chưa chốt => tham chiếu phiên trước
    ref = pd.Timestamp(ref)
    while ref.dayofweek >= 5:
        ref -= pd.Timedelta(days=1)
    mat = ref + pd.offsets.BDay(1)
    close_local = datetime(mat.year, mat.month, mat.day, config.SESSION_CLOSE_HOUR, tzinfo=tz)
    return close_local.astimezone(timezone.utc)


def register_prediction(base_price: float, predicted_return: float, horizon_hours: int = 24) -> str:
    """`horizon_hours` giữ lại để tương thích; đáo hạn thực tế tính theo phiên (xem next_maturity_utc)."""
    init_db()
    now = datetime.now(timezone.utc)
    pid = f"pred_{now:%Y%m%d_%H%M%S}_{uuid.uuid4().hex[:6]}"
    with get_conn() as conn:
        conn.execute(
            "INSERT INTO unmatured_predictions (prediction_id, ts_prediction_utc, ts_maturity_utc, "
            "base_price, predicted_return) VALUES (?, ?, ?, ?, ?)",
            (pid, now.isoformat(), next_maturity_utc(now).isoformat(), base_price, predicted_return))
    return pid


def _gold_close_on_session(ts_maturity_utc: str) -> float | None:
    day = datetime.fromisoformat(ts_maturity_utc).astimezone(ZoneInfo(config.SESSION_TZ)).strftime("%Y-%m-%d")
    row = read_sql("SELECT close FROM raw_market_quotes WHERE asset = 'gold' AND date = ?", (day,))
    return None if row.empty or pd.isna(row["close"].iloc[0]) else float(row["close"].iloc[0])


async def process_matured_predictions(latest_gold_close: float | None = None) -> int:
    """Đối soát các dự đoán đã đáo hạn bằng giá đóng cửa ĐÚNG phiên đáo hạn.

    `latest_gold_close` chỉ để tương thích chữ ký cũ và không còn được dùng. Dự đoán mà phiên đáo hạn
    chưa có giá sẽ được giữ lại cho lần chạy sau.
    """
    now = datetime.now(timezone.utc).isoformat()
    due = read_sql("SELECT * FROM unmatured_predictions WHERE is_matured = 0 AND ts_maturity_utc <= ?", (now,))
    if due.empty:
        return 0
    payload = []
    with get_conn() as conn:
        for r in due.itertuples():
            close = _gold_close_on_session(r.ts_maturity_utc)
            if close is None:
                continue
            actual = math.log(close / r.base_price)  # cùng thang với target_return
            conn.execute("UPDATE unmatured_predictions SET actual_return = ?, is_matured = 1 WHERE prediction_id = ?",
                         (actual, r.prediction_id))
            payload.append({"prediction_id": r.prediction_id, "y_pred": r.predicted_return,
                            "y_true": actual, "ts_maturity_utc": r.ts_maturity_utc})
    if not payload:
        return 0
    if config.M3_CONTINUAL_URL:
        async with httpx.AsyncClient(timeout=15) as client:
            resp = await client.post(f"{config.M3_CONTINUAL_URL}/api/v1/continual/labels", json={"labels": payload})
            logger.info("Gửi %d nhãn sang M3 → HTTP %s", len(payload), resp.status_code)
    else:
        logger.info("Chưa cấu hình M3_CONTINUAL_URL – %d nhãn chỉ lưu local", len(payload))
    return len(payload)

"""Nạp lịch sử GDELT 1.0 Events (file zip theo ngày, ~3.5MB) và tổng hợp thành thống kê daily.

Dùng làm feature tin tức OPTIONAL (USE_NEWS_FEATURES) với lịch sử dài - thay cho DOC API chỉ giữ ~3 tháng.
Mỗi ngày: số sự kiện, tone trung bình (có trọng số mentions), Goldstein trung bình, tỷ trọng xung đột
(QuadClass 3-4) và tỷ trọng xung đột Nga-Mỹ. File ngày D (UTC) chỉ được dùng từ phiên D+1 (xem cleaner).
"""
from __future__ import annotations

import io
import logging
import time
import zipfile
from datetime import date, timedelta

import pandas as pd
import requests

from data_agent import config
from data_agent.storage import read_sql, upsert_df

logger = logging.getLogger(__name__)

# Chỉ số cột trong file GDELT 1.0 Events (không có header, tab-separated, 58 cột)
_COLS = {1: "sqldate", 7: "actor1_country", 17: "actor2_country", 29: "quad_class",
         30: "goldstein", 31: "mentions", 34: "avg_tone"}


def summarize_events(raw: pd.DataFrame) -> dict:
    """Tổng hợp một ngày sự kiện (DataFrame đã đặt tên cột theo _COLS) thành 1 dòng thống kê."""
    raw = raw.dropna(subset=["avg_tone", "mentions"])
    if raw.empty:
        return {}
    w = raw["mentions"].clip(lower=1)
    conflict = raw["quad_class"].isin([3, 4])
    pair = ((raw["actor1_country"] == "RUS") & (raw["actor2_country"] == "USA")) | (
        (raw["actor1_country"] == "USA") & (raw["actor2_country"] == "RUS"))
    pw = w[pair].sum()
    return {
        "n_events": int(len(raw)), "n_mentions": int(w.sum()),
        "tone_mean": float((raw["avg_tone"] * w).sum() / w.sum()),
        "goldstein_mean": float((raw["goldstein"] * w).sum() / w.sum()),
        "conflict_share": float(w[conflict].sum() / w.sum()),
        "rus_usa_events": int(pair.sum()),
        "rus_usa_conflict_share": float(w[pair & conflict].sum() / pw) if pw > 0 else 0.0,
    }


def fetch_day(day: date, session: requests.Session | None = None) -> dict | None:
    url = config.GDELT_EVENTS_URL.format(day=f"{day:%Y%m%d}")
    r = (session or requests).get(url, timeout=120)
    if r.status_code == 404:
        return None  # ngày chưa có / không có file
    r.raise_for_status()
    with zipfile.ZipFile(io.BytesIO(r.content)) as z:
        with z.open(z.namelist()[0]) as f:
            raw = pd.read_csv(f, sep="\t", header=None, usecols=list(_COLS), names=None, dtype=str,
                              on_bad_lines="skip", encoding="latin-1")
    raw.columns = [_COLS[c] for c in sorted(_COLS)]
    for c in ("quad_class", "goldstein", "mentions", "avg_tone"):
        raw[c] = pd.to_numeric(raw[c], errors="coerce")
    row = summarize_events(raw)
    return {"date": f"{day:%Y-%m-%d}", **row} if row else None


def ingest(start: date, end: date, sleep: float = 0.3, batch: int = 20) -> int:
    """Nạp [start, end] có resume (bỏ qua ngày đã có). Trả về số ngày mới."""
    have = set(read_sql("SELECT date FROM gdelt_events_daily")["date"])
    days = [start + timedelta(days=i) for i in range((end - start).days + 1)]
    todo = [d for d in days if f"{d:%Y-%m-%d}" not in have]
    logger.info("GDELT Events: %d/%d ngày cần nạp", len(todo), len(days))
    rows, done = [], 0
    with requests.Session() as s:
        for i, d in enumerate(todo, 1):
            try:
                row = fetch_day(d, s)
            except Exception as e:  # noqa: BLE001 - một ngày lỗi không dừng cả đợt; lần sau resume
                logger.warning("GDELT %s lỗi: %s", d, e)
                continue
            if row:
                rows.append(row)
            if len(rows) >= batch or (i == len(todo) and rows):
                done += upsert_df(pd.DataFrame(rows), "gdelt_events_daily")
                rows = []
                logger.info("GDELT Events: %d/%d (%s)", i, len(todo), d)
            time.sleep(sleep)
    return done

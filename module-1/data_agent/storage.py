"""Tầng lưu trữ Raw (SQLite): bảng giá thị trường, vĩ mô, GPR, tin tức, dự đoán chưa đáo hạn."""
from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from contextlib import contextmanager
from typing import Iterator

import pandas as pd

from data_agent.config import SQLITE_PATH

SCHEMA = """
CREATE TABLE IF NOT EXISTS raw_market_quotes (
    date TEXT NOT NULL, asset TEXT NOT NULL,
    open REAL, high REAL, low REAL, close REAL, volume REAL,
    PRIMARY KEY (date, asset)
);
CREATE TABLE IF NOT EXISTS raw_macro (
    date TEXT NOT NULL, series TEXT NOT NULL, value REAL,
    PRIMARY KEY (date, series)
);
CREATE TABLE IF NOT EXISTS raw_gpr (
    date TEXT PRIMARY KEY, gprd REAL, gprd_threat REAL, gprd_act REAL
);
CREATE TABLE IF NOT EXISTS news_evidence (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    date TEXT NOT NULL,
    headline TEXT NOT NULL,
    topic TEXT DEFAULT 'geopolitics',
    risk_score REAL DEFAULT 0.0,
    tone REAL,
    source TEXT,
    url TEXT UNIQUE
);
CREATE INDEX IF NOT EXISTS idx_news_date ON news_evidence(date);
CREATE INDEX IF NOT EXISTS idx_news_topic ON news_evidence(topic);
CREATE TABLE IF NOT EXISTS raw_macro_vintage (
    series TEXT NOT NULL, date TEXT NOT NULL, realtime_start TEXT NOT NULL, value REAL,
    ingested_at TEXT,
    PRIMARY KEY (series, date, realtime_start)
);
CREATE TABLE IF NOT EXISTS event_calendar (
    date TEXT NOT NULL, event TEXT NOT NULL, ingested_at TEXT,
    PRIMARY KEY (date, event)
);
CREATE TABLE IF NOT EXISTS gdelt_events_daily (
    date TEXT PRIMARY KEY,          -- ngày file GDELT (UTC), dùng với lag 1 ngày
    n_events INTEGER, n_mentions INTEGER,
    tone_mean REAL, goldstein_mean REAL,
    conflict_share REAL,            -- tỷ trọng (theo mentions) sự kiện QuadClass 3-4 (xung đột)
    rus_usa_events INTEGER, rus_usa_conflict_share REAL,
    ingested_at TEXT
);
CREATE TABLE IF NOT EXISTS ingest_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_ts TEXT NOT NULL, source TEXT NOT NULL, table_name TEXT,
    rows INTEGER, ok INTEGER, error TEXT
);
CREATE TABLE IF NOT EXISTS unmatured_predictions (
    prediction_id TEXT PRIMARY KEY,
    ts_prediction_utc TEXT NOT NULL,
    ts_maturity_utc TEXT NOT NULL,
    base_price REAL NOT NULL,
    predicted_return REAL NOT NULL,
    actual_return REAL,
    is_matured INTEGER DEFAULT 0
);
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


@contextmanager
def get_conn() -> Iterator[sqlite3.Connection]:
    conn = sqlite3.connect(SQLITE_PATH)
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


# Bảng raw được gắn thêm cột `ingested_at` (thời điểm ghi gần nhất) để audit; lịch sử các lần chạy nằm ở `ingest_log`.
RAW_TABLES = ("raw_market_quotes", "raw_macro", "raw_gpr", "news_evidence")


def _ensure_column(conn: sqlite3.Connection, table: str, column: str, decl: str) -> None:
    cols = {r[1] for r in conn.execute(f"PRAGMA table_info({table})")}
    if column not in cols:
        conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {decl}")


def init_db() -> None:
    with get_conn() as conn:
        conn.executescript(SCHEMA)
        for t in RAW_TABLES:
            _ensure_column(conn, t, "ingested_at", "TEXT")


def log_ingest(source: str, table_name: str | None, rows: int, ok: bool, error: str | None = None) -> None:
    """Ghi một dòng vào ingest_log (audit: nguồn nào, lúc nào, bao nhiêu dòng, lỗi gì)."""
    init_db()
    with get_conn() as conn:
        conn.execute("INSERT INTO ingest_log (run_ts, source, table_name, rows, ok, error) VALUES (?, ?, ?, ?, ?, ?)",
                     (datetime.now(timezone.utc).isoformat(), source, table_name, rows, int(ok), error))


def upsert_df(df: pd.DataFrame, table: str) -> int:
    """Ghi DataFrame vào bảng với INSERT OR REPLACE (idempotent khi chạy lại)."""
    if df.empty:
        return 0
    init_db()
    df = df.copy()
    if "ingested_at" not in df.columns and (table in RAW_TABLES or table in (
            "raw_macro_vintage", "event_calendar", "gdelt_events_daily")):
        df["ingested_at"] = datetime.now(timezone.utc).isoformat()
    cols = list(df.columns)
    sql = f"INSERT OR REPLACE INTO {table} ({','.join(cols)}) VALUES ({','.join('?' * len(cols))})"
    rows = [tuple(None if pd.isna(v) else v for v in r) for r in df.itertuples(index=False)]
    with get_conn() as conn:
        conn.executemany(sql, rows)
    return len(rows)


def read_sql(query: str, params: tuple = ()) -> pd.DataFrame:
    init_db()
    with get_conn() as conn:
        return pd.read_sql_query(query, conn, params=params)

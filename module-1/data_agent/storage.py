"""Tầng lưu trữ Raw (SQLite): bảng giá thị trường, vĩ mô, GPR, tin tức, dự đoán chưa đáo hạn."""
from __future__ import annotations

import sqlite3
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
CREATE TABLE IF NOT EXISTS unmatured_predictions (
    prediction_id TEXT PRIMARY KEY,
    ts_prediction_utc TEXT NOT NULL,
    ts_maturity_utc TEXT NOT NULL,
    base_price REAL NOT NULL,
    predicted_return REAL NOT NULL,
    actual_return REAL,
    is_matured INTEGER DEFAULT 0
);
"""


@contextmanager
def get_conn() -> Iterator[sqlite3.Connection]:
    conn = sqlite3.connect(SQLITE_PATH)
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db() -> None:
    with get_conn() as conn:
        conn.executescript(SCHEMA)


def upsert_df(df: pd.DataFrame, table: str) -> int:
    """Ghi DataFrame vào bảng với INSERT OR REPLACE (idempotent khi chạy lại)."""
    if df.empty:
        return 0
    init_db()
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

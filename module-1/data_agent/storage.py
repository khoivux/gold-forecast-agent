"""Tầng lưu trữ (SQLite): dữ liệu thô (giá, vĩ mô, GPR, GDELT Events), bảng feature, dự đoán chưa đáo hạn."""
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
RAW_TABLES = ("raw_market_quotes", "raw_macro", "raw_gpr")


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


# Bảng feature: cùng nội dung với parquet Feature Store. Cột lấy theo DataFrame (bộ feature nằm ở concepts.yaml).
FEATURE_TABLE = "features_daily"


def replace_features(df: pd.DataFrame) -> int:
    """Thay toàn bộ bảng feature trong MỘT giao dịch: bên đọc thấy bản cũ hoặc bản mới, không thấy bản dở dang.

    `df` có cột `date`, `timestamp` và các cột số; NaN (nhãn phiên cuối) ghi thành NULL. Mỗi lần dựng lại
    toàn bộ lịch sử nên thay cả bảng, không upsert (nguồn sửa số cũ thì bảng đổi theo).
    """
    values = [c for c in df.columns if c not in ("date", "timestamp")]
    columns = ["date", "timestamp", *values, "built_at"]
    schema = ", ".join(['"date" TEXT PRIMARY KEY', '"timestamp" TEXT NOT NULL', *[f'"{c}" REAL' for c in values],
                        '"built_at" TEXT NOT NULL'])
    out = df[["date", "timestamp", *values]].copy()
    out["date"] = pd.to_datetime(out["date"]).dt.strftime("%Y-%m-%d")
    out["timestamp"] = out["timestamp"].map(lambda t: t.isoformat())
    out["built_at"] = datetime.now(timezone.utc).isoformat()
    rows = [tuple(None if pd.isna(v) else v for v in r) for r in out.itertuples(index=False)]
    names = ", ".join(f'"{c}"' for c in columns)
    init_db()
    with get_conn() as conn:
        conn.execute("BEGIN IMMEDIATE")  # sqlite3 không tự mở giao dịch trước lệnh DDL
        conn.execute(f"DROP TABLE IF EXISTS {FEATURE_TABLE}")
        conn.execute(f"CREATE TABLE {FEATURE_TABLE} ({schema})")
        conn.executemany(f"INSERT INTO {FEATURE_TABLE} ({names}) VALUES ({', '.join('?' * len(columns))})", rows)
    return len(rows)


def read_features() -> pd.DataFrame:
    """Đọc bảng feature: index `date`, cột `timestamp` (UTC), `gold_price`, feature, `target_return`, `built_at`."""
    df = read_sql(f"SELECT * FROM {FEATURE_TABLE} ORDER BY date")
    df["date"] = pd.to_datetime(df["date"])
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    return df.set_index("date")

"""Tầng lưu trữ: dữ liệu thô (giá, vĩ mô, GPR, GDELT Events), bảng feature, dự đoán chưa đáo hạn.

PostgreSQL khi có ``DATABASE_URL``, không thì SQLite. Câu lệnh gọi từ ngoài viết tham số bằng ``?`` cho cả hai.
"""
from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from contextlib import contextmanager
from typing import Iterator

import pandas as pd

from data_agent.config import DATABASE_URL, SQLITE_PATH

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
CREATE TABLE IF NOT EXISTS forecast_history (
    as_of TEXT PRIMARY KEY,          -- phiên làm mốc dự báo (dự báo cho phiên kế tiếp)
    generated_at TEXT, model_version TEXT, direction TEXT,
    expected_return REAL,            -- log return dự báo (P3)
    p1 REAL, p2 REAL, p3 REAL, sigma20 REAL, gold_price REAL, implied_price REAL,
    ci_low REAL, ci_high REAL, uncertainty REAL,
    drift_detected INTEGER, last_drift TEXT,
    contexts TEXT,                   -- JSON: concept, đóng góp, bằng chứng của phiên đó
    natural_language TEXT, llm_used INTEGER, data_source TEXT,
    origin TEXT,                     -- live | log_import (nhập từ forecast_log.csv, không có concept)
    actual_return REAL,              -- log return thật, điền khi phiên kế tiếp đã có giá
    saved_at TEXT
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


def is_postgres() -> bool:
    return DATABASE_URL.startswith(("postgresql://", "postgres://"))


class _PgConnection:
    """Cho psycopg cùng giao diện với sqlite3 ở phần dự án dùng (``execute``/``executemany`` với ``?``)."""

    def __init__(self, url: str):
        import psycopg

        self.raw = psycopg.connect(url, connect_timeout=10)

    def execute(self, sql: str, params: tuple = ()):
        if not params:
            return self.raw.execute(sql)
        return self.raw.execute(sql.replace("?", "%s"), params)

    def executemany(self, sql: str, rows: list) -> None:
        with self.raw.cursor() as cur:
            cur.executemany(sql.replace("?", "%s"), rows)

    def commit(self) -> None:
        self.raw.commit()

    def close(self) -> None:  # đóng khi chưa commit => PostgreSQL tự rollback
        self.raw.close()


@contextmanager
def get_conn() -> Iterator:
    if DATABASE_URL and not is_postgres():
        raise ValueError("DATABASE_URL phải bắt đầu bằng postgresql:// (để trống nếu dùng SQLite)")
    conn = _PgConnection(DATABASE_URL) if is_postgres() else sqlite3.connect(SQLITE_PATH)
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


# Bảng raw được gắn thêm cột `ingested_at` (thời điểm ghi gần nhất) để audit; lịch sử các lần chạy nằm ở `ingest_log`.
RAW_TABLES = ("raw_market_quotes", "raw_macro", "raw_gpr")


def _ensure_column(conn, table: str, column: str, decl: str) -> None:
    if is_postgres():
        conn.execute(f"ALTER TABLE {table} ADD COLUMN IF NOT EXISTS {column} {decl}")
        return
    cols = {r[1] for r in conn.execute(f"PRAGMA table_info({table})")}
    if column not in cols:
        conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {decl}")


def _pg_schema() -> str:
    """REAL của PostgreSQL chỉ 4 byte (REAL của SQLite là 8 byte) nên phải đổi sang DOUBLE PRECISION."""
    return (SCHEMA.replace("INTEGER PRIMARY KEY AUTOINCREMENT", "BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY")
            .replace(" REAL", " DOUBLE PRECISION"))


def init_db() -> None:
    with get_conn() as conn:
        if is_postgres():
            conn.execute(_pg_schema())
        else:
            conn.executescript(SCHEMA)
        for t in RAW_TABLES:
            _ensure_column(conn, t, "ingested_at", "TEXT")


def log_ingest(source: str, table_name: str | None, rows: int, ok: bool, error: str | None = None) -> None:
    """Ghi một dòng vào ingest_log (audit: nguồn nào, lúc nào, bao nhiêu dòng, lỗi gì)."""
    init_db()
    with get_conn() as conn:
        conn.execute("INSERT INTO ingest_log (run_ts, source, table_name, rows, ok, error) VALUES (?, ?, ?, ?, ?, ?)",
                     (datetime.now(timezone.utc).isoformat(), source, table_name, rows, int(ok), error))


# Khoá chính của các bảng ghi bằng upsert_df (PostgreSQL cần nêu rõ trong ON CONFLICT).
PRIMARY_KEYS = {
    "raw_market_quotes": ("date", "asset"), "raw_macro": ("date", "series"), "raw_gpr": ("date",),
    "raw_macro_vintage": ("series", "date", "realtime_start"), "event_calendar": ("date", "event"),
    "gdelt_events_daily": ("date",), "unmatured_predictions": ("prediction_id",),
}


def _upsert_sql(table: str, cols: list[str]) -> str:
    values = f"({','.join(cols)}) VALUES ({','.join('?' * len(cols))})"
    if not is_postgres():
        return f"INSERT OR REPLACE INTO {table} {values}"
    keys = PRIMARY_KEYS[table]
    updates = ", ".join(f"{c} = EXCLUDED.{c}" for c in cols if c not in keys)
    action = f"DO UPDATE SET {updates}" if updates else "DO NOTHING"
    return f"INSERT INTO {table} {values} ON CONFLICT ({', '.join(keys)}) {action}"


def upsert_df(df: pd.DataFrame, table: str) -> int:
    """Ghi DataFrame vào bảng, trùng khoá chính thì ghi đè (idempotent khi chạy lại)."""
    if df.empty:
        return 0
    init_db()
    df = df.copy()
    if "ingested_at" not in df.columns and (table in RAW_TABLES or table in (
            "raw_macro_vintage", "event_calendar", "gdelt_events_daily")):
        df["ingested_at"] = datetime.now(timezone.utc).isoformat()
    cols = list(df.columns)
    sql = _upsert_sql(table, cols)
    rows = [tuple(None if pd.isna(v) else v for v in r) for r in df.itertuples(index=False)]
    with get_conn() as conn:
        conn.executemany(sql, rows)
    return len(rows)


def read_sql(query: str, params: tuple = ()) -> pd.DataFrame:
    init_db()
    with get_conn() as conn:
        if is_postgres():
            cur = conn.execute(query, params)
            return pd.DataFrame.from_records(cur.fetchall(), columns=[c.name for c in cur.description],
                                             coerce_float=True)
        return pd.read_sql_query(query, conn, params=params)


def has_table(name: str) -> bool:
    query = ("SELECT 1 WHERE to_regclass(?) IS NOT NULL" if is_postgres()
             else "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?")
    with get_conn() as conn:
        return conn.execute(query, (name,)).fetchone() is not None


# Bảng feature: cùng nội dung với parquet Feature Store. Cột lấy theo DataFrame (bộ feature nằm ở concepts.yaml).
FEATURE_TABLE = "features_daily"


def replace_features(df: pd.DataFrame, built_at: str | None = None) -> int:
    """Thay toàn bộ bảng feature trong MỘT giao dịch: bên đọc thấy bản cũ hoặc bản mới, không thấy bản dở dang.

    `df` có cột `date`, `timestamp` và các cột số; NaN (nhãn phiên cuối) ghi thành NULL. Mỗi lần dựng lại
    toàn bộ lịch sử nên thay cả bảng, không upsert (nguồn sửa số cũ thì bảng đổi theo).
    """
    values = [c for c in df.columns if c not in ("date", "timestamp")]
    columns = ["date", "timestamp", *values, "built_at"]
    number = "DOUBLE PRECISION" if is_postgres() else "REAL"
    schema = ", ".join(['"date" TEXT PRIMARY KEY', '"timestamp" TEXT NOT NULL', *[f'"{c}" {number}' for c in values],
                        '"built_at" TEXT NOT NULL'])
    out = df[["date", "timestamp", *values]].copy()
    out["date"] = pd.to_datetime(out["date"]).dt.strftime("%Y-%m-%d")
    out["timestamp"] = out["timestamp"].map(lambda t: t if isinstance(t, str) else t.isoformat())
    out["built_at"] = built_at or datetime.now(timezone.utc).isoformat()
    rows = [tuple(None if pd.isna(v) else v for v in r) for r in out.itertuples(index=False)]
    names = ", ".join(f'"{c}"' for c in columns)
    init_db()
    with get_conn() as conn:
        if not is_postgres():
            conn.execute("BEGIN IMMEDIATE")  # sqlite3 không tự mở giao dịch trước lệnh DDL (psycopg thì có)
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

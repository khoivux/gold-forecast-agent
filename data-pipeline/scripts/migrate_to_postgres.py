"""Chép dữ liệu từ file SQLite sang PostgreSQL của ``DATABASE_URL`` (chạy một lần).

    python -m scripts.migrate_to_postgres

File SQLite chỉ được đọc. Bảng đích đã có dữ liệu thì dừng, không ghi đè.
"""
from __future__ import annotations

import sqlite3
import sys

import pandas as pd

from data_agent import storage


def main() -> None:
    if not storage.is_postgres():
        sys.exit("Chưa đặt DATABASE_URL=postgresql://... (trong data-pipeline/.env)")
    if not storage.SQLITE_PATH.exists():
        sys.exit(f"Không thấy {storage.SQLITE_PATH}")
    storage.init_db()
    tables = [*storage.PRIMARY_KEYS, "ingest_log"]
    filled = [t for t in tables if storage.read_sql(f"SELECT COUNT(*) AS n FROM {t}")["n"].iloc[0]]
    if filled or storage.has_table(storage.FEATURE_TABLE):
        sys.exit(f"PostgreSQL đã có dữ liệu ({filled or storage.FEATURE_TABLE}): không ghi đè")

    source = sqlite3.connect(storage.SQLITE_PATH.as_uri() + "?mode=ro", uri=True)
    try:
        existing = {r[0] for r in source.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
        for table in tables:
            if table not in existing:
                continue
            cur = source.execute(f"SELECT * FROM {table}" + (" ORDER BY id" if table == "ingest_log" else ""))
            cols = [c[0] for c in cur.description]
            rows = cur.fetchall()
            if table == "ingest_log":  # id do PostgreSQL tự đánh
                cols, rows = cols[1:], [r[1:] for r in rows]
            if rows:
                with storage.get_conn() as conn:
                    conn.executemany(f"INSERT INTO {table} ({','.join(cols)}) VALUES ({','.join('?' * len(cols))})", rows)
            print(f"{table}: {len(rows)} dòng")
        if storage.FEATURE_TABLE in existing:
            feats = pd.read_sql_query(f"SELECT * FROM {storage.FEATURE_TABLE} ORDER BY date", source)
            built_at = str(feats.pop("built_at").max())
            print(f"{storage.FEATURE_TABLE}: {storage.replace_features(feats, built_at)} dòng")
    finally:
        source.close()


if __name__ == "__main__":
    main()

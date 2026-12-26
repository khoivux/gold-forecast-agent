"""Database của data-pipeline (chỉ đọc): PostgreSQL nếu data-pipeline dùng ``DATABASE_URL``, không thì file SQLite.

Thứ tự chọn nguồn: tham số ``path`` → biến ``M1_DB_PATH`` → biến ``DATABASE_URL`` → ``DATABASE_URL`` trong
``data-pipeline/.env`` (để M3 đọc đúng nơi M1 đang ghi) → ``data.live_db`` trong ``data.yaml``.
"""

from __future__ import annotations

import os
import sqlite3
from pathlib import Path

import pandas as pd

from final.data_config import FINAL, load_config

M1_ENV = FINAL.parent.parent / "data-pipeline" / ".env"


def _env_file_url() -> str:
    if not M1_ENV.exists():
        return ""
    for line in M1_ENV.read_text(encoding="utf-8-sig").splitlines():
        key, _, value = line.partition("=")
        if key.strip() == "DATABASE_URL":
            return value.strip().strip("\"'")
    return ""


def source(path: Path | str | None = None) -> str | Path:
    """Chuỗi ``postgresql://...`` hoặc đường dẫn file SQLite."""
    path = path or os.environ.get("M1_DB_PATH")
    if not path:
        url = os.environ.get("DATABASE_URL", "").strip() or _env_file_url()
        if url:
            return url
    return Path(path or FINAL / load_config()["data"]["live_db"]).resolve()


def read(src: str | Path, table: str, query: str, params: tuple = ()) -> pd.DataFrame | None:
    """Chạy ``query`` (tham số viết ``?``) ở chế độ chỉ đọc; None nếu chưa có ``table``.

    File SQLite không tồn tại => FileNotFoundError (không tạo database rỗng).
    """
    if isinstance(src, str):
        import psycopg

        with psycopg.connect(src, connect_timeout=10) as conn:
            conn.read_only = True
            if conn.execute("SELECT to_regclass(%s)", (table,)).fetchone()[0] is None:
                return None
            cur = conn.execute(query.replace("?", "%s"), params or None)
            return pd.DataFrame.from_records(cur.fetchall(), columns=[c.name for c in cur.description],
                                             coerce_float=True)
    if not src.exists():
        raise FileNotFoundError(f"không thấy database của data-pipeline: {src} (chạy python -m scripts.backfill trong "
                                "data-pipeline, hoặc đặt M1_DB_PATH)")
    connection = sqlite3.connect(src.as_uri() + "?mode=ro", uri=True)
    try:
        found = connection.execute("SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?", (table,))
        if found.fetchone() is None:
            return None
        return pd.read_sql_query(query, connection, params=params)
    finally:
        connection.close()

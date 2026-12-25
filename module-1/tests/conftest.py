"""Cô lập CSDL: test không được ghi vào CSDL thật (SQLite trong data/raw hoặc PostgreSQL của DATABASE_URL).

Mặc định chạy trên SQLite tạm. Đặt ``TEST_DATABASE_URL`` để chạy cùng bộ test trên PostgreSQL (mỗi test một schema).
"""
from __future__ import annotations

import os
import uuid

import pytest

from data_agent import storage


@pytest.fixture(autouse=True)
def _no_model_call(monkeypatch):
    """Test không được gọi server module-3 đang chạy trên máy (bật lại trong test của ``model_client``)."""
    from data_agent import config

    monkeypatch.setattr(config, "MODEL_RETRAIN_ON_UPDATE", False)


@pytest.fixture(autouse=True)
def _isolated_db(tmp_path, monkeypatch):
    monkeypatch.setattr(storage, "SQLITE_PATH", tmp_path / "test.sqlite")
    url = os.getenv("TEST_DATABASE_URL", "").strip()
    if not url:
        monkeypatch.setattr(storage, "DATABASE_URL", "")
        yield
        return
    import psycopg

    schema = f"t_{uuid.uuid4().hex}"
    with psycopg.connect(url, autocommit=True) as conn:
        conn.execute(f"CREATE SCHEMA {schema}")
    monkeypatch.setattr(storage, "DATABASE_URL", f"{url}?options=-csearch_path%3D{schema}")
    yield
    with psycopg.connect(url, autocommit=True) as conn:
        conn.execute(f"DROP SCHEMA {schema} CASCADE")

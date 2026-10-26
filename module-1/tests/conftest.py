"""Cô lập SQLite: test không được ghi vào CSDL thật (data/raw/market_quotes_raw.sqlite)."""
from __future__ import annotations

import pytest

from data_agent import storage


@pytest.fixture(autouse=True)
def _isolated_sqlite(tmp_path, monkeypatch):
    monkeypatch.setattr(storage, "SQLITE_PATH", tmp_path / "test.sqlite")

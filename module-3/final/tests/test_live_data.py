"""Dữ liệu sống đọc từ database của module-1: đúng schema, đúng giá trị, báo lỗi rõ khi thiếu."""

from __future__ import annotations

import os
import sqlite3
import uuid

import numpy as np
import pytest

from final.data_pipeline.snapshot import load_snapshot
from final.experiment.config import load_experiment
from final.experiment.data import Dataset, read_live


@pytest.fixture(scope="module")
def config() -> dict:
    """Cấu hình thật."""
    return load_experiment()


def _write_m1_db(path, config) -> None:
    """Ghi snapshot thành bảng ``features_daily`` đúng schema module-1 (``data_agent/storage.py``)."""
    gold, features, _ = load_snapshot(config["data"]["snapshot"])
    table = features.loc[config["data"]["start"]:].copy()
    days = [str(d.date()) for d in table.index]
    table.insert(0, "gold_price", gold["gold_price"].reindex(table.index))
    table.insert(0, "timestamp", [f"{d}T22:00:00+00:00" for d in days])
    table.insert(0, "date", days)
    table["built_at"] = "2026-11-07T05:30:00+00:00"
    connection = sqlite3.connect(path)
    table.iloc[::-1].to_sql("features_daily", connection, index=False)  # ghi ngược: bên đọc phải tự sắp theo ngày
    connection.close()


def test_live_db_gives_same_dataset_as_snapshot(config, tmp_path, monkeypatch):
    path = tmp_path / "thu muc co khoang trang" / "m1.sqlite"
    path.parent.mkdir()
    _write_m1_db(path, config)
    monkeypatch.setenv("M1_DB_PATH", str(path))
    frame = read_live()
    live, stored = Dataset.from_frame(frame, config, "dữ liệu sống"), Dataset.load(config)
    assert live.dates.equals(stored.dates) and live.feature_names == stored.feature_names
    np.testing.assert_allclose(live.X_raw, stored.X_raw, rtol=1e-12)
    np.testing.assert_allclose(live.y, stored.y, rtol=1e-12, equal_nan=True)
    assert np.isnan(live.y[-1]) and frame.attrs["built_at"] == "2026-11-07T05:30:00+00:00"
    gold, _, _ = load_snapshot(config["data"]["snapshot"])
    np.testing.assert_allclose(frame["gold_price"], gold["gold_price"].reindex(frame.index), rtol=1e-12)


def test_live_db_errors_are_explicit(tmp_path):
    with pytest.raises(FileNotFoundError, match="M1_DB_PATH"):
        read_live(tmp_path / "khong-co.sqlite")
    assert not (tmp_path / "khong-co.sqlite").exists()          # chỉ đọc: không tạo database rỗng
    empty = tmp_path / "rong.sqlite"
    sqlite3.connect(empty).close()
    with pytest.raises(ValueError, match="features_daily"):
        read_live(empty)


@pytest.mark.skipif(not os.environ.get("TEST_DATABASE_URL"), reason="cần PostgreSQL: đặt TEST_DATABASE_URL")
def test_live_db_postgres_matches_sqlite(config, tmp_path, monkeypatch):
    import psycopg

    path = tmp_path / "m1.sqlite"
    _write_m1_db(path, config)
    expected = read_live(path)
    url, schema = os.environ["TEST_DATABASE_URL"], f"t_{uuid.uuid4().hex}"
    columns = ["gold_price", *expected.columns.drop("gold_price")]
    ddl = ", ".join(['"date" TEXT PRIMARY KEY', *[f'"{c}" DOUBLE PRECISION' for c in columns], '"built_at" TEXT'])
    rows = [(str(day.date()), *[None if np.isnan(v) else float(v) for v in values], expected.attrs["built_at"])
            for day, values in zip(expected.index, expected[columns].to_numpy())]
    with psycopg.connect(url, autocommit=True) as conn:
        conn.execute(f"CREATE SCHEMA {schema}")
        try:
            conn.execute(f"CREATE TABLE {schema}.features_daily ({ddl})")
            with conn.cursor() as cur:
                cur.executemany(f"INSERT INTO {schema}.features_daily VALUES ({', '.join(['%s'] * len(rows[0]))})", rows)
            monkeypatch.delenv("M1_DB_PATH", raising=False)
            monkeypatch.setenv("DATABASE_URL", f"{url}?options=-csearch_path%3D{schema}")
            frame = read_live()
            assert frame.index.equals(expected.index) and frame.attrs["built_at"] == expected.attrs["built_at"]
            np.testing.assert_array_equal(frame[columns].to_numpy(), expected[columns].to_numpy())
        finally:
            conn.execute(f"DROP SCHEMA {schema} CASCADE")

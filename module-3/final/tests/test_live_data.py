"""Dữ liệu sống đọc từ database của module-1: đúng schema, đúng giá trị, báo lỗi rõ khi thiếu."""

from __future__ import annotations

import sqlite3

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

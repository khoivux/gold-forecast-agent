"""Test pipeline: Quality Gate, giữ bản cũ khi fail, nhãn đáo hạn theo phiên."""
from __future__ import annotations

import asyncio
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import pytest

from data_agent import cleaner, config, labels
from data_agent.quality import QualityGateError, check_features, check_staleness
from data_agent.storage import get_conn, init_db, read_sql, upsert_df
from features import builder
from tests.helpers import raw_series


def _features() -> pd.DataFrame:
    return builder.build_feature_matrix(cleaner.align(raw_series()))


def test_quality_gate_flags_missing_value_and_roll_gap():
    f = _features()
    assert check_features(f).passed
    bad = f.copy()
    bad.loc[bad.index[-1], "cftc_net"] = np.nan
    assert any("cftc_net" in i for i in check_features(bad).issues)
    gap = f.copy()
    gap.loc[gap.index[50], "ret_1"] = 0.35
    assert any("roll-gap" in i for i in check_features(gap).issues)


def test_quality_gate_flags_dead_source():
    """ffill không giới hạn nên nguồn ngừng cập nhật phải bị gate chặn theo hạn riêng từng nguồn."""
    raw = raw_series()
    last = raw["gold_price"].index[-1]
    assert check_staleness(raw, last).passed
    raw["effr"] = raw["effr"].loc[: last - pd.Timedelta(days=10)]
    raw["gpr"] = raw["gpr"].loc[: last - pd.Timedelta(days=10)]  # GPR được phép 14 ngày
    issues = check_staleness(raw, last).issues
    assert any(i.startswith("effr") for i in issues) and not any(i.startswith("gpr:") for i in issues)


def test_rebuild_blocked_by_gate_keeps_old_parquet(monkeypatch, tmp_path):
    raw = raw_series()
    raw["dxy"] = raw["dxy"].iloc[:-30]  # nguồn chết
    monkeypatch.setattr(builder, "load_raw_series", lambda: raw)
    monkeypatch.setattr(builder, "load_gld_close", lambda: pd.Series(dtype=float))
    monkeypatch.setattr(config, "M3_EXPORT_DIR", tmp_path / "m3")
    out = tmp_path / "fs.parquet"
    out.write_text("old")
    monkeypatch.setattr(config, "FEATURE_STORE_PATH", out)
    with pytest.raises(QualityGateError, match="dxy"):
        builder.rebuild_feature_store()
    assert out.read_text() == "old" and not (tmp_path / "m3").exists()


def test_missing_source_blocks_publish(monkeypatch):
    raw = raw_series()
    raw["gld_tonnes"] = raw["gld_tonnes"].iloc[:0]
    monkeypatch.setattr(builder, "load_raw_series", lambda: raw)
    with pytest.raises(QualityGateError, match="gld_tonnes"):
        builder.rebuild_feature_store()


def test_matured_label_is_log_return(monkeypatch):
    monkeypatch.setattr(config, "M3_CONTINUAL_URL", "")
    init_db()
    upsert_df(pd.DataFrame({"date": ["2024-01-03"], "asset": ["gold"], "close": [2100.0]}), "raw_market_quotes")
    with get_conn() as conn:
        conn.execute("INSERT INTO unmatured_predictions (prediction_id, ts_prediction_utc, ts_maturity_utc, "
                     "base_price, predicted_return) VALUES ('p', '2024-01-02T22:00:00+00:00', "
                     "'2024-01-03T22:00:00+00:00', 2000.0, 0.01)")
    assert asyncio.run(labels.process_matured_predictions()) == 1
    actual = read_sql("SELECT actual_return FROM unmatured_predictions")["actual_return"].iloc[0]
    assert actual == pytest.approx(np.log(2100 / 2000))


@pytest.mark.parametrize("now, expected", [
    ("2026-10-09T21:30:00", "2026-10-12T21:00:00+00:00"),   # thứ Sáu sau chốt -> thứ Hai
    ("2026-10-12T14:00:00", "2026-10-12T21:00:00+00:00"),   # thứ Hai trước chốt, tham chiếu phiên thứ Sáu
    ("2026-10-07T21:30:00", "2026-10-08T21:00:00+00:00"),
])
def test_next_maturity_matches_session_target(now, expected):
    got = labels.next_maturity_utc(datetime.fromisoformat(now).replace(tzinfo=timezone.utc))
    assert got.isoformat() == expected

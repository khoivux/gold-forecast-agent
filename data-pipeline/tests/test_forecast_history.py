"""Lịch sử dự báo: lưu từ JSON của ocl-xai, điền kết quả thật, không mất dữ liệu khi chạy lại."""
from __future__ import annotations

import json

import pandas as pd
import pytest

from data_agent import forecast_history as fh
from data_agent import storage


def payload(as_of="2026-12-03", log_return=0.001, text="Giải thích"):
    return {
        "as_of": as_of, "generated_at": "2026-12-04T05:00:00+00:00", "champion_model": "sgd_p3",
        "drift_detected": False, "drift": {"last_event": {"date": "2025-06-03"}},
        "forecast": {"log_return": log_return, "sigma20": 0.02, "gold_price": 3700.0, "implied_price": 3703.7},
        "forecasts": {"p1": 0.0002, "p2": 0.0003, "p3": log_return},
        "explanation": {"prediction": {"model_version": "sgd_p3", "direction": "bullish", "log_return": log_return,
                                       "confidence_interval_95": [-0.03, 0.03]},
                        "contexts": [{"name": "Market Momentum", "share_pct": 40.0}], "uncertainty": 0.97},
        "natural_language": text, "llm_used": False, "data": {"source": "data-pipeline features_daily"},
    }


def features(rows):
    storage.replace_features(pd.DataFrame(
        [{"date": d, "timestamp": pd.Timestamp(d, tz="UTC"), "gold_price": 3700.0, "target_return": t}
         for d, t in rows]))


def test_save_reads_back_all_fields():
    fh.save(fh.record_from_payload(payload()))
    row = fh.read_history().iloc[0]
    assert (row["as_of"], row["direction"], row["model_version"]) == ("2026-12-03", "bullish", "sgd_p3")
    assert row["p3"] == pytest.approx(0.001) and (row["ci_low"], row["ci_high"]) == (-0.03, 0.03)
    assert json.loads(row["contexts"])[0]["name"] == "Market Momentum"
    assert row["last_drift"] == "2025-06-03" and row["origin"] == "live" and pd.isna(row["actual_return"])


def test_same_session_is_replaced_not_duplicated():
    fh.save(fh.record_from_payload(payload(text="bản 1")))
    fh.save(fh.record_from_payload(payload(text="bản 2")))
    history = fh.read_history()
    assert len(history) == 1 and history["natural_language"].iloc[0] == "bản 2"


def test_actual_return_is_filled_once_and_kept_on_resave():
    fh.save(fh.record_from_payload(payload("2026-12-02", 0.001)))
    fh.save(fh.record_from_payload(payload("2026-12-03", -0.002)))
    features([("2026-12-02", 0.0245), ("2026-12-03", float("nan"))])   # 03/12 chưa có giá phiên sau
    assert fh.fill_actuals() == 1
    history = fh.read_history().set_index("as_of")
    assert history.loc["2026-12-02", "actual_return"] == pytest.approx(0.0245) and history.loc["2026-12-02", "hit"] == 1
    assert pd.isna(history.loc["2026-12-03", "actual_return"]) and pd.isna(history.loc["2026-12-03", "hit"])
    fh.save(fh.record_from_payload(payload("2026-12-02", 0.001, "chạy lại")))   # lưu lại phiên đã có kết quả
    assert fh.read_history().set_index("as_of").loc["2026-12-02", "actual_return"] == pytest.approx(0.0245)
    assert fh.fill_actuals() == 0


def test_wrong_direction_is_a_miss():
    fh.save(fh.record_from_payload(payload("2026-12-02", 0.001)))
    features([("2026-12-02", -0.01), ("2026-12-03", float("nan"))])
    fh.fill_actuals()
    assert fh.read_history()["hit"].iloc[0] == 0


def test_fill_without_feature_table_is_harmless():
    fh.save(fh.record_from_payload(payload()))
    assert fh.fill_actuals() == 0


def test_import_log_keeps_existing_live_rows(tmp_path):
    fh.save(fh.record_from_payload(payload("2026-12-03", 0.001)))
    path = tmp_path / "forecast_log.csv"
    pd.DataFrame([
        {"as_of": "2026-12-02", "generated_at": "g", "p1": 0.1, "p2": 0.2, "p3": -0.3, "sigma20": 0.02,
         "gold_price": 3679.5, "drift_detected": False, "last_drift": "2025-06-03", "feature_warning": True},
        {"as_of": "2026-12-03", "generated_at": "g", "p1": 9.0, "p2": 9.0, "p3": 9.0, "sigma20": 0.02,
         "gold_price": 1.0, "drift_detected": False, "last_drift": None, "feature_warning": True},
    ]).to_csv(path, index=False)
    assert fh.import_log(path) == 2
    history = fh.read_history().set_index("as_of")
    assert history.loc["2026-12-02", "origin"] == "log_import" and history.loc["2026-12-02", "direction"] == "bearish"
    assert history.loc["2026-12-03", "origin"] == "live" and history.loc["2026-12-03", "p3"] == pytest.approx(0.001)


def test_save_latest_requires_forecast_file(tmp_path):
    with pytest.raises(FileNotFoundError, match="forecast_xai"):
        fh.save_latest(tmp_path / "missing.json")
    path = tmp_path / "forecast_xai_latest.json"
    path.write_text(json.dumps(payload()), encoding="utf-8")
    assert fh.save_latest(path) == "2026-12-03"

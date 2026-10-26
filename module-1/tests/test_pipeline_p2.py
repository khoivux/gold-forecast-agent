"""Test P2: lịch sự kiện, CPI vintage, GDELT Events, manifest/phiên bản, export cho M2."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from data_agent import cleaner, config
from data_agent.collector import parse_fomc_dates
from data_agent.gdelt_events import summarize_events
from data_agent.storage import log_ingest, read_sql, upsert_df
from features import builder
from features.export import export_for_m2
from tests.test_pipeline_p0 import _panel, no_news  # noqa: F401


def test_parse_fomc_current_and_cross_month():
    html = ("<p>2024 FOMC Meetings</p> January 30-31 Statement: PDF Minutes (Released February 21, 2024) "
            "Apr/May 30-1 Statement: PDF Minutes (Released May 22, 2024) November 6-7 <p>2023 FOMC Meetings</p>")
    assert parse_fomc_dates(html, 2024) == ["2024-01-31", "2024-05-01", "2024-11-07"]  # không lấy ngày "Released"


def test_parse_fomc_historical_excludes_conference_calls():
    html = ("January 9 Conference Call - 2008 Statement  January 29-30 Meeting - 2008 Beige Book "
            "March 10 Conference Call - 2008 March 18 Meeting - 2008")
    assert parse_fomc_dates(html, 2008) == ["2008-01-30", "2008-03-18"]


def test_calendar_features_days_to_next_and_flags(monkeypatch):
    cal = pd.DataFrame({"date": ["2024-01-31", "2024-02-13", "2024-03-20"], "event": ["fomc", "cpi", "fomc"]})
    monkeypatch.setattr(cleaner, "read_sql", lambda *a, **k: cal)
    idx = pd.DatetimeIndex(["2024-01-30", "2024-01-31", "2024-02-01", "2024-03-21"])
    f = cleaner.load_calendar_features(idx)
    assert f["is_fomc_day"].tolist() == [0, 1, 0, 0]
    assert f["days_to_next_event"].iloc[:3].tolist() == [1, 0, 12]
    assert np.isnan(f["days_to_next_event"].iloc[3])  # ngoài phạm vi lịch => NaN, không bịa


def test_cpi_uses_real_publication_date_from_vintage(monkeypatch):
    raw = pd.DataFrame({"date": ["2024-01-01"], "series": "cpi", "value": [300.0]})
    vint = pd.DataFrame({"series": ["cpi"], "date": ["2024-01-01"], "realtime_start": ["2024-02-13"]})
    monkeypatch.setattr(cleaner, "read_sql", lambda q, *a, **k: vint if "vintage" in q else raw)
    idx = pd.bdate_range("2024-02-01", "2024-02-20")
    out = cleaner.load_macro_point_in_time(idx)["cpi"]
    assert out.loc["2024-02-12"] != out.loc["2024-02-12"]      # NaN trước ngày công bố (lag 45d cũ sẽ trễ hơn)
    assert out.loc["2024-02-13"] == 300.0


def test_summarize_gdelt_events_weights_and_rus_usa():
    raw = pd.DataFrame({
        "actor1_country": ["RUS", "USA", "FRA"], "actor2_country": ["USA", "RUS", "DEU"],
        "quad_class": [4, 1, 3], "goldstein": [-8.0, 3.0, -2.0], "mentions": [10, 10, 20], "avg_tone": [-6.0, 2.0, -4.0]})
    s = summarize_events(raw)
    assert s["n_events"] == 3 and s["rus_usa_events"] == 2
    assert s["conflict_share"] == pytest.approx(30 / 40)
    assert s["rus_usa_conflict_share"] == pytest.approx(0.5)
    assert s["tone_mean"] == pytest.approx((-60 + 20 - 80) / 40)


def test_ingest_log_and_ingested_at_columns():
    upsert_df(pd.DataFrame({"date": ["2024-01-02"], "series": ["us10y"], "value": [4.0]}), "raw_macro")
    log_ingest("raw_macro", "raw_macro", 1, False, "boom")
    assert read_sql("SELECT ingested_at FROM raw_macro")["ingested_at"].notna().all()
    row = read_sql("SELECT source, rows, ok, error FROM ingest_log").iloc[0]
    assert (row["source"], row["ok"], row["error"]) == ("raw_macro", 0, "boom")


def test_manifest_and_versioned_parquet(no_news, monkeypatch, tmp_path):  # noqa: F811
    monkeypatch.setattr(config, "FEATURE_STORE_PATH", tmp_path / "fs.parquet")
    monkeypatch.setattr(config, "PROCESSED_DIR", tmp_path)
    feats = builder.build_feature_matrix(_panel())
    builder.write_feature_store(feats)
    m = json.loads((tmp_path / "features_manifest.json").read_text(encoding="utf-8"))
    assert m["rows"] == len(feats) and "gold_return_24h" in m["model_features"]
    assert "date" not in m["model_features"] and "dxy_level" not in m["model_features"]
    assert "dxy_level" in m["evidence_columns"] and "vix_level" in m["model_features"]
    assert len(list((tmp_path / "versions").glob("*.parquet"))) == 1


def test_export_uses_agents_md_names(no_news):  # noqa: F811
    out = export_for_m2(builder.build_feature_matrix(_panel()))
    assert {"timestamp", "gold_price", "target_return"} <= set(out.columns)
    assert not {"timestamp_utc", "gold_close", "target_return_next_24h"} & set(out.columns)
    assert "vix_level" in out.columns and "dxy_level" in out.columns

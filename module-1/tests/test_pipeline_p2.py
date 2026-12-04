"""Test: parser nguồn dữ liệu, ingest log, manifest/phiên bản, file bàn giao M3."""
from __future__ import annotations

import io
import json
import zipfile

import numpy as np
import pandas as pd
import pytest

from data_agent import cleaner, collector, config
from data_agent.collector import parse_fomc_dates
from data_agent.gdelt_events import summarize_events
from data_agent.storage import log_ingest, read_features, read_sql, replace_features, upsert_df
from features import builder, formulas
from features.export import export_for_m3
from tests.helpers import raw_series


def test_parse_fomc_current_and_cross_month():
    html = ("<p>2024 FOMC Meetings</p> January 30-31 Statement: PDF Minutes (Released February 21, 2024) "
            "Apr/May 30-1 Statement: PDF Minutes (Released May 22, 2024) November 6-7 <p>2023 FOMC Meetings</p>")
    assert parse_fomc_dates(html, 2024) == ["2024-01-31", "2024-05-01", "2024-11-07"]  # không lấy ngày "Released"


def test_parse_fomc_historical_excludes_conference_calls():
    html = ("January 9 Conference Call - 2008 Statement  January 29-30 Meeting - 2008 Beige Book "
            "March 10 Conference Call - 2008 March 18 Meeting - 2008")
    assert parse_fomc_dates(html, 2008) == ["2008-01-30", "2008-03-18"]


def test_summarize_gdelt_events_weights_and_rus_usa():
    raw = pd.DataFrame({
        "actor1_country": ["RUS", "USA", "FRA"], "actor2_country": ["USA", "RUS", "DEU"],
        "quad_class": [4, 1, 3], "goldstein": [-8.0, 3.0, -2.0], "mentions": [10, 10, 20], "avg_tone": [-6.0, 2.0, -4.0]})
    s = summarize_events(raw)
    assert s["n_events"] == 3 and s["rus_usa_events"] == 2
    assert s["conflict_share"] == pytest.approx(30 / 40)
    assert s["rus_usa_conflict_share"] == pytest.approx(0.5)
    assert s["tone_mean"] == pytest.approx((-60 + 20 - 80) / 40)


def test_nyfed_effr_keeps_only_effr_rows(monkeypatch):
    csv = b"Effective Date,Rate Type,Rate (%)\n01/03/2024,EFFR,5.33\n01/03/2024,OBFR,5.31\n01/02/2024,EFFR,5.32\n"
    monkeypatch.setattr(collector, "_http_get", lambda *a, **k: csv)
    out = collector.fetch_nyfed_effr("2024-01-01")
    assert out.values.tolist() == [["2024-01-02", "effr", 5.32], ["2024-01-03", "effr", 5.33]]


def test_gld_tonnes_skips_holiday_rows(monkeypatch):
    buf = io.BytesIO()
    pd.DataFrame({"Date": ["02-Jan-2024", "01-Jan-2024", "03-Jan-2024"],
                  "Tonnes of Gold": [879.1, "HOLIDAY", 0]}).to_excel(
        buf, sheet_name="US GLD Historical Archive", index=False)
    monkeypatch.setattr(collector, "_http_get", lambda *a, **k: buf.getvalue())
    assert collector.fetch_gld_tonnes().values.tolist() == [["2024-01-02", "gld_tonnes", 879.1]]


def test_cftc_net_over_open_interest_and_user_agent(monkeypatch):
    table = pd.DataFrame({
        "CFTC Contract Market Code": ["088691", "084691"], "As of Date in Form YYYY-MM-DD": ["2024-01-02"] * 2,
        "Noncommercial Positions-Long (All)": [300, 1], "Noncommercial Positions-Short (All)": [100, 0],
        "Open Interest (All)": [400, 1]})
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("annual.txt", table.to_csv(index=False))
    agents = []

    def fake(url, user_agent="Mozilla/5.0", timeout=60):
        agents.append(user_agent)
        return buf.getvalue()

    monkeypatch.setattr(collector, "_http_get", fake)
    out = collector.fetch_cftc_net("2024-03-01")  # lùi BUFFER_DAYS vẫn trong 2024
    assert out.iloc[0].tolist() == ["2024-01-02", "cftc_net", 0.5]
    assert set(agents) == {config.CFTC_USER_AGENT}


def test_fred_failure_falls_back_to_treasury(monkeypatch):
    curves = {"nominal": pd.DataFrame({"2 Yr": [4.3], "10 Yr": [4.0]}, index=pd.DatetimeIndex(["2024-01-02"])),
              "real": pd.DataFrame({"10 YR": [1.75]}, index=pd.DatetimeIndex(["2024-01-02"]))}
    monkeypatch.setattr(collector, "_treasury_curve", lambda curve, start: curves[curve])
    monkeypatch.setattr(config, "FRED_API_KEY", "")
    failed: list[str] = []
    out = collector.fetch_fred_series("2024-01-01", failed).set_index("series")["value"]
    assert out["us02y"] == 4.3 and out["tips_real_yield"] == 1.75 and out["breakeven_10y"] == 2.25
    assert "DGS10" in failed and "DGS2" not in failed


def test_market_quotes_drop_todays_unfinished_bar(monkeypatch):
    import sys
    import types

    today = pd.Timestamp.now(tz=config.SESSION_TZ).tz_localize(None).normalize()
    idx = pd.DatetimeIndex([today - pd.Timedelta(days=3), today], name="Date")
    cols = pd.MultiIndex.from_product([list(config.MARKET_TICKERS), ["Open", "High", "Low", "Close", "Volume"]])
    frame = pd.DataFrame(1.0, index=idx, columns=cols)
    monkeypatch.setitem(sys.modules, "yfinance", types.SimpleNamespace(download=lambda *a, **k: frame))
    out = collector.fetch_market_quotes("2024-01-01")
    assert set(out["date"]) == {idx[0].strftime("%Y-%m-%d")}


def test_ingest_log_and_ingested_at_columns():
    upsert_df(pd.DataFrame({"date": ["2024-01-02"], "series": ["us10y"], "value": [4.0]}), "raw_macro")
    log_ingest("raw_macro", "raw_macro", 1, False, "boom")
    assert read_sql("SELECT ingested_at FROM raw_macro")["ingested_at"].notna().all()
    row = read_sql("SELECT source, rows, ok, error FROM ingest_log").iloc[0]
    assert (row["source"], row["ok"], row["error"]) == ("raw_macro", 0, "boom")


def test_load_raw_series_reads_every_panel_source():
    upsert_df(pd.DataFrame({"date": ["2024-01-02"], "asset": ["gold"], "close": [2064.4000244]}), "raw_market_quotes")
    upsert_df(pd.DataFrame({"date": ["2024-01-02"], "series": ["gld_tonnes"], "value": [879.1]}), "raw_macro")
    raw = cleaner.load_raw_series()
    assert set(raw) == set(config.PANEL_SOURCES)
    assert raw["gold_price"].iloc[0] == 2064.400024 and raw["gld_tonnes"].iloc[0] == 879.1  # làm tròn 6 chữ số
    assert raw["effr"].empty


def test_manifest_and_versioned_parquet(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "FEATURE_STORE_PATH", tmp_path / "fs.parquet")
    monkeypatch.setattr(config, "PROCESSED_DIR", tmp_path)
    feats = builder.build_feature_matrix(cleaner.align(raw_series()))
    builder.write_feature_store(feats)
    m = json.loads((tmp_path / "features_manifest.json").read_text(encoding="utf-8"))
    assert m["rows"] == len(feats) and m["model_features"] == formulas.feature_names()
    assert m["target"] == "target_return" and len(m["concepts"]) == 10
    stored = pd.read_parquet(tmp_path / "fs.parquet")
    assert list(stored.columns) == ["date", "timestamp", "gold_price", *formulas.feature_names(), "target_return"]
    assert len(list((tmp_path / "versions").glob("*.parquet"))) == 1


def test_feature_table_matches_parquet_and_is_replaced(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "FEATURE_STORE_PATH", tmp_path / "fs.parquet")
    monkeypatch.setattr(config, "PROCESSED_DIR", tmp_path)
    feats = builder.build_feature_matrix(cleaner.align(raw_series()))
    builder.write_feature_store(feats)
    stored = read_features()
    expected = pd.read_parquet(tmp_path / "fs.parquet")
    assert list(stored.columns) == ["timestamp", "gold_price", *formulas.feature_names(), "target_return", "built_at"]
    assert list(stored.index) == list(expected["date"]) and list(stored["timestamp"]) == list(expected["timestamp"])
    numeric = ["gold_price", *formulas.feature_names(), "target_return"]
    np.testing.assert_array_equal(stored[numeric].to_numpy(float), expected[numeric].to_numpy(float))
    assert np.isnan(stored["target_return"].iloc[-1])

    builder.write_feature_store(feats.iloc[:-5])  # thay cả bảng, không còn dòng của lần trước
    assert len(read_features()) == len(feats) - 5


def test_feature_table_keeps_old_rows_when_write_fails(monkeypatch, tmp_path):
    feats = builder.build_feature_matrix(cleaner.align(raw_series())).reset_index()
    replace_features(feats)
    broken = pd.concat([feats, feats.tail(1)])  # trùng khoá `date` => lỗi giữa chừng
    with pytest.raises(Exception, match="(?i)unique"):
        replace_features(broken)
    assert len(read_features()) == len(feats)


def test_export_for_m3_format(tmp_path):
    """Đúng cách M3 đọc: index `timestamp`, 21 feature + target, dòng cuối nhãn trống."""
    panel = cleaner.align(raw_series())
    feats = builder.build_feature_matrix(panel)
    paths = export_for_m3(feats, panel, tmp_path)
    read = lambda p: pd.read_csv(p, parse_dates=["timestamp"], index_col="timestamp")  # noqa: E731
    out, gold = read(paths["features"]), read(paths["gold"])
    assert list(out.columns) == [*formulas.feature_names(), "target_return"]
    assert list(gold.columns) == list(config.PANEL_SOURCES)
    assert not out[formulas.feature_names()].isna().any().any() and (out["vol_20"] > 0).all()
    assert np.isnan(out["target_return"].iloc[-1]) and out["target_return"].iloc[:-1].notna().all()
    assert paths["features"].name == "features_daily.csv" and paths["gold"].name == "gold_daily.csv"


def test_scheduler_reports_failure(monkeypatch):
    import asyncio

    from data_agent import scheduler

    def gate_fail():
        raise scheduler.QualityGateError("stale")

    monkeypatch.setattr(scheduler, "collect_all_with_errors", lambda start: ({}, {}))
    monkeypatch.setattr(scheduler, "rebuild_feature_store", gate_fail)
    assert asyncio.run(scheduler.session_eod_pipeline()) is False


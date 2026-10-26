"""Test P0: point-in-time end-to-end, tolerance macro, Quality Gate, nhãn theo phiên, tin theo phiên, concept KG."""
from __future__ import annotations

from datetime import datetime, timezone

import numpy as np
import pandas as pd
import pytest

from data_agent import cleaner, config
from data_agent.collector import assign_session_date
from data_agent.labels import next_maturity_utc
from data_agent.quality import check_features
from features import builder, sentiment_features
from knowledge_graph.query import resolve_concept


def _panel(n: int = 800) -> pd.DataFrame:
    rng = np.random.default_rng(1)
    idx = pd.bdate_range("2022-01-03", periods=n)
    gold = 1800 * np.exp(np.cumsum(rng.normal(0, 0.008, n)))
    walk = lambda s: 100 + np.cumsum(rng.normal(0, s, n))  # noqa: E731
    return pd.DataFrame({
        "gold_close": gold, "silver_close": gold / 80, "dxy_close": walk(0.2), "vix_close": 20 + rng.normal(0, 1, n),
        "sp500_close": 4000 * np.exp(np.cumsum(rng.normal(0, 0.007, n))), "oil_close": 70 + rng.normal(0, 2, n),
        "us10y": 3 + rng.normal(0, 0.05, n), "us02y": 3.5 + rng.normal(0, 0.05, n),
        "tips_real_yield": 1 + rng.normal(0, 0.05, n), "fed_funds_rate": 4.0,
        "cpi": np.linspace(250, 270, n), "gprd": 100 + rng.normal(0, 10, n).cumsum() * 0.1 + 50,
        "gprd_threat": 90 + rng.normal(0, 8, n).cumsum() * 0.1 + 50, "gprd_act": 80 + rng.normal(0, 6, n).cumsum() * 0.1 + 50,
        "gold_high": gold * 1.004, "gold_low": gold * 0.996, "breakeven_10y": 2.2 + rng.normal(0, 0.02, n),
        "credit_spread_baa10y": 1.5 + rng.normal(0, 0.03, n), "financial_stress_index": rng.normal(0, 0.3, n),
    }, index=idx)


@pytest.fixture
def no_news(monkeypatch):
    monkeypatch.setattr(sentiment_features, "read_sql", lambda *a, **k: pd.DataFrame())


def test_full_feature_matrix_is_causal(no_news):
    """Đổi dữ liệu tương lai không được làm đổi bất kỳ feature nào ở quá khứ (toàn bộ build_feature_matrix)."""
    p = _panel()
    base = builder.build_feature_matrix(p)
    cut = p.index[600]
    p2 = p.copy()
    p2.loc[p2.index > cut] *= 1.7
    alt = builder.build_feature_matrix(p2)
    cols = [c for c in base.columns if c not in ("target_return_next_24h",)]
    past = base.index[base.index <= cut - pd.Timedelta(days=1)]  # cut-1: target của chính cut dùng giá cut+1
    pd.testing.assert_frame_equal(base.loc[past, cols], alt.loc[past, cols])


def test_window_names_match_windows(no_news):
    f = builder.build_feature_matrix(_panel())
    g = np.log(_panel()["gold_close"]).diff()
    expected = g.rolling(30).std().reindex(f.index)
    pd.testing.assert_series_equal(f["gold_volatility_30d"], expected, check_names=False)


def test_macro_tolerance_makes_dead_series_nan(monkeypatch):
    """Chuỗi daily ngừng cập nhật quá hạn => NaN thay vì carry vô hạn."""
    obs = pd.DataFrame({"date": ["2024-01-02", "2024-01-03"], "series": "us10y", "value": [4.0, 4.1]})
    monkeypatch.setattr(cleaner, "read_sql", lambda q, *a, **k: obs if "raw_macro " in q + " " and "vintage" not in q
                        else pd.DataFrame(columns=["series", "date", "realtime_start"]))
    anchor = pd.DatetimeIndex(pd.bdate_range("2024-01-02", "2024-02-29"))
    out = cleaner.load_macro_point_in_time(anchor)["us10y"]
    assert out.loc["2024-01-05"] == 4.1                 # còn trong hạn
    assert pd.isna(out.loc["2024-02-20"])               # quá DEFAULT_MAX_STALE_DAYS => NaN


def test_quality_gate_flags_stale_latest_row_and_roll_gap(no_news):
    f = builder.build_feature_matrix(_panel()).iloc[300:]  # bỏ giai đoạn warm-up YoY 252 phiên
    assert check_features(f).passed
    bad = f.copy()
    bad.loc[bad.index[-1], "tips_real_yield"] = np.nan
    assert any("tips_real_yield" in i for i in check_features(bad).issues)
    gap = f.copy()
    gap.loc[gap.index[50], "gold_return_24h"] = 0.35
    assert any("roll-gap" in i for i in check_features(gap).issues)


def test_rebuild_blocked_by_gate_keeps_old_parquet(no_news, monkeypatch, tmp_path):
    from data_agent.quality import QualityGateError
    p = _panel()
    p.iloc[-1, p.columns.get_loc("tips_real_yield")] = np.nan
    monkeypatch.setattr(builder, "build_clean_panel", lambda: p)
    out = tmp_path / "fs.parquet"
    out.write_text("old")
    monkeypatch.setattr(config, "FEATURE_STORE_PATH", out)
    with pytest.raises(QualityGateError):
        builder.rebuild_feature_store()
    assert out.read_text() == "old"


@pytest.mark.parametrize("seen, expected", [
    ("20261005T150000Z", "2026-10-05"),   # 11:00 NY thứ Hai -> phiên thứ Hai
    ("20261005T230000Z", "2026-10-06"),   # 19:00 NY, sau chốt -> phiên thứ Ba
    ("20261009T230000Z", "2026-10-12"),   # sau chốt thứ Sáu -> thứ Hai
    ("20261011T120000Z", "2026-10-12"),   # Chủ nhật -> thứ Hai
])
def test_assign_session_date(seen, expected):
    assert assign_session_date(pd.Series([seen])).iloc[0] == expected


@pytest.mark.parametrize("now, expected", [
    ("2026-10-09T21:30:00", "2026-10-12T21:00:00+00:00"),   # thứ Sáu sau chốt -> thứ Hai
    ("2026-10-12T14:00:00", "2026-10-12T21:00:00+00:00"),   # thứ Hai trước chốt, tham chiếu phiên thứ Sáu
    ("2026-10-07T21:30:00", "2026-10-08T21:00:00+00:00"),
])
def test_next_maturity_matches_session_target(now, expected):
    got = next_maturity_utc(datetime.fromisoformat(now).replace(tzinfo=timezone.utc))
    assert got.isoformat() == expected


def test_resolve_concept_maps_m2_names():
    assert resolve_concept("USD Weakness") == "concept:usd_strength"
    assert resolve_concept("Safe-Haven Demand") == "concept:safe_haven"
    assert resolve_concept("Real Yield Pressure") == "concept:monetary_policy"
    assert resolve_concept("Market Momentum") is None

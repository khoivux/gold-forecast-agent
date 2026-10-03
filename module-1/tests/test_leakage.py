"""Kiểm thử Zero Leakage. Chạy: pytest -q"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from features.gold_features import build_gold_features, build_market_features
from features.sentiment_features import normalize_gpr

ROOT = Path(__file__).resolve().parent.parent


def _panel(n: int = 200) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    idx = pd.bdate_range("2024-01-01", periods=n)
    gold = 2000 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
    return pd.DataFrame({"gold_close": gold, "dxy_close": 100 + rng.normal(0, 1, n).cumsum() * 0.1,
                         "silver_close": gold / 80}, index=idx)


def test_no_bfill_or_negative_shift_in_codebase():
    """Không có bfill / shift(-k) trong code feature (trừ cột target trong builder)."""
    for path in list((ROOT / "features").glob("*.py")) + list((ROOT / "data_agent").glob("*.py")):
        for i, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if "target_return" in line:
                continue
            assert not re.search(r"\.bfill\(|\.backfill\(|method=['\"](bfill|backfill)", line), f"{path.name}:{i}"
            assert not re.search(r"shift\(\s*-", line), f"{path.name}:{i}"


def test_future_null_guard():
    """Đổi dữ liệu tương lai không làm thay đổi feature ở quá khứ."""
    p = _panel()
    cut = p.index[150]
    base = pd.concat([build_gold_features(p), build_market_features(p)], axis=1).loc[:cut]
    p2 = p.copy()
    p2.loc[p2.index > cut] *= 1.5
    alt = pd.concat([build_gold_features(p2), build_market_features(p2)], axis=1).loc[:cut]
    pd.testing.assert_frame_equal(base, alt)


def test_gpr_normalization_is_causal():
    s = pd.Series(np.arange(100, dtype=float))
    full = normalize_gpr(s)
    s2 = s.copy()
    s2.iloc[60:] = 1e6
    pd.testing.assert_series_equal(full.iloc[:60], normalize_gpr(s2).iloc[:60])


@pytest.mark.skipif(not (ROOT / "data/processed/features_point_in_time.parquet").exists(), reason="chưa backfill")
def test_feature_store_schema():
    df = pd.read_parquet(ROOT / "data/processed/features_point_in_time.parquet")
    for col in ["timestamp_utc", "gold_return_24h", "geopolitical_risk_score", "target_return_next_24h"]:
        assert col in df.columns
    assert df["timestamp_utc"].is_monotonic_increasing
    assert df["target_return_next_24h"].iloc[-1] != df["target_return_next_24h"].iloc[-1]  # NaN: chưa đáo hạn

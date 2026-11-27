"""Kiểm thử Zero Leakage của bước căn chỉnh. Chạy: pytest -q"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from data_agent import cleaner, config
from tests.helpers import raw_series

ROOT = Path(__file__).resolve().parent.parent


def test_no_bfill_or_negative_shift_in_codebase():
    """Không có bfill / shift(-k) trong code feature và căn chỉnh (trừ dòng tính nhãn)."""
    for path in list((ROOT / "features").glob("*.py")) + list((ROOT / "data_agent").glob("*.py")):
        for i, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if "TARGET" in line:
                continue
            assert not re.search(r"\.bfill\(|\.backfill\(|method=['\"](bfill|backfill)|interpolate\(", line), \
                f"{path.name}:{i}"
            assert not re.search(r"shift\(\s*-", line), f"{path.name}:{i}"


@pytest.mark.parametrize("name", [n for n, (t, _, _) in config.PANEL_SOURCES.items() if t != "gpr"])
def test_every_value_was_published_before_the_session(name):
    """Giá trị ở phiên t = quan sát mới nhất có ngày <= t − lag (kiểm theo THỜI ĐIỂM, không chỉ theo giá trị)."""
    raw = raw_series()
    panel = cleaner.align(raw)
    lag = config.PANEL_SOURCES[name][2]
    for t in panel.index[::17]:
        usable = raw[name].loc[: t - pd.Timedelta(days=lag)]
        assert panel.loc[t, name] == usable.iloc[-1], (name, t)


def test_cftc_lagged_seven_days():
    raw = raw_series()
    panel = cleaner.align(raw)
    t = panel.index[50]
    assert panel.loc[t, "cftc_net"] == raw["cftc_net"].loc[: t - pd.Timedelta(days=7)].iloc[-1]


def test_gpr_monday_takes_weekend_max_and_never_same_day():
    idx = pd.date_range("2024-01-01", "2024-01-12", freq="D")
    gpr = pd.Series(np.arange(len(idx), dtype=float), index=idx)
    gpr["2024-01-06"] = 500.0   # thứ Bảy
    calendar = pd.bdate_range("2024-01-02", "2024-01-12")
    out = cleaner.lag_max(gpr, calendar, 1)
    assert out["2024-01-08"] == 500.0           # thứ Hai gộp thứ Sáu–Chủ nhật
    assert out["2024-01-09"] == gpr["2024-01-08"]  # thứ Ba chỉ thấy thứ Hai


def test_holiday_sessions_dropped_and_late_start_allowed():
    raw = raw_series(start="2023-10-02")
    raw["gld_tonnes"] = raw["gld_tonnes"].loc["2024-01-02":]
    panel = cleaner.align(raw)
    assert pd.Timestamp("2023-11-23") not in panel.index
    assert panel["gld_tonnes"].isna().any() and not panel.drop(columns="gld_tonnes").isna().any().any()
    assert list(panel.columns) == list(config.PANEL_SOURCES)


def test_missing_source_raises():
    raw = raw_series()
    raw["effr"] = raw["effr"].iloc[:0]
    with pytest.raises(ValueError, match="effr"):
        cleaner.align(raw)

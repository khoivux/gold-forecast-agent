"""Căn chỉnh point-in-time: dữ liệu thô -> bảng mức thô theo phiên vàng (đúng 14 cột gold_daily.csv của M3).

Quy tắc (giống `module-3/final/data_pipeline/build_processed.py`):
1. Lịch phiên vàng là lịch chuẩn; bỏ các phiên sàn không chốt giá (`config.DROP_SESSIONS`).
2. Giá trị ghi ngày d chỉ dùng được từ phiên >= d + lag (ngày lịch). Mọi chuỗi trừ vàng có lag >= 1 vì chúng
   chốt hoặc công bố sau giá chốt vàng COMEX.
3. Chỉ forward fill, không bao giờ bfill hay nội suy. Nguồn ngừng cập nhật do Quality Gate phát hiện.
4. GPR có số liệu cả cuối tuần: mỗi phiên gộp (max) mọi ngày kể từ mốc của phiên trước.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from data_agent import config
from data_agent.storage import read_sql


def _series(df: pd.DataFrame, value: str = "value") -> pd.Series:
    """Cột (date, value) -> Series theo ngày, tăng dần, không trùng, làm tròn 6 chữ số như M3."""
    s = pd.Series(pd.to_numeric(df[value], errors="coerce").to_numpy(), index=pd.to_datetime(df["date"]))
    s = s.dropna().round(6)
    return s[~s.index.duplicated(keep="last")].sort_index()


def load_raw_series() -> dict[str, pd.Series]:
    """Đọc SQLite, trả về {cột panel: chuỗi thô (chưa lùi lag)}. Nguồn chưa có dữ liệu => chuỗi rỗng."""
    tables = {
        "market": read_sql("SELECT date, asset, close FROM raw_market_quotes"),
        "macro": read_sql("SELECT date, series, value FROM raw_macro"),
        "gpr": read_sql("SELECT date, gprd, gprd_threat, gprd_act FROM raw_gpr"),
    }
    out = {}
    for name, (table, key, _lag) in config.PANEL_SOURCES.items():
        df = tables[table]
        if table == "market":
            out[name] = _series(df[df["asset"] == key], "close")
        elif table == "macro":
            out[name] = _series(df[df["series"] == key])
        else:
            out[name] = _series(df, key)
    return out


def lag_ffill(series: pd.Series, calendar: pd.DatetimeIndex, lag: int) -> pd.Series:
    """Gán cho mỗi phiên giá trị mới nhất được ghi trước phiên đó ít nhất `lag` ngày."""
    shifted = series.copy()
    shifted.index = shifted.index + pd.Timedelta(days=lag)
    shifted = shifted[~shifted.index.duplicated(keep="last")]
    union = shifted.index.union(calendar)  # để không sót giá trị rơi vào ngày vàng nghỉ
    return shifted.reindex(union).ffill().reindex(calendar)


def lag_max(series: pd.Series, calendar: pd.DatetimeIndex, lag: int) -> pd.Series:
    """Max của mọi giá trị ghi trong (phiên trước − lag, phiên này − lag]: thứ Hai thấy cả cuối tuần."""
    series = series[series.index >= calendar[0] - pd.Timedelta(days=7)]
    shifted = series.copy()
    shifted.index = shifted.index + pd.Timedelta(days=lag)
    position = np.searchsorted(calendar.values, shifted.index.values, side="left")
    keep = position < len(calendar)  # ngày sau phiên cuối: chưa có phiên để gán
    grouped = pd.Series(shifted.values[keep], index=calendar[position[keep]])
    return grouped.groupby(level=0).max().reindex(calendar).ffill()


def align(raw: dict[str, pd.Series]) -> pd.DataFrame:
    """Căn các chuỗi thô theo lịch phiên vàng. Raise ValueError nếu thiếu nguồn hoặc còn ô trống."""
    empty = [name for name in config.PANEL_SOURCES if name not in raw or raw[name].empty]
    if empty:
        raise ValueError(f"thiếu dữ liệu thô cho: {', '.join(empty)} (chạy scripts/backfill.py)")
    gold = raw["gold_price"]
    calendar = gold.index[~gold.index.isin(pd.to_datetime(list(config.DROP_SESSIONS)))]
    calendar = pd.DatetimeIndex(calendar, name="timestamp")

    frame = pd.DataFrame(index=calendar)
    for name, (table, _key, lag) in config.PANEL_SOURCES.items():
        if name == "gold_price":
            frame[name] = gold.reindex(calendar)
        elif table == "gpr":
            frame[name] = lag_max(raw[name], calendar, lag)
        else:
            frame[name] = lag_ffill(raw[name], calendar, lag)

    frame = frame[frame.index >= pd.Timestamp(config.FEATURE_START)]
    late = list(config.LATE_START_COLUMNS)
    complete = frame.drop(columns=late).dropna()
    if complete.empty:
        raise ValueError("không phiên nào đủ mọi nguồn")
    frame = frame[frame.index >= complete.index[0]]  # bỏ các phiên đầu chưa có giá trị trễ
    gaps = {c: int(frame[c].loc[frame[c].first_valid_index():].isna().sum()) if c in late
            else int(frame[c].isna().sum()) for c in frame.columns}
    if any(gaps.values()):
        raise ValueError(f"còn ô trống sau căn chỉnh: { {k: v for k, v in gaps.items() if v} }")
    if (frame["gold_price"] <= 0).any():
        raise ValueError("giá vàng không dương")
    return frame


def build_clean_panel(raw: dict[str, pd.Series] | None = None) -> pd.DataFrame:
    raw = load_raw_series() if raw is None else raw
    if raw["gold_price"].empty:
        return pd.DataFrame()
    return align(raw)


def load_gld_close() -> pd.Series:
    """Giá ETF GLD (không roll hợp đồng) để đối chiếu GC=F trong Quality Gate; không phải feature."""
    df = read_sql("SELECT date, close FROM raw_market_quotes WHERE asset = 'gld'")
    return _series(df, "close")

"""Làm sạch & căn chỉnh Point-in-Time. Quy tắc: KHÔNG bfill, ffill tối đa FFILL_LIMIT."""
from __future__ import annotations

import numpy as np
import pandas as pd

from data_agent import config
from data_agent.storage import read_sql


def load_market_wide() -> pd.DataFrame:
    """Pivot giá đóng cửa về dạng rộng, neo theo lịch giao dịch Vàng (gold anchor)."""
    df = read_sql("SELECT date, asset, high, low, close FROM raw_market_quotes")
    if df.empty:
        return pd.DataFrame()
    wide = df.pivot(index="date", columns="asset", values="close")
    wide.columns = [f"{c}_close" for c in wide.columns]
    gold = df[df["asset"] == "gold"].set_index("date")[["high", "low"]].add_prefix("gold_")  # cho ATR
    wide = wide.join(gold)
    wide.index = pd.to_datetime(wide.index)
    wide = wide.sort_index()
    # Neo theo ngày có giá vàng; tài sản khác lệch phiên/nghỉ lễ => ffill có giới hạn
    wide = wide[wide["gold_close"].notna()]
    return wide.ffill(limit=config.FFILL_LIMIT)


def load_macro_point_in_time(anchor_index: pd.DatetimeIndex) -> pd.DataFrame:
    """Dịch mỗi chuỗi vĩ mô theo publication lag rồi merge_asof (chỉ nhìn về quá khứ)."""
    df = read_sql("SELECT date, series, value FROM raw_macro")
    out = pd.DataFrame(index=anchor_index)
    if df.empty:
        return out
    lag_map = {name: lag for name, lag in config.FRED_SERIES.values()}
    anchor = pd.DataFrame({"date": anchor_index}).sort_values("date")
    vintage = read_sql("SELECT series, date, realtime_start FROM raw_macro_vintage")
    pub_date = {}  # series -> {obs_date: ngày công bố thật (ALFRED)}
    for name, v in vintage.groupby("series"):
        pub_date[name] = dict(zip(v["date"], v["realtime_start"]))
    for name, g in df.groupby("series"):
        if name in pub_date:
            # Ngày công bố thật; quan sát chưa có trong vintage (mới) dùng lag cố định làm dự phòng.
            real = g["date"].map(pub_date[name])
            fallback = pd.to_datetime(g["date"]) + pd.Timedelta(days=lag_map.get(name, 1))
            g = g.assign(available=pd.to_datetime(real).fillna(fallback))
        else:
            g = g.assign(available=pd.to_datetime(g["date"]) + pd.Timedelta(days=lag_map.get(name, 1)))
        g = g.sort_values("available")[["available", "value"]]
        tol = pd.Timedelta(days=config.SERIES_MAX_STALE_DAYS.get(name, config.DEFAULT_MAX_STALE_DAYS))
        merged = pd.merge_asof(anchor, g, left_on="date", right_on="available",
                               direction="backward", tolerance=tol)
        out[name] = merged["value"].values
    return out


GPR_COLUMNS = ("gprd", "gprd_threat", "gprd_act")


def load_gpr_point_in_time(anchor_index: pd.DatetimeIndex) -> pd.DataFrame:
    """GPR tổng + thành phần threat/act, đều dịch lag GPR_LAG_DAYS và có tolerance."""
    df = read_sql("SELECT date, gprd, gprd_threat, gprd_act FROM raw_gpr")
    if df.empty:
        return pd.DataFrame(index=anchor_index, columns=list(GPR_COLUMNS), dtype=float)
    df["available"] = pd.to_datetime(df["date"]) + pd.Timedelta(days=config.GPR_LAG_DAYS)
    anchor = pd.DataFrame({"date": anchor_index}).sort_values("date")
    merged = pd.merge_asof(anchor, df.sort_values("available")[["available", *GPR_COLUMNS]],
                           left_on="date", right_on="available", direction="backward",
                           tolerance=pd.Timedelta(days=config.DEFAULT_MAX_STALE_DAYS))
    return pd.DataFrame(merged[list(GPR_COLUMNS)].values, index=anchor_index, columns=list(GPR_COLUMNS))


def load_calendar_features(anchor_index: pd.DatetimeIndex) -> pd.DataFrame:
    """Cờ ngày sự kiện + khoảng cách tới sự kiện kế tiếp. Lịch công bố biết trước nên hợp lệ point-in-time.

    CPI/NFP phát hành 08:30 ET, FOMC 14:00 ET - đều trước mốc chốt 17:00 NY của cùng ngày.
    """
    cal = read_sql("SELECT date, event FROM event_calendar")
    if cal.empty:
        return pd.DataFrame(index=anchor_index)
    cal["date"] = pd.to_datetime(cal["date"])
    out = pd.DataFrame(index=anchor_index)
    for ev in ("fomc", "cpi", "nfp"):
        out[f"is_{ev}_day"] = anchor_index.isin(cal.loc[cal["event"] == ev, "date"]).astype(float)
    days = np.sort(cal["date"].unique())
    pos = np.searchsorted(days, anchor_index.values, side="left")  # sự kiện >= ngày hiện tại
    days = days.astype("datetime64[ns]")
    nxt = days[np.minimum(pos, len(days) - 1)]
    delta = (nxt - anchor_index.values.astype("datetime64[ns]")) / np.timedelta64(1, "D")
    delta = np.where(pos >= len(days), np.nan, delta)  # ngoài phạm vi lịch => không biết (NaN), không bịa
    out["days_to_next_event"] = np.minimum(delta, config.CALENDAR_MAX_DAYS_AHEAD)
    return out


def load_gdelt_events_point_in_time(anchor_index: pd.DatetimeIndex) -> pd.DataFrame:
    """Thống kê GDELT Events theo ngày, dịch lag GDELT_EVENTS_LAG_DAYS (+tolerance) - dùng khi USE_NEWS_FEATURES."""
    df = read_sql("SELECT date, tone_mean, goldstein_mean, conflict_share, rus_usa_conflict_share FROM gdelt_events_daily")
    cols = ["tone_mean", "goldstein_mean", "conflict_share", "rus_usa_conflict_share"]
    if df.empty:
        return pd.DataFrame(index=anchor_index, columns=[f"gdelt_{c}" for c in cols], dtype=float)
    df["available"] = pd.to_datetime(df["date"]) + pd.Timedelta(days=config.GDELT_EVENTS_LAG_DAYS)
    anchor = pd.DataFrame({"date": anchor_index}).sort_values("date")
    merged = pd.merge_asof(anchor, df.sort_values("available")[["available", *cols]], left_on="date",
                           right_on="available", direction="backward",
                           tolerance=pd.Timedelta(days=config.DEFAULT_MAX_STALE_DAYS))
    return pd.DataFrame(merged[cols].values, index=anchor_index, columns=[f"gdelt_{c}" for c in cols])


def build_clean_panel() -> pd.DataFrame:
    market = load_market_wide()
    if market.empty:
        return market
    macro = load_macro_point_in_time(market.index)
    gpr = load_gpr_point_in_time(market.index)
    parts = [market, macro, gpr, load_calendar_features(market.index)]
    if config.USE_NEWS_FEATURES:
        parts.append(load_gdelt_events_point_in_time(market.index))
    return pd.concat(parts, axis=1)

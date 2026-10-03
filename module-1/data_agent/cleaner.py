"""Làm sạch & căn chỉnh Point-in-Time. Quy tắc: KHÔNG bfill, ffill tối đa FFILL_LIMIT."""
from __future__ import annotations

import pandas as pd

from data_agent import config
from data_agent.storage import read_sql


def load_market_wide() -> pd.DataFrame:
    """Pivot giá đóng cửa về dạng rộng, neo theo lịch giao dịch Vàng (gold anchor)."""
    df = read_sql("SELECT date, asset, close FROM raw_market_quotes")
    if df.empty:
        return pd.DataFrame()
    wide = df.pivot(index="date", columns="asset", values="close")
    wide.columns = [f"{c}_close" for c in wide.columns]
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
    for name, g in df.groupby("series"):
        g = g.assign(available=pd.to_datetime(g["date"]) + pd.Timedelta(days=lag_map.get(name, 1)))
        g = g.sort_values("available")[["available", "value"]]
        merged = pd.merge_asof(anchor, g, left_on="date", right_on="available", direction="backward")
        out[name] = merged["value"].values
    return out


def load_gpr_point_in_time(anchor_index: pd.DatetimeIndex) -> pd.Series:
    df = read_sql("SELECT date, gprd FROM raw_gpr")
    if df.empty:
        return pd.Series(index=anchor_index, dtype=float, name="gprd")
    df["available"] = pd.to_datetime(df["date"]) + pd.Timedelta(days=config.GPR_LAG_DAYS)
    anchor = pd.DataFrame({"date": anchor_index}).sort_values("date")
    merged = pd.merge_asof(anchor, df.sort_values("available")[["available", "gprd"]],
                           left_on="date", right_on="available", direction="backward")
    return pd.Series(merged["gprd"].values, index=anchor_index, name="gprd")


def build_clean_panel() -> pd.DataFrame:
    market = load_market_wide()
    if market.empty:
        return market
    macro = load_macro_point_in_time(market.index)
    gpr = load_gpr_point_in_time(market.index)
    return pd.concat([market, macro, gpr], axis=1)

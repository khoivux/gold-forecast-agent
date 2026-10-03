"""Đặc trưng vĩ mô: lợi suất, real yield, độ dốc đường cong, CPI YoY, Fed Funds."""
from __future__ import annotations

import pandas as pd


def build_macro_features(p: pd.DataFrame) -> pd.DataFrame:
    f = pd.DataFrame(index=p.index)
    if "us10y" in p:
        f["us10y_yield_change_24h"] = p["us10y"].diff()
    if "tips_real_yield" in p:
        f["tips_real_yield"] = p["tips_real_yield"]
    if {"us10y", "us02y"} <= set(p.columns):
        f["yield_curve_slope"] = p["us10y"] - p["us02y"]
    if "cpi" in p:
        # CPI đã dịch theo publication lag; YoY ~ 252 phiên giao dịch
        f["cpi_yoy_latest"] = p["cpi"].pct_change(252, fill_method=None)
    if "fed_funds_rate" in p:
        f["fed_funds_rate"] = p["fed_funds_rate"]
    return f

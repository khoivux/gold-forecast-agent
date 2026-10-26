"""Đặc trưng vĩ mô: lợi suất, real yield, độ dốc đường cong, CPI YoY, Fed Funds, stress, USD rộng, GVZ."""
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
    if "us02y" in p:
        f["us02y_change_5d"] = p["us02y"].diff(5)  # proxy kỳ vọng chính sách Fed
    if "cpi" in p:
        # CPI đã dịch theo publication lag; YoY ~ 252 phiên giao dịch
        f["cpi_yoy_latest"] = p["cpi"].pct_change(252, fill_method=None)
    # Ưu tiên Fed funds hiệu dụng daily (DFF); fallback chuỗi tháng FEDFUNDS
    ff = p["dff"] if "dff" in p else p.get("fed_funds_rate")
    if ff is not None:
        f["fed_funds_rate"] = ff
    if "breakeven_10y" in p:
        f["breakeven_10y"] = p["breakeven_10y"]
    if "t5yifr" in p:
        f["t5yifr_change_5d"] = p["t5yifr"].diff(5)
    if "credit_spread_baa10y" in p:
        f["credit_spread_baa10y"] = p["credit_spread_baa10y"]
    if "financial_stress_index" in p:
        f["financial_stress_index"] = p["financial_stress_index"]
    if "usd_broad" in p:
        f["usd_broad_return_24h"] = p["usd_broad"].pct_change(fill_method=None)
    if "gvz" in p:
        f["gvz_change_24h"] = p["gvz"].pct_change(fill_method=None)
    return f

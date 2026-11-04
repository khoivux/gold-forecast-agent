"""Đặc trưng kỹ thuật & thị trường. Mọi chỉ báo đều dùng dữ liệu đến hết phiên t (đã chốt)."""
from __future__ import annotations

import numpy as np
import pandas as pd


def rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / period, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / period, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    return 100 - 100 / (1 + rs)


def macd_diff(close: pd.Series) -> pd.Series:
    macd = close.ewm(span=12, adjust=False).mean() - close.ewm(span=26, adjust=False).mean()
    return macd - macd.ewm(span=9, adjust=False).mean()


def build_gold_features(p: pd.DataFrame) -> pd.DataFrame:
    g = p["gold_close"]
    logret = np.log(g).diff()
    sma20, sma50 = g.rolling(20).mean(), g.rolling(50).mean()
    std20 = g.rolling(20).std()
    f = pd.DataFrame({
        "gold_return_24h": g.pct_change(),
        "gold_momentum_7d": g.pct_change(5),          # 5 phiên ~ 1 tuần
        "gold_volatility_30d": logret.rolling(30).std(),
        "gold_rsi_14": rsi(g),
        "gold_macd_diff": macd_diff(g),
        # --- Tier 2 (đều dừng: so với MA hoặc chuẩn hoá theo giá) ---
        "gold_momentum_20d": g.pct_change(20),
        "gold_dist_sma_20": g / sma20 - 1,
        "gold_dist_sma_50": g / sma50 - 1,
        "gold_sma_20_50_spread": sma20 / sma50 - 1,
        "gold_bb_width_20": 4 * std20 / sma20,
    }, index=p.index)
    if {"gold_high", "gold_low"} <= set(p.columns):
        prev = g.shift(1)
        tr = pd.concat([p["gold_high"] - p["gold_low"], (p["gold_high"] - prev).abs(),
                        (p["gold_low"] - prev).abs()], axis=1).max(axis=1)
        f["gold_atr_14_pct"] = tr.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean() / g
    return f


def build_market_features(p: pd.DataFrame) -> pd.DataFrame:
    f = pd.DataFrame(index=p.index)
    if "dxy_close" in p:
        f["dxy_return_24h"] = p["dxy_close"].pct_change()
        f["dxy_momentum_7d"] = p["dxy_close"].pct_change(5)
        f["dxy_volatility_14d"] = p["dxy_close"].pct_change().rolling(14).std()
    if "vix_close" in p:
        f["vix_change_24h"] = p["vix_close"].pct_change()
        f["vix_level"] = p["vix_close"]  # bị chặn ~10-80, gần dừng; lưu ý hậu tố _level (xem CHANGELOG)
    if "sp500_close" in p:
        f["sp500_return_24h"] = p["sp500_close"].pct_change()
    if "oil_close" in p:
        f["oil_return_24h"] = p["oil_close"].pct_change()
    if "silver_close" in p:
        f["silver_return_24h"] = p["silver_close"].pct_change()
        f["gold_silver_ratio"] = p["gold_close"] / p["silver_close"]
    return f

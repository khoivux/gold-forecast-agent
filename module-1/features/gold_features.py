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
    return pd.DataFrame({
        "gold_return_24h": g.pct_change(),
        "gold_momentum_7d": g.pct_change(5),          # 5 phiên ~ 1 tuần
        "gold_volatility_30d": logret.rolling(21).std(),
        "gold_rsi_14": rsi(g),
        "gold_macd_diff": macd_diff(g),
    }, index=p.index)


def build_market_features(p: pd.DataFrame) -> pd.DataFrame:
    f = pd.DataFrame(index=p.index)
    if "dxy_close" in p:
        f["dxy_return_24h"] = p["dxy_close"].pct_change()
        f["dxy_momentum_7d"] = p["dxy_close"].pct_change(5)
        f["dxy_volatility_14d"] = p["dxy_close"].pct_change().rolling(10).std()
    if "vix_close" in p:
        f["vix_change_24h"] = p["vix_close"].pct_change()
    if "sp500_close" in p:
        f["sp500_return_24h"] = p["sp500_close"].pct_change()
    if "oil_close" in p:
        f["oil_return_24h"] = p["oil_close"].pct_change()
    if "silver_close" in p:
        f["silver_return_24h"] = p["silver_close"].pct_change()
        f["gold_silver_ratio"] = p["gold_close"] / p["silver_close"]
    return f

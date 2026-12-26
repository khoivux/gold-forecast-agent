"""Dữ liệu nến cho trang web: OHLC giá vàng (GC=F) từ chính database của data-pipeline.

1. Bảng ``raw_market_quotes`` (asset ``gold``): OHLC thật theo ngày.
2. Chưa có thì dựng nến từ giá đóng cửa ``gold_price`` trong ``features_daily`` (open = đóng cửa phiên trước);
   khi đó ``close_only = True`` để trang ghi rõ.
"""
from __future__ import annotations

import pandas as pd

from data_agent import storage

ASSET = "gold"  # GC=F (vàng COMEX) trong raw_market_quotes


def _rows(frame: pd.DataFrame) -> list[dict]:
    frame = frame.dropna(subset=["open", "high", "low", "close"])
    return [{"time": d, "open": round(float(o), 2), "high": round(float(h), 2), "low": round(float(lo), 2),
             "close": round(float(c), 2)}
            for d, o, h, lo, c in zip(frame["time"], frame["open"], frame["high"], frame["low"], frame["close"])]


def from_close(dates, closes) -> list[dict]:
    """Nến dựng từ giá đóng cửa: open = đóng cửa phiên trước, high/low = max/min của hai giá."""
    s = pd.Series(list(closes), index=[str(pd.Timestamp(d).date()) for d in dates], dtype=float).dropna()
    prev = s.shift(1).fillna(s)
    frame = pd.DataFrame({"time": s.index, "open": prev.values, "close": s.values})
    frame["high"] = frame[["open", "close"]].max(axis=1)
    frame["low"] = frame[["open", "close"]].min(axis=1)
    return _rows(frame)


def read_ohlc(asset: str = ASSET) -> list[dict] | None:
    """OHLC từ ``raw_market_quotes``; None nếu chưa có dữ liệu."""
    frame = storage.read_sql("SELECT date AS time, open, high, low, close FROM raw_market_quotes "
                             "WHERE asset = ? ORDER BY date", (asset,))
    if frame.empty:
        return None
    frame["time"] = pd.to_datetime(frame["time"]).dt.strftime("%Y-%m-%d")
    frame = frame.drop_duplicates("time", keep="last")
    for col in ("open", "high", "low", "close"):
        frame[col] = frame[col].astype(float)
    # một số phiên Yahoo trả open/high/low = 0 hoặc thiếu: lấp bằng giá đóng cửa để nến không méo
    for col in ("open", "high", "low"):
        bad = frame[col].isna() | (frame[col] <= 0)
        frame.loc[bad, col] = frame.loc[bad, "close"]
    frame["high"] = frame[["open", "high", "close"]].max(axis=1)
    frame["low"] = frame[["open", "low", "close"]].min(axis=1)
    return _rows(frame)


def load_candles() -> dict:
    """``{"candles": [...], "source": str, "close_only": bool}``; ValueError khi chưa có dữ liệu nào."""
    ohlc = read_ohlc()
    if ohlc:
        return {"candles": ohlc, "source": "data-pipeline raw_market_quotes (GC=F)", "close_only": False}
    if storage.has_table(storage.FEATURE_TABLE):
        features = storage.read_features()
        if not features.empty:
            return {"candles": from_close(features.index, features["gold_price"]), "close_only": True,
                    "source": "data-pipeline features_daily (giá đóng cửa)"}
    raise ValueError("chưa có dữ liệu giá: chạy python -m scripts.backfill trong data-pipeline")

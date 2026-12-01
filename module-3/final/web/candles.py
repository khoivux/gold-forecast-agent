"""Dữ liệu nến cho trang web: OHLC giá vàng (GC=F) từ database của module-1, chỉ đọc.

Thứ tự nguồn:
1. bảng ``raw_market_quotes`` (asset ``gold`` = GC=F) trong SQLite của module-1: OHLC thật theo ngày;
2. không có thì giá đóng cửa ``gold_price`` (bảng ``features_daily`` của module-1, hoặc snapshot luận văn), dựng
   nến từ hai giá đóng cửa liên tiếp (open = đóng cửa phiên trước). Khi đó ``close_only = True`` để web ghi rõ.
"""

from __future__ import annotations

import os
import sqlite3
from pathlib import Path

import pandas as pd

ASSET = "gold"           # tên asset của GC=F (vàng COMEX) trong raw_market_quotes của module-1


def m1_db_path() -> Path:
    """Đường dẫn database module-1, cùng quy tắc với ``final.experiment.data.read_live``."""
    from final.data_pipeline.download_raw import load_config
    from final.experiment.config import FINAL

    cfg = load_config()["data"]
    return Path(os.environ.get("M1_DB_PATH") or FINAL / cfg["live_db"]).resolve()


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


def read_ohlc(path: Path, asset: str = ASSET) -> list[dict] | None:
    """OHLC từ ``raw_market_quotes``; None nếu không có database / bảng / dữ liệu."""
    if not path.exists():
        return None
    con = sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)
    try:
        found = con.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='raw_market_quotes'").fetchone()
        if not found:
            return None
        frame = pd.read_sql_query("SELECT date AS time, open, high, low, close FROM raw_market_quotes "
                                  "WHERE asset = ? ORDER BY date", con, params=(asset,))
    finally:
        con.close()
    if frame.empty:
        return None
    frame["time"] = pd.to_datetime(frame["time"]).dt.strftime("%Y-%m-%d")
    frame = frame.drop_duplicates("time", keep="last")
    # một số phiên Yahoo trả open/high/low = 0 hoặc thiếu: lấp bằng giá đóng cửa để nến không méo
    for col in ("open", "high", "low"):
        bad = frame[col].isna() | (frame[col] <= 0)
        frame.loc[bad, col] = frame.loc[bad, "close"]
    frame["high"] = frame[["open", "high", "close"]].max(axis=1)
    frame["low"] = frame[["open", "low", "close"]].min(axis=1)
    return _rows(frame)


def load_candles(snapshot: bool = False) -> dict:
    """``{"candles": [...], "source": str, "close_only": bool}``."""
    if not snapshot:
        path = m1_db_path()
        ohlc = read_ohlc(path)
        if ohlc:
            return {"candles": ohlc, "source": "module-1 raw_market_quotes (GC=F)", "close_only": False}
        try:
            from final.experiment.data import read_live
            live = read_live(path)
            return {"candles": from_close(live.index, live["gold_price"]), "close_only": True,
                    "source": "module-1 features_daily (giá đóng cửa)"}
        except (FileNotFoundError, ValueError):
            pass
    from final.data_pipeline.snapshot import load_snapshot
    from final.experiment.config import load_experiment

    gold, _, _ = load_snapshot(load_experiment()["data"]["snapshot"])
    return {"candles": from_close(gold.index, gold["gold_price"]), "close_only": True,
            "source": "snapshot luận văn (giá đóng cửa)"}

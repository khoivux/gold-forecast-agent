"""Collectors cho 4 nhóm nguồn: yfinance, FRED, GPR Index, GDELT."""
from __future__ import annotations

import logging
import time
from datetime import date, datetime, timedelta
from functools import wraps
from typing import Callable

import pandas as pd
import requests

from data_agent import config
from data_agent.storage import upsert_df

logger = logging.getLogger(__name__)


def retry(max_attempts: int = 3, base_delay: float = 2.0) -> Callable:
    """Retry với exponential backoff (2s, 4s, 8s...)."""
    def deco(fn: Callable) -> Callable:
        @wraps(fn)
        def wrapper(*args, **kwargs):
            for attempt in range(1, max_attempts + 1):
                try:
                    return fn(*args, **kwargs)
                except Exception as e:  # noqa: BLE001
                    if attempt == max_attempts:
                        raise
                    delay = base_delay * 2 ** (attempt - 1)
                    logger.warning("%s lỗi (%s) – thử lại sau %.0fs", fn.__name__, e, delay)
                    time.sleep(delay)
        return wrapper
    return deco


# ===================== 1. Thị trường (yfinance) =====================
@retry()
def fetch_market_quotes(start: str = config.DATA_START_DATE, end: str | None = None) -> pd.DataFrame:
    """Batch download nến ngày cho 6 mã. Trả về dạng long: date, asset, OHLCV."""
    import yfinance as yf

    tickers = list(config.MARKET_TICKERS)
    raw = yf.download(tickers, start=start, end=end, interval="1d",
                      group_by="ticker", auto_adjust=False, progress=False, threads=False)
    frames = []
    for tk, asset in config.MARKET_TICKERS.items():
        if tk not in raw.columns.get_level_values(0):
            logger.warning("Không có dữ liệu cho %s", tk)
            continue
        sub = raw[tk].dropna(subset=["Close"]).reset_index()
        sub = sub.rename(columns={"Date": "date", "Open": "open", "High": "high",
                                  "Low": "low", "Close": "close", "Volume": "volume"})
        sub["date"] = pd.to_datetime(sub["date"]).dt.strftime("%Y-%m-%d")
        sub["asset"] = asset
        frames.append(sub[["date", "asset", "open", "high", "low", "close", "volume"]])
    df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    logger.info("yfinance: %d dòng (%d mã)", len(df), len(frames))
    return df


# ===================== 2. Vĩ mô (FRED) =====================
@retry()
def fetch_fred_series(start: str = config.DATA_START_DATE) -> pd.DataFrame:
    if not config.FRED_API_KEY or config.FRED_API_KEY.startswith("your_"):
        logger.warning("Chưa có FRED_API_KEY trong .env – bỏ qua FRED")
        return pd.DataFrame(columns=["date", "series", "value"])
    from fredapi import Fred

    fred = Fred(api_key=config.FRED_API_KEY)
    frames = []
    for sid, (name, _lag) in config.FRED_SERIES.items():
        s = fred.get_series(sid, observation_start=start).dropna()
        frames.append(pd.DataFrame({"date": s.index.strftime("%Y-%m-%d"), "series": name, "value": s.values}))
        time.sleep(0.5)
    df = pd.concat(frames, ignore_index=True)
    logger.info("FRED: %d quan sát", len(df))
    return df


# ===================== 3. GPR Index =====================
@retry()
def fetch_gpr_daily() -> pd.DataFrame:
    path = config.EXTERNAL_DIR / "gpr_daily.xls"
    resp = requests.get(config.GPR_DAILY_URL, timeout=60, headers={"User-Agent": "Mozilla/5.0"})
    resp.raise_for_status()
    path.write_bytes(resp.content)
    df = pd.read_excel(path)
    cols = {c.lower(): c for c in df.columns}
    date_col = cols.get("date") or cols.get("day") or df.columns[0]
    out = pd.DataFrame({
        "date": pd.to_datetime(df[date_col]).dt.strftime("%Y-%m-%d"),
        "gprd": df[cols["gprd"]] if "gprd" in cols else None,
        "gprd_threat": df[cols["gprd_threat"]] if "gprd_threat" in cols else None,
        "gprd_act": df[cols["gprd_act"]] if "gprd_act" in cols else None,
    }).dropna(subset=["gprd"])
    logger.info("GPR Daily: %d ngày (%s → %s)", len(out), out["date"].min(), out["date"].max())
    return out


# ===================== 4. Tin tức (GDELT) =====================
NEWS_TOPICS: dict[str, list[str]] = {
    "gold_market": ["gold futures", "bullion", "gold market"],
    "monetary_policy": ["federal reserve", "interest rates", "treasury yields"],
    "geopolitics": ["sanctions", "missile", "military escalation", "invasion"],
}


def fetch_gdelt_news(day: date, max_records: int = 75) -> pd.DataFrame:
    """Lấy tin tiếng Anh trong cửa sổ phiên [t-1 17:00 NY, t 17:00 NY] ~ xấp xỉ theo ngày UTC."""
    from gdeltdoc import Filters, GdeltDoc

    gd = GdeltDoc()
    start = (day - timedelta(days=1)).strftime("%Y-%m-%d")
    end = day.strftime("%Y-%m-%d")
    frames = []
    for topic, kw in NEWS_TOPICS.items():
        try:
            f = Filters(keyword=kw, start_date=start, end_date=end,
                        num_records=max_records, language="English")
            arts = gd.article_search(f)
            if arts is None or arts.empty:
                continue
            arts = arts.assign(topic=topic)
            frames.append(arts)
        except Exception as e:  # noqa: BLE001
            logger.warning("GDELT lỗi topic=%s: %r", topic, e)
        time.sleep(10)  # GDELT rate-limit ~1 req/5s, để dư an toàn
    if not frames:
        return pd.DataFrame(columns=["date", "headline", "topic", "source", "url"])
    df = pd.concat(frames, ignore_index=True)
    df = df.rename(columns={"title": "headline", "domain": "source"})
    df["date"] = end
    df = df.drop_duplicates(subset=["url"]).drop_duplicates(subset=["headline"])
    return df[["date", "headline", "topic", "source", "url"]]


# ===================== Orchestration =====================
def collect_all(start: str = config.DATA_START_DATE, with_news_days: int = 0) -> dict[str, int]:
    """Chạy toàn bộ collectors và ghi vào SQLite. Trả về số dòng mỗi bảng."""
    stats: dict[str, int] = {}
    stats["raw_market_quotes"] = upsert_df(fetch_market_quotes(start), "raw_market_quotes")
    stats["raw_macro"] = upsert_df(fetch_fred_series(start), "raw_macro")
    try:
        stats["raw_gpr"] = upsert_df(fetch_gpr_daily(), "raw_gpr")
    except Exception as e:  # noqa: BLE001
        logger.error("GPR thất bại: %s", e)
        stats["raw_gpr"] = 0
    if with_news_days > 0:
        from features.evidence_store import save_news_evidence
        total = 0
        today = datetime.utcnow().date()
        for i in range(with_news_days):
            total += save_news_evidence(fetch_gdelt_news(today - timedelta(days=i)))
        stats["news_evidence"] = total
    return stats

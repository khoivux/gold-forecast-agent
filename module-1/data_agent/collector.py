"""Collectors: yfinance, FRED (dự phòng U.S. Treasury), ALFRED, GPR, NY Fed EFFR, SPDR GLD, CFTC, lịch sự kiện."""
from __future__ import annotations

import io
import logging
import socket
import time
import zipfile
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from functools import wraps
from typing import Callable

import pandas as pd
import requests

from data_agent import config
from data_agent.storage import log_ingest, upsert_df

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
    # Bỏ nến của ngày hiện tại ở New York: đó là giá đang giao dịch, chưa phải giá chốt
    today = pd.Timestamp.now(tz=config.SESSION_TZ).strftime("%Y-%m-%d")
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
        sub = sub[sub["date"] < today]
        frames.append(sub[["date", "asset", "open", "high", "low", "close", "volume"]])
    df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    logger.info("yfinance: %d dòng (%d mã)", len(df), len(frames))
    return df


# ===================== 2. Vĩ mô (FRED, dự phòng U.S. Treasury) =====================
def _http_get(url: str, user_agent: str = "Mozilla/5.0", timeout: int = 60) -> bytes:
    resp = requests.get(url, timeout=timeout, headers={"User-Agent": user_agent})
    resp.raise_for_status()
    return resp.content


def _long(dates, values, series: str) -> pd.DataFrame:
    """Chuẩn hoá một chuỗi về dạng bảng raw_macro (date, series, value), bỏ ô trống."""
    df = pd.DataFrame({"date": pd.to_datetime(list(dates)), "series": series,
                       "value": pd.to_numeric(pd.Series(list(values)), errors="coerce").to_numpy()})
    df = df.dropna(subset=["date", "value"]).drop_duplicates(subset=["date"], keep="last").sort_values("date")
    df["date"] = df["date"].dt.strftime("%Y-%m-%d")
    return df.reset_index(drop=True)


def _buffered(start: str) -> pd.Timestamp:
    return pd.Timestamp(start) - timedelta(days=config.BUFFER_DAYS)


@retry()
def _treasury_curve(curve: str, start: str) -> pd.DataFrame:
    """Đường cong lợi suất ngày của Bộ Tài chính Mỹ (nơi gốc mà FRED chép lại), ghép theo năm."""
    frames = []
    for year in range(pd.Timestamp(start).year, datetime.now(timezone.utc).year + 1):
        raw = _http_get(config.TREASURY_URL.format(year=year, kind=config.TREASURY_KIND[curve]))
        if not raw.strip():
            continue
        frame = pd.read_csv(io.BytesIO(raw))
        frame.index = pd.to_datetime(frame.pop("Date"), format="%m/%d/%Y")
        frames.append(frame)
    out = pd.concat(frames).sort_index()
    return out[~out.index.duplicated(keep="last")]


def fetch_treasury(series_id: str, name: str, start: str) -> pd.DataFrame:
    """Thay DGS2 / DFII10 / T10YIE (= danh nghĩa 10Y − thực 10Y, đúng cách FRED tính)."""
    curve, column = config.TREASURY_FALLBACK[series_id]
    if curve == "breakeven":
        values = (_treasury_curve("nominal", start)["10 Yr"] - _treasury_curve("real", start)["10 YR"]).round(2)
    else:
        values = _treasury_curve(curve, start)[column]
    values = values[values.index >= pd.Timestamp(start)]
    return _long(values.index, values.to_numpy(), name)


FRED_TIMEOUT = 30          # fredapi không đặt timeout: không có dòng này, mạng chặn FRED sẽ treo vô hạn
FRED_GIVE_UP_AFTER = 2     # số chuỗi lỗi liên tiếp thì thôi gọi FRED trong lượt này


@contextmanager
def _socket_timeout(seconds: float):
    previous = socket.getdefaulttimeout()
    socket.setdefaulttimeout(seconds)
    try:
        yield
    finally:
        socket.setdefaulttimeout(previous)


@retry(max_attempts=2)
def _fred_one(fred, series_id: str, name: str, start: str) -> pd.DataFrame:
    with _socket_timeout(FRED_TIMEOUT):
        s = fred.get_series(series_id, observation_start=start).dropna()
    return _long(s.index, s.to_numpy(), name)


def fetch_fred_series(start: str = config.DATA_START_DATE, failed: list[str] | None = None) -> pd.DataFrame:
    """Từng chuỗi độc lập; chuỗi cần cho feature được lấy từ Treasury nếu FRED lỗi hoặc thiếu key.

    Chuỗi không lấy được ghi vào `failed` (không chặn các chuỗi khác).
    """
    fred = None
    if config.FRED_API_KEY and not config.FRED_API_KEY.startswith("your_"):
        from fredapi import Fred

        fred = Fred(api_key=config.FRED_API_KEY)
    else:
        logger.warning("Chưa có FRED_API_KEY trong .env – chỉ lấy được các chuỗi có dự phòng Treasury")
    frames, in_a_row = [], 0
    for sid, (name, _lag) in config.FRED_SERIES.items():
        error: object = "thiếu FRED_API_KEY" if fred is None else "FRED không phản hồi"
        if fred is not None and in_a_row < FRED_GIVE_UP_AFTER:
            try:
                frames.append(_fred_one(fred, sid, name, start))
                in_a_row = 0
                time.sleep(0.5)
                continue
            except Exception as e:  # noqa: BLE001
                error, in_a_row = e, in_a_row + 1
        if sid in config.TREASURY_FALLBACK:
            logger.warning("FRED %s lỗi (%s) – dùng U.S. Treasury", sid, error)
            try:
                frames.append(fetch_treasury(sid, name, start))
                continue
            except Exception as e:  # noqa: BLE001
                error = e
        logger.error("Không lấy được %s: %s", sid, error)
        if failed is not None:
            failed.append(sid)
    if not frames:
        return pd.DataFrame(columns=["date", "series", "value"])
    df = pd.concat(frames, ignore_index=True)
    logger.info("FRED/Treasury: %d quan sát", len(df))
    return df


# ===================== 2b. EFFR (NY Fed), tấn vàng GLD (SPDR), vị thế đầu cơ (CFTC) =====================
@retry()
def fetch_nyfed_effr(start: str = config.DATA_START_DATE) -> pd.DataFrame:
    """Lãi suất Fed hiệu dụng theo ngày, lấy từ nơi công bố."""
    url = config.NYFED_EFFR_URL.format(start=_buffered(start).date().isoformat(),
                                       end=datetime.now(timezone.utc).date().isoformat())
    table = pd.read_csv(io.BytesIO(_http_get(url)))
    table = table[table["Rate Type"].astype(str).str.strip() == "EFFR"]
    return _long(pd.to_datetime(table["Effective Date"], format="%m/%d/%Y"), table["Rate (%)"], "effr")


@retry()
def fetch_gld_tonnes() -> pd.DataFrame:
    """Số tấn vàng quỹ GLD nắm giữ (toàn bộ lịch sử từ 18/11/2004). Bỏ dòng HOLIDAY và giá trị <= 0."""
    sheet = pd.read_excel(io.BytesIO(_http_get(config.GLD_ARCHIVE_URL)), sheet_name="US GLD Historical Archive")
    df = _long(pd.to_datetime(sheet["Date"], format="%d-%b-%Y", errors="coerce"), sheet["Tonnes of Gold"],
               "gld_tonnes")
    return df[df["value"] > 0]


@retry()
def fetch_cftc_net(start: str = config.DATA_START_DATE) -> pd.DataFrame:
    """(đầu cơ long − short) / open interest của vàng COMEX; theo tuần, ngày = thứ Ba chốt vị thế."""
    frames = []
    for year in range(_buffered(start).year, datetime.now(timezone.utc).year + 1):
        raw = _http_get(config.CFTC_URL.format(year=year), user_agent=config.CFTC_USER_AGENT)
        with zipfile.ZipFile(io.BytesIO(raw)) as archive:
            table = pd.read_csv(archive.open(archive.namelist()[0]), low_memory=False,
                                dtype={"CFTC Contract Market Code": str})  # giữ số 0 đầu của mã
        frames.append(table[table["CFTC Contract Market Code"].astype(str).str.strip() == config.CFTC_GOLD_CODE])
    cot = pd.concat(frames)
    net = (cot["Noncommercial Positions-Long (All)"] - cot["Noncommercial Positions-Short (All)"]) \
        / cot["Open Interest (All)"]
    return _long(pd.to_datetime(cot["As of Date in Form YYYY-MM-DD"]), net, "cftc_net")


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


# ===================== 3b. CPI vintage (ALFRED) =====================
@retry()
def fetch_cpi_vintage(series_id: str = "CPIAUCSL", name: str = "cpi") -> pd.DataFrame:
    """Bản công bố ĐẦU TIÊN của mỗi quan sát + ngày công bố thật (`realtime_start`) từ ALFRED.

    Thay cho lag cố định 45 ngày: CPI tháng m khả dụng đúng ngày BLS công bố.
    """
    if not config.FRED_API_KEY or config.FRED_API_KEY.startswith("your_"):
        logger.warning("Chưa có FRED_API_KEY – bỏ qua CPI vintage")
        return pd.DataFrame(columns=["series", "date", "realtime_start", "value"])
    from fredapi import Fred

    with _socket_timeout(FRED_TIMEOUT):
        allr = Fred(api_key=config.FRED_API_KEY).get_series_all_releases(series_id)
    first = allr.dropna(subset=["value"]).sort_values("realtime_start").groupby("date", as_index=False).first()
    out = pd.DataFrame({
        "series": name,
        "date": pd.to_datetime(first["date"]).dt.strftime("%Y-%m-%d"),
        "realtime_start": pd.to_datetime(first["realtime_start"]).dt.strftime("%Y-%m-%d"),
        "value": first["value"].astype(float),
    })
    logger.info("ALFRED %s: %d bản công bố đầu tiên", series_id, len(out))
    return out


# ===================== 3c. Lịch sự kiện (CPI/NFP từ FRED, FOMC từ Fed) =====================
_MONTH_NUM = {m: i for i, m in enumerate(
    ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], 1)}
_MON = r"[A-Z][a-z]{2,8}"


def _month(token: str) -> int:
    return _MONTH_NUM[token.strip().lower()[:3]]


def parse_fomc_dates(html: str, year: int) -> list[str]:
    """Ngày QUYẾT ĐỊNH (ngày cuối kỳ họp LỊCH) của năm `year` từ trang lịch của Fed.

    - Trang hiện hành (2021+): "<Month D-D> Statement:" ; kỳ họp qua tháng viết "Apr/May 30-1".
    - Trang lịch sử (<2021): "<Month D-D> Meeting - <year>".
    Họp bất thường (Conference Call) bị loại có chủ đích: không nằm trong lịch biết trước.
    """
    import re

    text = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", html))
    start = text.find(f"{year} FOMC Meetings")
    if start >= 0:
        nxt = re.search(r"\d{4} FOMC Meetings", text[start + 20:])  # tiêu đề năm kế tiếp
        text = text[start: start + 20 + nxt.start()] if nxt else text[start:]
        pattern = rf"({_MON}(?:/{_MON})?)\s+(\d{{1,2}})(?:\s*-\s*(\d{{1,2}}))?\*?\s+Statement:"
    else:
        pattern = rf"({_MON})\s+(\d{{1,2}})(?:\s*-\s*(?:({_MON})\s+)?(\d{{1,2}}))?\s+Meeting\s*-\s*{year}"
    out: set[str] = set()
    matches = list(re.finditer(pattern, text))
    if start >= 0:  # kỳ họp tương lai chưa có link "Statement:" -> "Month D-D" đứng trước tháng kế tiếp / dấu * / Note
        matches += list(re.finditer(
            rf"({_MON}(?:/{_MON})?)\s+(\d{{1,2}})-(\d{{1,2}})\*?(?=\s+(?:{_MON}\s+\d|\*|Note:|\d{{4}}\s+FOMC)|\s*$)", text))
    for m in matches:
        try:
            if start >= 0:
                tok, d1, d2 = m.group(1), m.group(2), m.group(3)
                mon = _month(tok.split("/")[-1])      # "Apr/May 30-1" -> tháng kết thúc = May
                day = int(d2 or d1)
            else:
                tok, d1, tok2, d2 = m.group(1), m.group(2), m.group(3), m.group(4)
                mon = _month(tok2 or tok)
                day = int(d2 or d1)
            out.add(datetime(year, mon, day).strftime("%Y-%m-%d"))
        except (KeyError, ValueError):
            continue
    return sorted(out)


@retry()
def fetch_event_calendar(start_year: int = config.CALENDAR_START_YEAR) -> pd.DataFrame:
    """Lịch CPI/NFP (FRED `release/dates`, gồm cả lịch tương lai) và FOMC (trang lịch của Fed)."""
    rows: list[tuple[str, str]] = []
    if config.FRED_API_KEY and not config.FRED_API_KEY.startswith("your_"):
        for event, rid in config.CALENDAR_RELEASES.items():
            r = requests.get("https://api.stlouisfed.org/fred/release/dates", timeout=60, params={
                "release_id": rid, "api_key": config.FRED_API_KEY, "file_type": "json",
                "include_release_dates_with_no_data": "true", "realtime_start": f"{start_year}-01-01",
                "realtime_end": "9999-12-31", "limit": 10000, "sort_order": "asc"})
            r.raise_for_status()
            rows += [(d["date"], event) for d in r.json().get("release_dates", [])]
    this_year = datetime.now(timezone.utc).year
    current = requests.get(config.FOMC_CALENDAR_URL, timeout=60, headers={"User-Agent": "Mozilla/5.0"})
    current.raise_for_status()
    for y in range(start_year, this_year + 2):
        html = current.text
        if y < 2021:  # trang hiện hành chỉ chứa 2021+
            h = requests.get(config.FOMC_HISTORICAL_URL.format(year=y), timeout=60, headers={"User-Agent": "Mozilla/5.0"})
            if h.status_code != 200:
                logger.warning("Không tải được lịch FOMC %d (HTTP %s)", y, h.status_code)
                continue
            html = h.text
        rows += [(d, "fomc") for d in parse_fomc_dates(html, y)]
    df = pd.DataFrame(rows, columns=["date", "event"]).drop_duplicates()
    logger.info("Event calendar: %s", df["event"].value_counts().to_dict())
    return df


# ===================== Orchestration =====================
def collect_all(start: str = config.DATA_START_DATE) -> dict[str, int]:
    """Chạy toàn bộ collectors và ghi vào SQLite. Lỗi một nguồn không chặn các nguồn còn lại.

    Trả về số dòng mỗi bảng; nguồn lỗi có số dòng 0 và được liệt kê trong `stats["_errors"]` (list[str])
    khi gọi qua `collect_all_with_errors`.
    """
    stats, _ = collect_all_with_errors(start)
    return stats


def collect_all_with_errors(start: str = config.DATA_START_DATE) -> tuple[dict[str, int], dict[str, str]]:
    stats: dict[str, int] = {}
    errors: dict[str, str] = {}

    def run(source: str, fn: Callable[[], int], table: str | None = None) -> None:
        table = table or source
        try:
            stats[source] = fn()
            log_ingest(source, table, stats[source], True)
        except Exception as e:  # noqa: BLE001
            logger.error("Nguồn %s thất bại: %s", source, e)
            stats[source] = 0
            errors[source] = repr(e)
            log_ingest(source, table, 0, False, repr(e))

    fred_failed: list[str] = []
    run("raw_market_quotes", lambda: upsert_df(fetch_market_quotes(start), "raw_market_quotes"))
    run("raw_macro", lambda: upsert_df(fetch_fred_series(start, fred_failed), "raw_macro"))
    if fred_failed:
        errors["raw_macro"] = f"không lấy được: {', '.join(fred_failed)}"
        log_ingest("raw_macro", "raw_macro", 0, False, errors["raw_macro"])
    run("effr", lambda: upsert_df(fetch_nyfed_effr(start), "raw_macro"), "raw_macro")
    run("gld_tonnes", lambda: upsert_df(fetch_gld_tonnes(), "raw_macro"), "raw_macro")
    run("cftc_net", lambda: upsert_df(fetch_cftc_net(start), "raw_macro"), "raw_macro")
    run("raw_gpr", lambda: upsert_df(fetch_gpr_daily(), "raw_gpr"))
    run("raw_macro_vintage", lambda: upsert_df(fetch_cpi_vintage(), "raw_macro_vintage"))
    run("event_calendar", lambda: upsert_df(fetch_event_calendar(), "event_calendar"))
    if errors:
        logger.warning("Các nguồn lỗi: %s", errors)
    return stats, errors

"""Download the raw daily series ocl-xai needs.

Sources match data-pipeline's collector so the two modules never disagree about what
"the gold price" is:

  - gold / dxy / vix : yfinance (``GC=F``, ``DX-Y.NYB``, ``^VIX``)
  - real yield       : FRED ``DFII10`` via the keyless CSV endpoint

FRED is read through ``fredgraph.csv`` rather than ``fredapi`` so ocl-xai runs
without an API key; data-pipeline keeps the keyed client for its larger series list.

LBMA's ``prices.lbma.org.uk`` JSON is the better-timestamped source (a 15:00
London auction rather than a futures close) and is kept in ``fetch_lbma`` for
reference, but as of 2026-10 it answers 403 to non-browser clients, so it is not
wired into the default pipeline.

Nothing here interpolates or forward fills; that belongs to ``align.py``.
"""

from __future__ import annotations

import io
import json
import subprocess
import time
import urllib.request
import warnings
from pathlib import Path

import pandas as pd

FRED_CSV = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"
BROWSER_UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
)
TIMEOUT = 60


def _get_curl(url: str) -> bytes:
    """Fallback transport.

    On some Windows setups ``urllib`` stalls on FRED while curl answers in well
    under a second, so curl is tried before giving up rather than after a crash.
    """
    result = subprocess.run(
        ["curl", "-sSL", "--max-time", str(TIMEOUT), "--retry", "2",
         "-A", BROWSER_UA, url],
        capture_output=True,
        check=False,
    )
    if result.returncode != 0 or not result.stdout:
        raise RuntimeError(
            f"curl failed ({result.returncode}): {result.stderr.decode()[:200]}"
        )
    return result.stdout


def _get(url: str, attempts: int = 3) -> bytes:
    """GET with retries, then a curl fallback. Public endpoints stall often."""
    last: Exception | None = None
    for attempt in range(attempts):
        try:
            request = urllib.request.Request(url, headers={"User-Agent": BROWSER_UA})
            with urllib.request.urlopen(request, timeout=TIMEOUT) as response:
                return response.read()
        except Exception as error:  # noqa: BLE001 - retry on anything transient
            last = error
            if attempt < attempts - 1:
                time.sleep(2 ** attempt)

    try:
        return _get_curl(url)
    except Exception as error:  # noqa: BLE001
        raise RuntimeError(f"GET failed (urllib and curl): {url}") from error or last


_GPR_CACHE = "data/raw/_gpr_daily.xls"


def _clean(series: pd.Series, name: str) -> pd.Series:
    series = pd.to_numeric(series, errors="coerce").dropna()
    series.index = pd.DatetimeIndex(series.index).tz_localize(None).normalize()
    series = series[~series.index.duplicated(keep="last")].sort_index()
    series.name = name
    return series


def fetch_fred(series_id: str, name: str) -> pd.Series:
    """One FRED series. The CSV endpoint needs no API key."""
    raw = _get(FRED_CSV.format(series_id=series_id))
    frame = pd.read_csv(io.BytesIO(raw), parse_dates=[0], index_col=0)
    return _clean(frame.iloc[:, 0], name)


GPR_DAILY_URL = "https://www.matteoiacoviello.com/gpr_files/data_gpr_daily_recent.xls"


def fetch_gpr(column: str, name: str) -> pd.Series:
    """One column of the daily Geopolitical Risk index (Caldara & Iacoviello 2022).

    Taken from data-pipeline, which already had this wired up — the only
    alternative-data source in the team that is a single public file rather
    than a metered API, and the one information class this project's features
    were missing entirely. Everything here so far is price or macro: gold,
    dollar, yields, equity, oil. GPR is built from newspaper text, so it is a
    genuinely different channel rather than another transform of the same
    prices, and gold is the asset the safe-haven story is about.

    Daily coverage runs from 1985, which spans the whole evaluation period.
    ``GPRD_THREAT`` and ``GPRD_ACT`` are reported separately because the paper
    finds threats move asset prices more than realised acts do — an act is
    usually already priced by the time it happens.

    **A limitation that must be stated in the report:** this series is
    *revised*. The authors rebuild history when the index is updated, so the
    value in today's file is not the value an observer would have seen in 2018.
    ``publication_lag_days`` handles release timing; it cannot handle revision.
    Every other series in this project is point-in-time; this one is not, and a
    result that depends on it carries that caveat.

    The workbook is downloaded once and cached, so three configured columns
    cost one request.
    """
    cache = Path(_GPR_CACHE)
    cache.parent.mkdir(parents=True, exist_ok=True)
    if not cache.exists():
        cache.write_bytes(_get(GPR_DAILY_URL))

    frame = pd.read_excel(cache)
    lookup = {str(c).strip().upper(): c for c in frame.columns}
    key = column.strip().upper()
    if key not in lookup:
        raise ValueError(f"column {column!r} not in GPR workbook: {list(frame.columns)}")

    # DAY is an integer yyyymmdd.
    index = pd.to_datetime(frame[lookup["DAY"]].astype("Int64").astype(str),
                           format="%Y%m%d", errors="coerce")
    out = pd.Series(frame[lookup[key]].to_numpy(), index=index)
    return _clean(out.dropna(), name)


def fetch_yfinance(ticker: str, name: str, start: str) -> pd.Series:
    """Daily close for one ticker.

    ``auto_adjust=False`` keeps the raw close: these are futures and indices, not
    dividend-paying equities, so adjustment would only add a silent transform.
    """
    import yfinance as yf

    frame = None
    for attempt in range(4):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            frame = yf.download(
                ticker, start=start, progress=False, auto_adjust=False, threads=False
            )
        if frame is not None and len(frame):
            break
        if attempt < 3:
            time.sleep(2 ** attempt)

    if frame is None or len(frame) == 0:
        raise RuntimeError(f"yfinance returned nothing for {ticker}")

    close = frame["Close"]
    if isinstance(close, pd.DataFrame):  # MultiIndex columns on single-ticker pulls
        close = close.iloc[:, 0]
    return _clean(close, name)


def fetch_yfinance_ohlc(ticker: str, start: str) -> pd.DataFrame:
    """Daily open / high / low / close for one ticker (round 27).

    ``fetch_yfinance`` keeps the close only. The day's range carries far more
    information about that day's volatility than the close-to-close change, so
    range-based estimators (Parkinson 1980, Garman-Klass 1980) need the full bar.
    """
    import yfinance as yf

    frame = None
    for attempt in range(4):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            frame = yf.download(ticker, start=start, progress=False, auto_adjust=False,
                                threads=False)
        if frame is not None and len(frame):
            break
        if attempt < 3:
            time.sleep(2 ** attempt)
    if frame is None or len(frame) == 0:
        raise RuntimeError(f"yfinance returned nothing for {ticker}")
    if isinstance(frame.columns, pd.MultiIndex):
        frame.columns = frame.columns.get_level_values(0)
    out = frame[["Open", "High", "Low", "Close"]].rename(columns=str.lower)
    out.index = pd.DatetimeIndex(out.index).tz_localize(None).normalize()
    return out[~out.index.duplicated(keep="last")].sort_index().dropna()


def fetch_lbma(url: str, value_index: int = 0, name: str = "gold") -> pd.Series:
    """LBMA fix prices; ``v`` is [USD, GBP, EUR].

    Kept for reference. The endpoint currently rejects non-browser clients.
    """
    records = json.loads(_get(url))
    rows = [
        (record["d"], float(record["v"][value_index]))
        for record in records
        if record.get("v") and record["v"][value_index] is not None
    ]
    return _clean(pd.Series(dict(rows)), name)


RISKLAB_URL = "https://dachxiu.chicagobooth.edu/data.php?ticker={root}&ft=1"
BEX_URL = ("https://www.nancyxu.net/_files/ugd/"
           "efd0b7_0a8d3633a3ad4be7b8f536261e500250.xlsx?dn=BEX_Indices_20261005.xlsx")


def fetch_risklab(root: str = "GC") -> pd.DataFrame:
    """Daily realized volatility of a futures contract from Dacheng Xiu's Risk Lab.

    The source the gold-volatility literature uses (Gupta & Pierdzioch 2022):
    estimates from intraday trades, annualised. Columns kept: ``rv5`` (5-minute
    trades), ``qmle`` (QMLE on all trades) and ``trades`` (count). The site is
    for research use only, so the file stays in ``data/raw`` and out of git.
    Coverage for GC ends 2023-05-26 at the time of writing.
    """
    text = _get(RISKLAB_URL.format(root=root)).decode()
    rows = [line.split() for line in text.split("\n")[6:]]
    rows = [r for r in rows if len(r) >= 14]
    frame = pd.DataFrame({
        "rv5": [float(r[5]) for r in rows],
        "qmle": [float(r[2]) for r in rows],
        "trades": [float(r[13]) for r in rows],
    }, index=pd.to_datetime([r[1] for r in rows], format="%Y%m%d"))
    return frame[~frame.index.duplicated(keep="last")].sort_index()


CBOE_INDEX_URL = "https://cdn-api.cboe.com/api/global/us_indices/daily_prices/{symbol}_History.csv"


def fetch_cboe_index(symbol: str, name: str) -> pd.Series:
    """Daily close of a CBOE index from CBOE's own history file (e.g. ``GVZ``).

    The publisher's file, used when FRED's mirror is unreachable. Note GVZ here
    starts 2009-09-18, later than FRED's GVZCLS (2008-06).
    """
    frame = pd.read_csv(io.BytesIO(_get(CBOE_INDEX_URL.format(symbol=symbol))))
    out = pd.Series(frame.iloc[:, 1].to_numpy(),
                    index=pd.to_datetime(frame.iloc[:, 0], format="%m/%d/%Y"))
    return _clean(out, name)


def fetch_bex() -> pd.DataFrame:
    """Daily risk-aversion and uncertainty indices of Bekaert, Engstrom & Xu (2022).

    Used by Demirer et al. (2019) to forecast realized gold volatility. The
    weights that combine the financial instruments are estimated by GMM on the
    full sample, so the history carries a mild look-ahead in those weights; the
    report has to say so.
    """
    frame = pd.read_excel(io.BytesIO(_get(BEX_URL)), sheet_name="DATA_PLOT_daily",
                          usecols=[0, 1, 2]).dropna()
    frame.columns = ["day", "ra_bex", "unc_bex"]
    frame.index = pd.to_datetime(frame.pop("day").astype("int64").astype(str), format="%Y%m%d")
    return frame.sort_index()


def download_all(
    config: dict, out_dir: Path, refresh: bool = False
) -> dict[str, pd.Series]:
    """Fetch every configured source and cache each one as its own CSV.

    An already-downloaded CSV is reused unless ``refresh`` is set, so a network
    failure part-way through does not throw away the series that did arrive.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    data_cfg = config["data"]
    start = data_cfg["start"]
    series: dict[str, pd.Series] = {}

    for name, spec in data_cfg["sources"].items():
        cached = out_dir / f"{name}.csv"
        if cached.exists() and not refresh:
            data = _clean(
                pd.read_csv(cached, parse_dates=[0], index_col=0).iloc[:, 0], name
            )
            series[name] = data
            print(
                f"  {name:12} {data.index.min().date()} -> {data.index.max().date()}  "
                f"{len(data):>6} rows   [cached]"
            )
            continue

        kind = spec["kind"]
        if kind == "yfinance":
            data = fetch_yfinance(spec["ticker"], name, start)
        elif kind == "fred":
            data = fetch_fred(spec["series_id"], name)
        elif kind == "gpr":
            data = fetch_gpr(spec["column"], name)
        elif kind == "lbma":
            data = fetch_lbma(spec["url"], spec.get("value_index", 0), name)
        else:
            raise ValueError(f"unknown source kind {kind!r} for {name!r}")

        series[name] = data
        data.to_csv(out_dir / f"{name}.csv", header=True)
        print(
            f"  {name:12} {data.index.min().date()} -> {data.index.max().date()}  "
            f"{len(data):>6} rows   [{spec['name']}]"
        )

    return series

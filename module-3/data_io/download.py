"""Download the raw daily series module-3 needs.

Sources match module-1's collector so the two modules never disagree about what
"the gold price" is:

  - gold / dxy / vix : yfinance (``GC=F``, ``DX-Y.NYB``, ``^VIX``)
  - real yield       : FRED ``DFII10`` via the keyless CSV endpoint

FRED is read through ``fredgraph.csv`` rather than ``fredapi`` so module-3 runs
without an API key; module-1 keeps the keyed client for its larger series list.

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

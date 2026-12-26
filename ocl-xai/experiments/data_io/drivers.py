"""Round 30: four driver series no earlier round had, as dimensionless daily columns.

Each one is a channel the gold literature names that the project's sources did
not cover:

* **ETF demand** - ounces held by SPDR Gold Trust (GLD), from the trust's own
  historical archive. A creation or redemption is investment demand for metal.
* **Speculative positioning** - CFTC Commitments of Traders, legacy report,
  COMEX gold (code 088691): non-commercial long minus short over open interest.
* **Policy uncertainty** - Baker, Bloom & Davis daily news-based US EPU index.
* **Policy rate** - New York Fed effective federal funds rate (EFFR).

Publication timing decides the lag, as in ``align``: the value used on session t
is the latest one *dated* at least ``lag`` calendar days earlier.

* GLD holdings are posted after the US close -> 1 day.
* CFTC positions are as of Tuesday and released Friday 15:30 ET, after the
  COMEX settlement; holidays push the release to Monday -> 7 days (the
  following Tuesday), never earlier than the release.
* EPU is built from the previous day's newspapers -> 1 day.
* EFFR for day d is published at 9:00 ET on d+1 -> 1 day.

Like the GVZ columns (``align.add_gvz_columns``) these are added to the frame as
derived columns, 0 before a series exists, so ``align`` never drops rows for a
late starter. The transforms that need history (EPU against its 30-session
mean, the 20-session EFFR change) are left to the online feature builder; the
two that are already dimensionless are finished here:

``gldf``  5-session log change of GLD tonnes (net ETF flow). 0 for the first
          60 sessions after the 2004-11-18 launch, when holdings went from 8 to
          over 100 tonnes as the trust was seeded - a launch, not a flow.
``cftcn`` (non-commercial long - short) / open interest, in [-1, 1].
``epu``   daily EPU level (lagged).
``effr``  EFFR in percent (lagged).
"""

from __future__ import annotations

import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

GOLD_COT_CODE = "088691"
GLD_LAUNCH_SESSIONS = 60
DRIVER_COLUMNS = ("gldf", "cftcn", "epu", "effr")


def load_gld_tonnes(path: Path) -> pd.Series:
    """SPDR's 'US GLD Historical Archive' sheet -> tonnes of gold held, by date."""
    sheet = pd.read_excel(path, sheet_name="US GLD Historical Archive")
    dates = pd.to_datetime(sheet["Date"], format="%d-%b-%Y", errors="coerce")
    tonnes = pd.to_numeric(sheet["Tonnes of Gold"], errors="coerce")
    out = pd.Series(tonnes.to_numpy(), index=dates, name="gld_tonnes")
    out = out[out.index.notna() & (out > 0)].sort_index()
    return out[~out.index.duplicated(keep="last")]


def load_cftc_net(folder: Path) -> pd.Series:
    """Legacy futures-only COT files (deacotYYYY.zip) -> net speculative share of OI."""
    rows = []
    for file in sorted(folder.glob("deacot*.zip")):
        with zipfile.ZipFile(file) as archive:
            table = pd.read_csv(archive.open(archive.namelist()[0]), low_memory=False)
        code = table["CFTC Contract Market Code"].astype(str).str.strip()
        rows.append(table[code == GOLD_COT_CODE])
    cot = pd.concat(rows)
    dates = pd.to_datetime(cot["As of Date in Form YYYY-MM-DD"])
    net = (cot["Noncommercial Positions-Long (All)"] - cot["Noncommercial Positions-Short (All)"]) \
        / cot["Open Interest (All)"]
    out = pd.Series(net.to_numpy(dtype=float), index=dates, name="cftc_net").sort_index()
    return out[~out.index.duplicated(keep="last")]


def load_epu(path: Path) -> pd.Series:
    table = pd.read_csv(path)
    dates = pd.to_datetime(table[["year", "month", "day"]])
    out = pd.Series(table["daily_policy_index"].to_numpy(dtype=float), index=dates, name="epu")
    return out.sort_index()


def load_effr(path: Path) -> pd.Series:
    """NY Fed rate export (newest first) -> EFFR in percent, oldest first."""
    table = pd.read_csv(path)
    table = table[table["Rate Type"].astype(str).str.strip() == "EFFR"]
    dates = pd.to_datetime(table["Effective Date"], format="%m/%d/%Y")
    out = pd.Series(pd.to_numeric(table["Rate (%)"], errors="coerce").to_numpy(), index=dates,
                    name="effr").dropna().sort_index()
    return out[~out.index.duplicated(keep="last")]


def _lagged(series: pd.Series, index: pd.DatetimeIndex, lag_days: int) -> pd.Series:
    """Latest value dated at least ``lag_days`` calendar days before each session."""
    value = series.sort_index().asof(index - pd.Timedelta(days=lag_days))
    value.index = index
    return value


def add_driver_columns(frame: pd.DataFrame, folder: Path, lags: dict | None = None) -> pd.DataFrame:
    """Append ``DRIVER_COLUMNS`` to an aligned frame (see module docstring)."""
    lags = {"gld": 1, "cftc": 7, "epu": 1, "effr": 1, **(lags or {})}
    out = frame.copy()

    tonnes = _lagged(load_gld_tonnes(folder / "gld" / "gld_historical_archive.xlsx"),
                     frame.index, lags["gld"])
    log_t = np.log(tonnes)
    flow = log_t - log_t.shift(5)
    seen = tonnes.notna().cumsum()
    out["gldf"] = flow.where(seen > GLD_LAUNCH_SESSIONS).fillna(0.0)

    out["cftcn"] = _lagged(load_cftc_net(folder / "cftc"), frame.index, lags["cftc"]).fillna(0.0)
    # EPU and EFFR start before 2003, so after the lag there is nothing to fill;
    # ffill only guards a missing day inside the sample.
    out["epu"] = _lagged(load_epu(folder / "epu" / "All_Daily_Policy_Data.csv"),
                         frame.index, lags["epu"]).ffill()
    out["effr"] = _lagged(load_effr(folder / "fedfunds" / "effr_nyfed.csv"),
                          frame.index, lags["effr"]).ffill()
    if out[list(DRIVER_COLUMNS)].isna().any().any():
        raise ValueError("driver columns have gaps after lagging")
    return out

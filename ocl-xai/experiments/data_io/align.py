"""Align the raw series onto the gold trading calendar.

Two rules from the spec, both about leakage rather than convenience:

1. **Gold's calendar is the master.** LBMA follows UK holidays and FRED follows US
   ones, so an inner join would silently drop ~9% of sessions. Only days where
   gold actually traded become rows.

2. **Forward fill only.** ``interpolate`` averages the value before and after a
   gap, which means tomorrow's number fills today's hole. Every result after that
   is contaminated. This module never calls it.

A third rule is enforced here rather than in the feature layer: each exogenous
series is shifted by its ``publication_lag_days``. The gold PM fix is struck at
15:00 London (10:00 ET), *before* the US session closes, so the VIX close and the
FRED yields stamped with day ``t`` are not knowable at the moment day ``t``'s gold
price is set. Shifting by one day costs a single day of information and makes the
pipeline leak-free under either anchoring convention.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd


@dataclass
class AlignmentReport:
    """What the alignment did, so the numbers can go straight into the thesis."""

    n_sessions: int
    first: pd.Timestamp
    last: pd.Timestamp
    filled: dict[str, int] = field(default_factory=dict)
    lagged: dict[str, int] = field(default_factory=dict)

    def __str__(self) -> str:
        lines = [
            f"  sessions : {self.n_sessions}",
            f"  range    : {self.first.date()} -> {self.last.date()}",
        ]
        for name, count in self.filled.items():
            share = 100.0 * count / self.n_sessions if self.n_sessions else 0.0
            lines.append(
                f"  {name:12} forward-filled {count:>4} sessions ({share:.1f}%), "
                f"lagged {self.lagged.get(name, 0)}d"
            )
        return "\n".join(lines)


def align(
    series: dict[str, pd.Series],
    config: dict,
    apply_publication_lag: bool = True,
) -> tuple[pd.DataFrame, AlignmentReport]:
    """Build the aligned daily table. Returns the frame and a quality report."""
    data_cfg = config["data"]
    gold = series["gold"].sort_index()

    start = pd.Timestamp(data_cfg["start"])
    calendar = gold.index[gold.index >= start]
    # Round 27: sessions the exchange did not settle but the vendor still lists
    # (a repeated price on a holiday). An empty list is the pre-round-27 behaviour.
    dropped = pd.DatetimeIndex(pd.to_datetime(data_cfg.get("drop_sessions") or []))
    calendar = calendar[~calendar.isin(dropped)]
    if len(calendar) == 0:
        raise ValueError(f"no gold sessions on or after {start.date()}")

    frame = pd.DataFrame(index=calendar)
    frame.index.name = "timestamp"
    frame["gold_price"] = gold.reindex(calendar)

    report = AlignmentReport(
        n_sessions=len(calendar), first=calendar[0], last=calendar[-1]
    )

    for name, raw in series.items():
        if name == "gold":
            continue
        lag = int(data_cfg["sources"][name].get("publication_lag_days", 0))
        lag = lag if apply_publication_lag else 0

        shifted = raw.copy()
        if lag:
            # Move the stamp forward: a value observed on day d is only usable
            # from day d + lag onwards.
            shifted.index = shifted.index + pd.Timedelta(days=lag)
            shifted = shifted[~shifted.index.duplicated(keep="last")]

        # reindex onto the union first so ffill can see values that fall on days
        # the gold market was closed, then take the gold calendar back out.
        union = shifted.index.union(calendar)
        column = shifted.reindex(union).ffill().reindex(calendar)

        before = shifted.reindex(calendar).notna().sum()
        report.filled[name] = int(column.notna().sum() - before)
        report.lagged[name] = lag
        frame[name] = column

    # A leading stretch can still be NaN when an exogenous series starts later
    # than gold; those rows have no usable features and are dropped outright.
    frame = frame.dropna()
    if frame.empty:
        raise ValueError("alignment produced no complete rows")

    report.n_sessions = len(frame)
    report.first, report.last = frame.index[0], frame.index[-1]

    _assert_no_lookahead(frame)
    return frame, report


def add_gvz_columns(frame: pd.DataFrame, gvz: pd.Series, lag_days: int = 1) -> pd.DataFrame:
    """Round 27: two dimensionless inputs from CBOE's gold implied volatility (GVZ).

    ``gvzr`` = ln(GVZ / 100 / sqrt(252)) - ln(sd of the last 20 gold log returns):
    implied against trailing realized volatility. ``gvzd`` = the 5-session change
    in ln GVZ. GVZ closes after the COMEX settlement, so the value used on day t
    is the latest one dated at least ``lag_days`` calendar days earlier. Before
    GVZ exists (2009-09) both are 0, so models seeded on 2003-2008 start with no
    weight on them and learn it online.
    """
    import numpy as np

    prev = gvz.sort_index().asof(frame.index - pd.Timedelta(days=lag_days))
    prev.index = frame.index
    sd20 = np.log(frame["gold_price"]).diff().rolling(20).std(ddof=1)
    lg = np.log(prev)
    out = frame.copy()
    out["gvzr"] = (lg - np.log(100 * np.sqrt(252)) - np.log(sd20)).fillna(0.0)
    out["gvzd"] = (lg - lg.shift(5)).fillna(0.0)
    return out


def _assert_no_lookahead(frame: pd.DataFrame) -> None:
    """Cheap structural checks that catch the usual alignment mistakes."""
    if not frame.index.is_monotonic_increasing:
        raise AssertionError("timestamps are not sorted ascending")
    if frame.index.has_duplicates:
        raise AssertionError("duplicate timestamps in aligned frame")
    if frame.isna().any().any():
        raise AssertionError("NaN survived alignment; ffill did not cover every gap")
    if (frame["gold_price"] <= 0).any():
        raise AssertionError("non-positive gold price; log-return would be undefined")


def save(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=True)


def load(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path, parse_dates=["timestamp"], index_col="timestamp")
    _assert_no_lookahead(frame)
    return frame

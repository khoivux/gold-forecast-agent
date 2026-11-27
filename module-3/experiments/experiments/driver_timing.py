"""Round 30 diagnostic: the drivers explain gold on the SAME day, not the next one.

Round 30 found that fifteen economic drivers make M2's next-day forecast worse,
not better. That is not the same as "the drivers do not matter". This script
separates the two with a plain in-sample OLS on 2009-2026 (no forecasting, no
lag for publication, every value as stamped by its source):

    same day   r_gold(t) ~ driver changes on day t
    next day   r_gold(t) ~ driver changes on day t-1
    pipeline   r_gold(t) ~ driver changes on day t-2   (what the forecaster
               actually sees: origin t-1, values published with a 1-day lag)

If the first R^2 is large and the second is close to zero, the drivers move
gold but the market prices them within the day - the textbook reading of an
efficient market, and the reason a forecaster that only sees t-1 cannot use
them. In-sample R^2 of the lagged regression is an upper bound on what any
linear forecast from these inputs could achieve out of sample.

Caveat on timing: COMEX settles at 13:30 ET, the dollar index and the S&P at
16:00-17:00 ET, so "same day" includes a few hours after gold's close. That
inflates the same-day R^2 and leaks into the next-day one: a yield move at
15:00 ET on day t-1 reaches gold only in day t's settlement. That part is
non-synchronous closing times, not predictability, and the pipeline's 1-day
publication lag removes it - hence the third line.

    python experiments/driver_timing.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
START, END = "2009-01-01", "2026-12-31"

# name -> (file, transform): "ret" log change, "diff" first difference
DRIVERS = {"dxy": ("dxy.csv", "ret"), "sp500": ("sp500.csv", "ret"), "oil": ("oil.csv", "ret"),
           "real_yield": ("real_yield.csv", "diff"), "breakeven": ("breakeven.csv", "diff"),
           "nominal_2y": ("nominal_2y.csv", "diff"), "vix": ("vix.csv", "diff")}


def read(file: str) -> pd.Series:
    s = pd.read_csv(RAW / file, index_col=0, parse_dates=True).iloc[:, 0].astype(float)
    return s[~s.index.duplicated(keep="last")].sort_index()


def r2(y: np.ndarray, x: np.ndarray) -> float:
    x = np.column_stack([np.ones(len(y)), x])
    beta, *_ = np.linalg.lstsq(x, y, rcond=None)
    e = y - x @ beta
    return 1.0 - float(e @ e) / float(((y - y.mean()) ** 2).sum())


def main() -> None:
    gold = read("gold.csv")
    gold = gold[gold > 0]
    r = np.log(gold).diff().rename("gold")
    cols = {}
    for name, (file, kind) in DRIVERS.items():
        s = read(file).reindex(gold.index).ffill()   # gold's calendar; no interpolation
        if kind == "ret":
            s = s.where(s > 0)
            cols[name] = np.log(s).diff()
        else:
            cols[name] = s.diff()
    x = pd.DataFrame(cols)
    frame = pd.concat([r, x, x.shift(1).add_suffix("_lag1"), x.shift(2).add_suffix("_lag2")],
                      axis=1).loc[START:END].dropna()
    y = frame["gold"].to_numpy()
    same = frame[list(DRIVERS)].to_numpy()
    nxt = frame[[f"{n}_lag1" for n in DRIVERS]].to_numpy()
    seen = frame[[f"{n}_lag2" for n in DRIVERS]].to_numpy()

    print(f"OLS trong mau, {len(y)} phien {frame.index[0].date()} -> {frame.index[-1].date()}")
    print(f"  R2 cung ngay  (yeu to ngay t   -> vang ngay t): {100 * r2(y, same):6.2f}%")
    print(f"  R2 ngay hom sau (yeu to ngay t-1 -> vang ngay t): {100 * r2(y, nxt):6.2f}%")
    print(f"  R2 pipeline     (yeu to ngay t-2 -> vang ngay t): {100 * r2(y, seen):6.2f}%")
    print("\nTung yeu to (tuong quan voi log return vang):")
    print(f"  {'yeu to':<12} {'cung ngay':>10} {'tre 1 ngay':>11} {'tre 2 ngay':>11}")
    rows = []
    for n in DRIVERS:
        c0 = float(np.corrcoef(y, frame[n])[0, 1])
        c1 = float(np.corrcoef(y, frame[f"{n}_lag1"])[0, 1])
        c2 = float(np.corrcoef(y, frame[f"{n}_lag2"])[0, 1])
        rows.append({"driver": n, "corr_same_day": c0, "corr_lag1": c1, "corr_lag2": c2})
        print(f"  {n:<12} {c0:>+10.3f} {c1:>+11.3f} {c2:>+11.3f}")
    out = pd.DataFrame(rows)
    out.loc[len(out)] = {"driver": "R2_all", "corr_same_day": r2(y, same), "corr_lag1": r2(y, nxt),
                         "corr_lag2": r2(y, seen)}
    out.to_csv(ROOT / "results" / "driver_timing.csv", index=False)
    print("\nWrote -> results/driver_timing.csv")


if __name__ == "__main__":
    sys.exit(main())

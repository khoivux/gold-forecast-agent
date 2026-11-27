"""Round 23: does the gold variance risk premium predict gold returns? (Nguyen et al. 2019)

Nguyen, Prokopczuk & Wese Simen (2019, Journal of International Money and
Finance 94) is the strongest published positive result on gold *return*
predictability found in the literature review: the gold variance risk premium
(VRP) and left jump-tail premium (LJP) predict monthly gold futures excess
returns, with out-of-sample R^2 of +2.53% at one month (Clark-West p = 0.10)
and +5.97% to +12.83% at 3 to 24 months (all p < 0.02), sample 1996-2015.

Their option data is not free. This rebuilds the VRP from free inputs and
tests it on a sample that is mostly after their paper:

    VRP_t = (GVZ_t / 100)^2 / 12  -  sum of squared daily gold returns in month t

GVZ is CBOE's model-free implied volatility of gold (FRED GVZCLS from 2008-06,
or CBOE's own history file from 2009-09 when FRED is unreachable),
taken one day before month end because it closes after the COMEX settlement.
No LJP — it needs the full option surface. Returns are month-end to month-end
log changes of COMEX gold futures. Expanding-window regression with the first
60 months for estimation, recursive historical mean as the benchmark, R^2_oos
with the Clark-West test. Criteria were logged before running.

    python experiments/replicate_vrp.py
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")

from data_io.download import fetch_cboe_index, fetch_fred          # noqa: E402
from metrics import inference                                      # noqa: E402

HORIZONS = (1, 3, 6, 12)
INITIAL = 60
POST_PAPER = pd.Timestamp("2016-01-01")


def monthly_table() -> pd.DataFrame:
    raw = ROOT / "data" / "raw"
    gvz_path = raw / "gvz.csv"
    if not gvz_path.exists():
        try:
            fetch_fred("GVZCLS", "gvz").to_csv(gvz_path, index_label="date")
        except RuntimeError:
            # FRED timed out on 2026-10-20; CBOE's own file starts 2009-09.
            fetch_cboe_index("GVZ", "gvz").to_csv(gvz_path, index_label="date")
    gvz = pd.read_csv(gvz_path, index_col=0, parse_dates=True).iloc[:, 0]
    gold = pd.read_csv(raw / "gold.csv", index_col=0, parse_dates=True).iloc[:, 0]

    r = np.log(gold).diff().dropna()
    month = r.index.to_period("M")
    rv = (r ** 2).groupby(month).sum()
    last_day = gold.groupby(gold.index.to_period("M")).apply(lambda s: s.index[-1])
    price_end = gold.groupby(gold.index.to_period("M")).last()
    # GVZ known before the month's last COMEX settlement: latest close dated before it.
    gvz_prev = pd.Series({m: gvz[gvz.index < d].iloc[-1] if (gvz.index < d).any() else np.nan
                          for m, d in last_day.items()})
    t = pd.DataFrame({"price": price_end, "rv": rv, "gvz": gvz_prev}).dropna()
    t["vrp"] = (t["gvz"] / 100.0) ** 2 / 12.0 - t["rv"]
    # Drop the last month if it is not complete yet.
    if last_day.iloc[-1] < gold.index[-1] or t.index[-1] == pd.Timestamp.today().to_period("M"):
        t = t.iloc[:-1]
    return t


def oos(t: pd.DataFrame, h: int) -> pd.DataFrame:
    lp = np.log(t["price"].to_numpy())
    y = np.full(len(t), np.nan)
    y[:len(t) - h] = lp[h:] - lp[:-h]
    x = t["vrp"].to_numpy()
    rows = []
    for i in range(INITIAL, len(t) - h):
        # Only pairs whose return is fully observed by month i: j + h <= i.
        j = np.arange(0, i - h + 1)
        a = np.column_stack([np.ones(len(j)), x[j]])
        beta = np.linalg.lstsq(a, y[j], rcond=None)[0]
        rows.append({"month": t.index[i], "y": y[i], "model": beta[0] + beta[1] * x[i],
                     "mean": float(np.mean(y[j])), "slope": beta[1]})
    return pd.DataFrame(rows).set_index("month")


def score(f: pd.DataFrame, h: int) -> dict:
    e_m, e_b = f["y"] - f["model"], f["y"] - f["mean"]
    cw = inference.clark_west(f["y"].to_numpy(), f["mean"].to_numpy(), f["model"].to_numpy(), max(h, 1))
    return {"n": len(f), "r2oos": 1 - float((e_m ** 2).sum() / (e_b ** 2).sum()),
            "cw_p": float(cw["p_value"]), "slope_last": float(f["slope"].iloc[-1]),
            "slope_pos_share": float((f["slope"] > 0).mean())}


def main() -> None:
    t = monthly_table()
    print(f"Thang: {t.index[0]} -> {t.index[-1]} ({len(t)}); VRP TB {t['vrp'].mean():.5f}, "
          f"duong {100 * (t['vrp'] > 0).mean():.0f}% so thang")
    full = np.column_stack([np.ones(len(t) - 1), t["vrp"].to_numpy()[:-1]])
    y1 = np.diff(np.log(t["price"].to_numpy()))
    b = np.linalg.lstsq(full, y1, rcond=None)[0]
    print(f"Toan mau (trong mau, h=1): he so VRP {b[1]:+.3f}  (bai bao: +0.45 khi co ca LJP)\n")

    rows = []
    print(f"{'h':>3} {'giai doan':<14} {'n':>4} {'R2oos':>8} {'CW p':>7} {'he so>0':>8}")
    for h in HORIZONS:
        f = oos(t, h)
        for label, sub in (("toan bo OOS", f), ("sau bai bao", f[f.index.to_timestamp() >= POST_PAPER])):
            s = score(sub, h)
            rows.append({"h": h, "period": label, **s,
                         "start": str(sub.index[0]), "end": str(sub.index[-1])})
            print(f"{h:>3} {label:<14} {s['n']:>4} {100 * s['r2oos']:+7.2f}% {s['cw_p']:7.4f} "
                  f"{100 * s['slope_pos_share']:7.0f}%")
    out = pd.DataFrame(rows)
    main_rows = out[(out.period == "toan bo OOS") & (out.h >= 3)]
    hits = int(((main_rows.r2oos > 0) & (main_rows.cw_p < 0.05)).sum())
    print(f"\nTieu chi tai lap (h>=3, R2oos>0 & CW p<0.05 o >= 2/3): {hits}/3 -> "
          f"{'TAI LAP' if hits >= 2 else 'KHONG tai lap'}")
    print(f"Giai doan OOS: {main_rows.start.iloc[0]} -> {out.end.max()}")
    out.to_csv(ROOT / "results" / "replicate_vrp.csv", index=False)
    print("Wrote -> results/replicate_vrp.csv")


if __name__ == "__main__":
    main()

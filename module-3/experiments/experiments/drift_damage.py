"""Round 16: when a learned pattern breaks, does online learning limit the damage?

Round 15 found that the autumn effect of gold (Baur 2013) — strongly present
in 2003-2010, t = 3.38 — reversed after publication: September and November
became two of the worst months, and a forecaster following the published
pattern was significantly worse than the historical mean (R^2_oos -7.08%).

That is concept drift on this project's own deliverable, with a published
pattern as the concept. It allows a precise version of the claim this thesis
is about. Online learning cannot create signal where there is none — every
earlier round says so. What it can do is stop trusting a pattern once the data
stop supporting it. Three forecasters learn the same seasonal pattern (the
mean return of September/November against the other months) and differ only in
how they remember:

    STATIC     estimated on 2003-2010, then frozen          (a published model)
    EXPANDING  every month since 2003, equally weighted     (slow to change)
    FADING     calendar-time fading, alpha 0.97 per month    (~33-month memory)

Pre-registration: ``results/preregistration.log``, round 16. alpha = 0.97 was
fixed there and no other value is tried.

    python experiments/drift_damage.py
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")

from data_io.align import load                                     # noqa: E402
from experiments.autumn_effect import (                            # noqa: E402
    AUTUMN, OOS_END, OOS_START, monthly_returns,
)
from metrics import inference                                      # noqa: E402

ALPHA = 0.97
STATIC_END = "2010-12-31"


def forecasts(r: pd.Series) -> pd.DataFrame:
    vals = r.to_numpy(dtype=float)
    idx = r.index
    aut = np.isin(idx.month, AUTUMN)
    static_mask = idx <= pd.Timestamp(STATIC_END)
    static = {True: vals[static_mask & aut].mean(), False: vals[static_mask & ~aut].mean()}

    out = {k: np.full(len(r), np.nan) for k in ("B0", "STATIC", "EXPANDING", "FADING")}
    s_exp = {True: 0.0, False: 0.0}
    n_exp = {True: 0.0, False: 0.0}
    s_fad = {True: 0.0, False: 0.0}
    n_fad = {True: 0.0, False: 0.0}
    total, count = 0.0, 0

    for t in range(len(r)):
        g = bool(aut[t])
        # Forecast for month t from months strictly before it.
        if count >= 24 and n_exp[True] >= 2 and n_exp[False] >= 2:
            out["B0"][t] = total / count
            out["STATIC"][t] = static[g]
            out["EXPANDING"][t] = s_exp[g] / n_exp[g]
            out["FADING"][t] = s_fad[g] / n_fad[g] if n_fad[g] > 0 else total / count
        # Then learn month t. Fading is in CALENDAR time: both groups decay every
        # month, so the autumn mean forgets at the same speed as the rest even
        # though autumn months arrive only twice a year.
        for key in (True, False):
            s_fad[key] *= ALPHA
            n_fad[key] *= ALPHA
        s_fad[g] += vals[t]
        n_fad[g] += 1.0
        s_exp[g] += vals[t]
        n_exp[g] += 1.0
        total += vals[t]
        count += 1

    return pd.DataFrame({"y": vals, **out}, index=idx)


def main() -> None:
    config = yaml.safe_load(
        (ROOT / "config/online_config.yaml").read_text(encoding="utf-8"))
    r = monthly_returns(load(ROOT / config["data"]["processed_file"])["gold_price"])
    fc = forecasts(r)[OOS_START:OOS_END].dropna()
    y = fc["y"].to_numpy()
    f0 = fc["B0"].to_numpy()
    mse0 = float(np.mean((y - f0) ** 2))

    print(f"Ngoai mau {fc.index[0].date()} -> {fc.index[-1].date()}, {len(fc)} thang\n")
    print(f"  {'bo du bao':<10} {'R2oos vs B0':>12} {'thiet hai MSE':>14} {'CW p':>7} {'MAE vs B0':>12}")
    rows = []
    for name in ("STATIC", "EXPANDING", "FADING"):
        f = fc[name].to_numpy()
        mse = float(np.mean((y - f) ** 2))
        cw = inference.clark_west(y, f0, f, newey_west_lag=3)
        dm = inference.diebold_mariano(pd.Series(y - f), pd.Series(y - f0), 3)
        print(f"  {name:<10} {100 * (1 - mse / mse0):+11.2f}% {1e4 * (mse - mse0):+13.3f} "
              f"{cw['p_value']:7.4f}   p={dm['p_value']:.4f} "
              f"{'tot hon' if dm['mean_diff'] < 0 else 'te hon'}")
        rows.append({"forecaster": name, "r2oos_vs_B0": 100 * (1 - mse / mse0),
                     "excess_mse_bp2": 1e4 * (mse - mse0), "cw_p": cw["p_value"],
                     "mae_dm_p": dm["p_value"], "mae_better": bool(dm["mean_diff"] < 0)})

    # How fast does each forecaster stop believing in the autumn premium?
    aut_rows = fc[np.isin(fc.index.month, AUTUMN)]
    print("\n  Phan bu mua thu ma moi bo du bao TIN (du bao thang 9/11 tru B0), %/thang:")
    for yr in (2011, 2014, 2017, 2020, 2023, 2026):
        sel = aut_rows[aut_rows.index.year == yr]
        if sel.empty:
            continue
        print(f"    {yr}: " + "  ".join(
            f"{n} {100 * float((sel[n] - sel['B0']).mean()):+.2f}"
            for n in ("STATIC", "EXPANDING", "FADING")))

    # PRIMARY: squared-loss DM, FADING vs STATIC, one-sided. diebold_mariano
    # takes |.| of its inputs, so squared errors (non-negative) give exactly
    # the squared-loss differential.
    sq_f = pd.Series((y - fc["FADING"].to_numpy()) ** 2)
    sq_s = pd.Series((y - fc["STATIC"].to_numpy()) ** 2)
    dm = inference.diebold_mariano(sq_f, sq_s, 3)
    p_one = dm["p_value"] / 2 if dm["mean_diff"] < 0 else 1 - dm["p_value"] / 2

    pd.DataFrame(rows).to_csv(ROOT / "results" / "drift_damage.csv", index=False)
    print(f"\n{'=' * 80}\n  PHAN QUYET THEO TIEU CHI DA DANG KY\n{'=' * 80}")
    print(f"  FADING vs STATIC, loss binh phuong: chenh {1e4 * dm['mean_diff']:+.3f}, "
          f"p mot phia = {p_one:.4f}")
    print(f"  -> {'DAT: hoc online HAN CHE thiet hai khi quy luat gay' if p_one < 0.05 else 'THAT BAI'}")
    print("\nWrote -> results/drift_damage.csv")


if __name__ == "__main__":
    main()

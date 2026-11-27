"""Round 15: does the autumn effect of gold survive out of sample?

Baur (2013, Research in International Business and Finance 27(1):1-11) found,
on monthly gold returns 1980-2010, that September and November are the only
months with positive and statistically significant price changes. His sample
ends in 2010, so 2011 onward is genuinely out of sample for that claim — a
clean replication of a published return-predictability result, on the task
this project's deliverable is about.

Two cautions are built in rather than added afterwards:

* Calendar effects are a textbook data-mining trap (Sullivan, Timmermann &
  White 2001). Only Baur's two months are tested. No other month is examined
  for significance.
* Potrykus & Augustynowicz (2024) re-ran Baur and report the autumn effect
  reversed and replaced by a "winter effect". Their sample overlaps almost all
  of this one, so testing their winter effect here would NOT be out of sample.
  It is not tested.

Pre-registration: ``results/preregistration.log``, round 15, written before
this script.

    python experiments/autumn_effect.py
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")

from data_io.align import load                                     # noqa: E402
from metrics import inference                                      # noqa: E402

AUTUMN = (9, 11)
OOS_START, OOS_END = "2011-01-31", "2026-09-30"


def monthly_returns(prices: pd.Series) -> pd.Series:
    """Complete calendar months only.

    The data ends mid-month (2026-10-15). Resampling would label that partial
    month as October and compute a half-month return as if it were a whole
    one, so any month whose calendar end lies after the last observation is
    dropped.
    """
    last = prices.index.max()
    month_end = prices.resample("ME").last()
    month_end = month_end[month_end.index <= last]
    return np.log(month_end).diff().dropna()


def hac_slope(r: pd.Series, dummy: np.ndarray, lag: int = 3) -> dict[str, float]:
    """OLS of r on [1, dummy] with Newey-West standard errors; one-sided b > 0."""
    y = r.to_numpy(dtype=float)
    X = np.column_stack([np.ones(len(y)), dummy.astype(float)])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    u = y - X @ beta
    n = len(y)
    xtx_inv = np.linalg.inv(X.T @ X)
    s = (X * u[:, None]).T @ (X * u[:, None])
    for k in range(1, lag + 1):
        g = (X[k:] * u[k:, None]).T @ (X[:-k] * u[:-k, None])
        s += (1 - k / (lag + 1)) * (g + g.T)
    se = float(np.sqrt((xtx_inv @ s @ xtx_inv)[1, 1]))
    t = float(beta[1]) / se
    return {"b": float(beta[1]), "se": se, "t": t,
            "p_one_sided": float(1 - stats.norm.cdf(t)), "n": n}


def causal_forecasts(r: pd.Series) -> pd.DataFrame:
    """B0 and B0 + autumn adjustment, each using only months before the target."""
    vals = r.to_numpy(dtype=float)
    aut = np.isin(r.index.month, AUTUMN)
    b0, cal = np.full(len(r), np.nan), np.full(len(r), np.nan)
    for t in range(len(r)):
        past, past_aut = vals[:t], aut[:t]
        if t < 24 or past_aut.sum() < 2 or (~past_aut).sum() < 2:
            continue
        b0[t] = past.mean()
        # Separate means for autumn and other months, i.e. B0 plus the slope.
        cal[t] = past[past_aut].mean() if aut[t] else past[~past_aut].mean()
    return pd.DataFrame({"y": vals, "B0": b0, "CAL": cal}, index=r.index)


def main() -> None:
    config = yaml.safe_load(
        (ROOT / "config/online_config.yaml").read_text(encoding="utf-8"))
    frame = load(ROOT / config["data"]["processed_file"])
    r = monthly_returns(frame["gold_price"])
    print(f"Thang tron: {r.index[0].date()} -> {r.index[-1].date()}, {len(r)} thang")

    rows = []
    for label, lo, hi in (("TRONG mau Baur 2003-2010 (doi chieu)", "2003-01-31", "2010-12-31"),
                          ("NGOAI mau 2011-2026 (PRIMARY)", OOS_START, OOS_END)):
        sub = r[lo:hi]
        aut = np.isin(sub.index.month, AUTUMN)
        res = hac_slope(sub, aut)
        mean_a, mean_o = 100 * sub[aut].mean(), 100 * sub[~aut].mean()
        print(f"\n  {label}")
        print(f"    thang 9+11: TB {mean_a:+.2f}%/thang (n={aut.sum()})   "
              f"cac thang khac: {mean_o:+.2f}% (n={(~aut).sum()})")
        print(f"    b = {100 * res['b']:+.2f}%/thang, SE HAC {100 * res['se']:.2f}%, "
              f"t = {res['t']:.2f}, p mot phia = {res['p_one_sided']:.4f}")
        rows.append({"sample": label, "mean_autumn_pct": mean_a, "mean_other_pct": mean_o,
                     "b_pct": 100 * res["b"], "se_pct": 100 * res["se"],
                     "t": res["t"], "p_one_sided": res["p_one_sided"],
                     "n_autumn": int(aut.sum()), "n_other": int((~aut).sum())})
        if "PRIMARY" in label:
            primary = res

    # By month, out of sample — descriptive only, NOT tested (see docstring).
    oos = r[OOS_START:OOS_END]
    by_month = oos.groupby(oos.index.month).agg(["mean", "count"])
    by_month["mean"] *= 100
    print("\n  Ngoai mau theo tung thang (CHI mo ta, khong kiem dinh):")
    print("    " + "  ".join(f"T{m}:{v:+.1f}%" for m, v in by_month["mean"].items()))

    # Causal forecasting version, evaluated out of sample.
    fc = causal_forecasts(r)
    fc = fc[OOS_START:OOS_END].dropna()
    y, f0, f1 = fc["y"].to_numpy(), fc["B0"].to_numpy(), fc["CAL"].to_numpy()
    cw = inference.clark_west(y, f0, f1, newey_west_lag=3)
    dm = inference.diebold_mariano(pd.Series(y - f1), pd.Series(y - f0), 3)
    r2 = 100 * inference.r2_oos_vs(y, f0, f1)
    print(f"\n  Bo du bao nhan qua B0 + dieu chinh mua thu, ngoai mau ({len(fc)} thang):")
    print(f"    R2oos vs B0 {r2:+.2f}%   Clark-West p {cw['p_value']:.4f}   "
          f"MAE: DM p {dm['p_value']:.4f} "
          f"({'tot hon' if dm['mean_diff'] < 0 else 'te hon'} B0)")

    out = pd.DataFrame(rows)
    out.to_csv(ROOT / "results" / "autumn_effect.csv", index=False)

    print(f"\n{'=' * 80}\n  PHAN QUYET THEO TIEU CHI DA DANG KY\n{'=' * 80}")
    ok = primary["b"] > 0 and primary["p_one_sided"] < 0.05
    print(f"  b = {100 * primary['b']:+.2f}%/thang, p mot phia = "
          f"{primary['p_one_sided']:.4f}  -> "
          f"{'NHAN RONG DUOC' if ok else 'KHONG NHAN RONG DUOC'}")
    print("\nWrote -> results/autumn_effect.csv")


if __name__ == "__main__":
    main()

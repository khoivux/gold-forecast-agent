"""Round 36: does the volatility model earn money without forecasting direction?

Volatility timing (Fleming, Kirby & Ostdiek 2001; Moreira & Muir 2017): hold
less gold when the model expects turbulence and more when it expects calm.
The return forecast plays no part - only HG, the chosen volatility model
(HAR + GVZ, learned online), whose skill is real.

* Forecast vol on day t: sd20_t * exp(yhat_t) * sqrt(c_t). yhat is HG's
  forecast of ln(sd of the next 5 returns / sd20); c_t rescales it from a
  median to a mean with the causal level correction used for QLIKE (round 20).
* Target vol on day t: the expanding standard deviation of gold's daily log
  returns up to t, so the average weight is near one without looking ahead.
* Main rule: weight = min(1.5, target / forecast). Secondary: inverse variance
  (Moreira-Muir, cap 2); the main rule on trailing sd20 with no model, which
  asks whether the model beats the crude estimate; buy and hold.
* Traded: GLD at its 16:00 ET close (HG's inputs are gold's 13:30 settlement
  and GVZ lagged a day). Cash earns, and leverage costs, the EFFR. Costs: 0.02%
  per unit of weight change.
Rules and the test: results/preregistration.log, round 36.

    python experiments/vol_managed.py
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

from data_io.align import load                                     # noqa: E402
from data_io.drivers import load_effr                              # noqa: E402
from experiments.data_audit import gld_close                       # noqa: E402

START = pd.Timestamp("2010-01-01")
COST = 0.0002
H = 5


def hg_forecast(frame: pd.DataFrame) -> pd.Series:
    """HG's daily-vol forecast with the causal level correction."""
    from experiments.gvz_volatility import add_gvz                 # local: import cycle
    from learners.har_online import run_har_iv
    g = add_gvz(frame)
    yhat = pd.Series(run_har_iv(g["gold_price"].to_numpy(), g["gvz_raw"].to_numpy(),
                                g["gvz_raw"].shift(5).to_numpy()), index=frame.index)
    r = np.log(frame["gold_price"]).diff()
    sd20 = r.rolling(20).std(ddof=1)
    sd_next = r[::-1].rolling(H).std(ddof=1)[::-1].shift(-1)       # sd of r(t+1..t+5): the label
    raw = sd20 * np.exp(yhat)
    level = (sd_next / raw) ** 2                                   # known only H sessions later
    c = level.expanding().mean().shift(H)
    return raw * np.sqrt(c), sd20


def run(weight: pd.Series, asset: pd.Series, rf: pd.Series) -> pd.Series:
    """Daily simple return of holding `weight` in the asset and the rest in cash at rf."""
    turnover = weight.diff().abs().fillna(weight.abs())
    return rf + weight * (asset - rf) - COST * turnover


def stats(ret: pd.Series, rf: pd.Series, weight: pd.Series) -> dict:
    wealth = (1 + ret).cumprod()
    excess = ret - rf
    years = len(ret) / 252
    return {"loi nhuan nam %": 100 * (wealth.iloc[-1] ** (1 / years) - 1),
            "bien dong nam %": 100 * ret.std() * np.sqrt(252),
            "Sharpe": excess.mean() / excess.std() * np.sqrt(252),
            "sut giam lon nhat %": 100 * (wealth / wealth.cummax() - 1).min(),
            "10.000 USD thanh": 10_000 * wealth.iloc[-1],
            "ty trong TB": weight.mean(), "vong quay nam": weight.diff().abs().sum() / years}


def sharpe_gap_p(a: np.ndarray, b: np.ndarray, block: int = 20, n: int = 2000, seed: int = 0) -> float:
    """One-sided moving-block bootstrap p-value for Sharpe(a) > Sharpe(b), excess returns."""
    rng = np.random.default_rng(seed)
    sr = lambda x: x.mean() / x.std()                              # noqa: E731
    observed = sr(a) - sr(b)
    m = len(a)
    starts_max = m - block
    diffs = np.empty(n)
    for i in range(n):
        idx = np.concatenate([np.arange(s, s + block) for s in rng.integers(0, starts_max, m // block + 1)])[:m]
        diffs[i] = sr(a[idx]) - sr(b[idx])
    return float(np.mean(diffs - diffs.mean() + 0.0 >= observed)) if observed > 0 else 1.0


def main() -> None:
    frame = load(ROOT / "data" / "processed" / "gold_daily.csv")
    sigma_hat, sd20 = hg_forecast(frame)
    r = np.log(frame["gold_price"]).diff()
    target = r.expanding(min_periods=250).std(ddof=1)
    gld = gld_close()
    asset = gld.pct_change().shift(-1).reindex(frame.index)            # GLD close t -> t+1
    effr = load_effr(ROOT / "data" / "raw" / "nguon_moi" / "fedfunds" / "effr_nyfed.csv")
    rf = (effr.asof(frame.index - pd.Timedelta(days=1)) / 100 / 252)
    rf.index = frame.index

    weights = {
        "CHINH: nham bien dong theo HG": (target / sigma_hat).clip(upper=1.5),
        "PHU a: nghich phuong sai theo HG": ((target / sigma_hat) ** 2).clip(upper=2.0),
        "PHU b: nham bien dong theo sd20 (khong mo hinh)": (target / sd20).clip(upper=1.5),
        "Mua va giu": pd.Series(1.0, index=frame.index),
    }
    table = pd.DataFrame(weights)
    table["asset"], table["rf"] = asset, rf
    table = table.dropna()
    table = table[table.index >= START]
    last6 = table.index[-1] - pd.DateOffset(months=6)

    rows, rets = [], {}
    for label, part in (("2010 -> het", table), ("6 thang cuoi", table[table.index >= last6])):
        print(f"\n{label}: {part.index[0].date()} -> {part.index[-1].date()} ({len(part)} phien)")
        for name in weights:
            ret = run(part[name], part["asset"], part["rf"])
            rets[(label, name)] = ret
            rows.append({"giai doan": label, "chien luoc": name, **stats(ret, part["rf"], part[name])})
        print(pd.DataFrame([r_ for r_ in rows if r_["giai doan"] == label]).drop(columns="giai doan")
              .set_index("chien luoc").round(3).to_string())

    full = "2010 -> het"
    rf_full = table["rf"]
    bh = (rets[(full, "Mua va giu")] - rf_full).to_numpy()
    print("\nKiem dinh (2010 -> het, bootstrap khoi 20 phien, mot phia):")
    for name in list(weights)[:3]:
        ex = (rets[(full, name)] - rf_full).to_numpy()
        print(f"  {name}: Sharpe hon mua-giu? p = {sharpe_gap_p(ex, bh):.4f}")
    main_ex = (rets[(full, list(weights)[0])] - rf_full).to_numpy()
    naive_ex = (rets[(full, list(weights)[2])] - rf_full).to_numpy()
    print(f"  CHINH vs PHU b (mo hinh vs sd20): Sharpe hon? p = {sharpe_gap_p(main_ex, naive_ex):.4f}")
    pd.DataFrame(rows).to_csv(ROOT / "results" / "vol_managed.csv", index=False)
    print("\nWrote -> results/vol_managed.csv")


if __name__ == "__main__":
    main()

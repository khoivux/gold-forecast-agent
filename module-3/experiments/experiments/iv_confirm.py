"""Round 28: confirm round 27 ("implied volatility helps") on assets it never saw.

Round 27 found that CBOE's gold implied volatility (GVZ) improves both HAR and
M2 on the gold volatility task, and that HAR + GVZ beat M2 + GVZ. Both
comparisons were made on data that had been looked at, so neither can settle
which model the project should use. CBOE publishes the same kind of index for
two other futures markets, and they are the fresh test:

    silver  SI=F with VXSLV (from 2011-03; missing 2022-02 to 2025-05)
    WTI     CL=F with OVX   (from 2009-09)

Prices are the RAW futures closes. Earlier holdout rounds used the processed
``silver`` column, which carries a one-day publication lag; with the exogenous
series also lagged one day, VIX then sat on the same day as silver — a
look-ahead of about three hours. That is corrected here. The day WTI settled
below zero is dropped. The implied-volatility inputs reuse the gold columns
``gvzr`` / ``gvzd``, lagged one day, and count as missing (0) when the last
value is more than seven days old.

Criteria were logged before running (results/preregistration.log, round 28).

    python experiments/iv_confirm.py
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

import experiments.literature_rv as L                              # noqa: E402
from data_io.align import load                                     # noqa: E402
from data_io.download import fetch_cboe_index                      # noqa: E402
from experiments.compare_har import H, qlike                       # noqa: E402
from experiments.gvz_volatility import GVZ_FEATURES, har_gvz, m2_pass  # noqa: E402
from experiments.regime_library import task_setup                  # noqa: E402

ASSETS = {
    "bac": {"price": "silver.csv", "iv": "VXSLV",
            "window": (pd.Timestamp("2012-01-01"), pd.Timestamp("2022-01-31"))},
    "dau": {"price": "oil.csv", "iv": "OVX",
            "window": (pd.Timestamp("2011-01-01"), pd.Timestamp("2026-12-31"))},
}
STALE_DAYS = 7


def iv_series(symbol: str) -> pd.Series:
    path = ROOT / "data" / "raw" / f"{symbol.lower()}.csv"
    if not path.exists():
        fetch_cboe_index(symbol, symbol.lower()).to_csv(path, index_label="date")
    return pd.read_csv(path, index_col=0, parse_dates=True).iloc[:, 0].sort_index()


def asset_frame(base: pd.DataFrame, spec: dict) -> pd.DataFrame:
    raw = pd.read_csv(ROOT / "data" / "raw" / spec["price"], index_col=0, parse_dates=True).iloc[:, 0]
    raw = raw[raw > 0].sort_index()
    raw = raw[~raw.index.duplicated(keep="last")]
    frame = base.copy()
    frame["gold_price"] = raw.reindex(base.index, method="ffill")
    frame = frame.dropna(subset=["gold_price"])

    iv = iv_series(spec["iv"])
    asof_day = frame.index - pd.Timedelta(days=1)
    pos = iv.index.searchsorted(asof_day, side="right") - 1
    val = np.where(pos >= 0, iv.to_numpy()[np.clip(pos, 0, None)], np.nan)
    age = np.where(pos >= 0, (asof_day - iv.index[np.clip(pos, 0, None)]).days, 10 ** 6)
    prev = pd.Series(np.where(age <= STALE_DAYS, val, np.nan), index=frame.index)
    sd20 = np.log(frame["gold_price"]).diff().rolling(20).std(ddof=1)
    lg = np.log(prev)
    frame["gvz_raw"] = prev
    frame["gvzr"] = (lg - np.log(100 * np.sqrt(252)) - np.log(sd20)).fillna(0.0)
    frame["gvzd"] = (lg - lg.shift(5)).fillna(0.0)
    return frame


def main() -> None:
    config = yaml.safe_load((ROOT / "config/online_config.yaml").read_text(encoding="utf-8"))
    cfg, names31, _, target_fn, _, _ = task_setup("volatility", config)
    names29 = [n for n in names31 if n not in GVZ_FEATURES]
    base = load(ROOT / config["data"]["processed_file"])
    rows, tests = [], []
    verdict = {}
    for asset, spec in ASSETS.items():
        frame = asset_frame(base, spec)
        p29 = m2_pass(frame, names29, cfg, config, target_fn, base=True)
        p31 = m2_pass(frame, names31, cfg, config, target_fn)
        pred = p29[["y_true", "B1", "M2"]].rename(columns={"M2": "M2-29"}).join(
            p31[["M2"]].rename(columns={"M2": "M2-31"}))
        pos = frame.index.get_indexer(pred.index)
        har, hiv, hrows = har_gvz(frame, pos)
        pred["HAR"] = [har.get(p, np.nan) for p in pos]
        pred["HAR+IV"] = [hiv.get(p, np.nan) for p in pos]
        lo, hi = spec["window"]
        pred = pred[(pred.index >= lo) & (pred.index <= hi)].dropna()
        y = pred["y_true"].to_numpy()
        sd20 = np.array([hrows[p]["sd20"] for p in frame.index.get_indexer(pred.index)])
        rv = (sd20 * np.exp(y)) ** 2
        b1 = np.mean(np.abs(y - pred["B1"].to_numpy()))
        losses = {}
        print(f"\n{asset.upper()} ({spec['iv']}): {len(y)} phien {pred.index[0].date()} -> {pred.index[-1].date()}")
        print(f"  {'':<7} {'MAE':>7} {'/B1':>6} {'MSE':>7} {'QLIKE hc':>9}")
        for arm in ("B1", "HAR", "HAR+IV", "M2-29", "M2-31"):
            e = y - pred[arm].to_numpy()
            fv = (sd20 * np.exp(pred[arm].to_numpy())) ** 2
            c = pd.Series(rv / fv).expanding().mean().shift(H).fillna(1.0).to_numpy()
            losses[arm] = {"abs": np.abs(e), "sq": e ** 2, "qlike": qlike(rv, fv * c)}
            r = {"asset": asset, "model": arm, "n": len(y), "mae": float(np.mean(np.abs(e))),
                 "mae_vs_b1": float(np.mean(np.abs(e)) / b1), "mse": float(np.mean(e ** 2)),
                 "qlike_c": float(np.mean(losses[arm]["qlike"]))}
            rows.append(r)
            print(f"  {arm:<7} {r['mae']:7.4f} {r['mae_vs_b1']:6.3f} {r['mse']:7.4f} {r['qlike_c']:9.4f}")
        res = {}
        for a, b in (("HAR+IV", "HAR"), ("M2-31", "M2-29"), ("HAR+IV", "M2-31")):
            t = {"asset": asset, "a": a, "b": b}
            for loss in ("abs", "sq", "qlike"):
                t[f"gain_{loss}"] = 1 - losses[a][loss].mean() / losses[b][loss].mean()
                t[f"p_{loss}"] = L.hac_dm(losses[a][loss], losses[b][loss], 5)
            tests.append(t)
            res[(a, b)] = t
            print(f"  {a:>7} vs {b:<6} MAE {100 * t['gain_abs']:+6.2f}% (p={t['p_abs']:.4f})  "
                  f"MSE {100 * t['gain_sq']:+6.2f}% (p={t['p_sq']:.4f})  QLIKE {100 * t['gain_qlike']:+6.2f}% "
                  f"(p={t['p_qlike']:.4f})")
        t1, t2, t3 = res[("HAR+IV", "HAR")], res[("M2-31", "M2-29")], res[("HAR+IV", "M2-31")]
        verdict[asset] = {
            "C1": t1["gain_sq"] > 0 and t1["p_sq"] < 0.05 and t2["gain_abs"] > 0 and t2["p_abs"] < 0.05,
            "C2": t3["gain_sq"] > 0 and t3["p_sq"] < 0.05}
    c1 = all(v["C1"] for v in verdict.values())
    c2 = all(v["C2"] for v in verdict.values())
    print("\nC1 (IV giup, tung tai san):", {k: v["C1"] for k, v in verdict.items()},
          "->", "TONG QUAT HOA" if c1 else "KHONG tong quat hoa day du")
    print("C2 (HAR+IV thang M2+IV tren MSE, tung tai san):", {k: v["C2"] for k, v in verdict.items()},
          "->", "DOI cau hinh vang sang RLS HAR+GVZ" if c2 else "GIU M2-31")
    pd.DataFrame(rows).to_csv(ROOT / "results" / "iv_confirm.csv", index=False)
    pd.DataFrame(tests).to_csv(ROOT / "results" / "iv_confirm_dm.csv", index=False)
    print("Wrote -> results/iv_confirm.csv, results/iv_confirm_dm.csv")


if __name__ == "__main__":
    main()

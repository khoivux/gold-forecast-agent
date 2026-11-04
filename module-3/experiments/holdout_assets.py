"""Round 4: confirm the round-3 signal on assets never looked at. Everything frozen.

Round 3 found the strongest return result of the project: a forecaster that
uses the online model only when volatility is high and the historical mean
otherwise, at monthly frequency, with R^2_oos vs the historical mean of +1.86%,
Clark-West p = 0.035, surviving Romano-Wolf on squared loss. It also stated
why that is not yet evidence: the family-wise correction covered two models
while the whole session searched hundreds of configurations, and the gate was
conceived after looking at round 2.

There is one honest way past both objections: run the exact same forecaster,
with nothing changed, on data that played no part in any decision. Gold,
silver and the S&P 500 have all been looked at. These four have never been a
target in this project:

    platinum  PL=F     palladium  PA=F     copper  HG=F     WTI crude  CL=F

=============================================================================
PRE-REGISTRATION — frozen and committed to git BEFORE the data is downloaded.
The commit timestamp is the evidence. Nothing below may change after the run.
=============================================================================

Forecasters    G-M1a, G-SGD  (gated: model forecast when causal daily RV20 is
               in the top tercile of its own past, historical mean otherwise)
               plus ungated M1a and SGD, reported for reference only
Benchmark      B0, causal historical mean
Designs        PRIMARY   monthly, h=1, features ret_lag_1, ret_lag_2, vol_3,
                         dist_ma_6, mom_1, mom_3, mom_6, mom_12; vol_window 12
               SECONDARY daily, h=5, core feature set; vol_window 20
Metrics        primary   R^2_oos vs B0 (squared loss), Clark-West one-sided
               secondary MAE vs B0, Diebold-Mariano
Evaluation     2009-01-01 onward, exactly as for gold

SUCCESS        for the SAME forecaster (G-M1a or G-SGD) in the PRIMARY design:
               R^2_oos > 0 AND Clark-West p < 0.05 on AT LEAST 2 OF THE 4 assets.

FAILURE        anything less. In that case the round-3 result is reported as
               an in-sample pattern that did not survive out-of-sample
               confirmation, and is not claimed as a finding.

Expected under the null: with 4 assets at alpha 0.05, the chance that a given
forecaster clears 2 or more by luck is about 1.4% if the assets were
independent. They are not — metals co-move — so the true rate is higher, and
a pass here is evidence, not proof.
=============================================================================

    python experiments/holdout_assets.py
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
from data_io.download import fetch_yfinance                        # noqa: E402
from experiments.beat_the_mean import run                          # noqa: E402
from experiments.long_horizon import MOMENTUM, resample            # noqa: E402
from experiments.where_is_the_signal import (                      # noqa: E402
    causal_tercile, causal_vol, daily_rv, gated,
)
from metrics import inference                                      # noqa: E402

HOLDOUT = (("PL=F", "platinum", "bach kim"),
           ("PA=F", "palladium", "palladium"),
           ("HG=F", "copper", "dong"),
           ("CL=F", "wti", "dau WTI"))

PRIMARY = ("ME", 1,
           ["ret_lag_1", "ret_lag_2", "vol_3", "dist_ma_6"] + MOMENTUM["ME"],
           12, "PRIMARY thang h=1")


def secondary(config):
    return ("D", 5, config["features"]["core_set"], 20, "SECONDARY ngay h=5")


def holdout_series(ticker: str, name: str, start: str,
                   calendar: pd.DatetimeIndex) -> pd.Series:
    """Download once, cache, align onto gold's trading calendar by ffill only.

    The same rule as the main pipeline: forward fill, never interpolate, since
    interpolation would place a later price into an earlier session.
    """
    cache = ROOT / "data" / "raw" / f"holdout_{name}.csv"
    if cache.exists():
        series = pd.read_csv(cache, parse_dates=[0], index_col=0).iloc[:, 0]
    else:
        series = fetch_yfinance(ticker, name, start)
        series.to_csv(cache, header=True)
    series = series[~series.index.duplicated(keep="last")].sort_index()
    return series.reindex(calendar, method="ffill")


def evaluate(frame, design, eval_start, config, lag0, daily_prices):
    freq, horizon, names, vol_window, _ = design
    pred = run(resample(frame, freq), names, horizon, vol_window,
               eval_start, config)
    terc = causal_tercile(causal_vol(daily_prices, pred.index),
                          daily_rv(daily_prices))
    lag = max(lag0, horizon)
    valid = (terc >= 0).to_numpy()
    y = pred["y_true"].to_numpy()[valid]
    f0 = pred["B0"].to_numpy()[valid]

    rows = {}
    for name in ("M1a", "SGD"):
        for label, f in ((f"G-{name}", gated(pred, terc, name).to_numpy()[valid]),
                         (name, pred[name].to_numpy()[valid])):
            dm = inference.diebold_mariano(pd.Series(y - f), pd.Series(y - f0), lag)
            rows[label] = {
                "n": int(valid.sum()),
                "r2oos_vs_B0": 100.0 * inference.r2_oos_vs(y, f0, f),
                "cw_p": inference.clark_west(y, f0, f, lag)["p_value"],
                "mae": 100.0 * float(np.mean(np.abs(y - f))),
                "mae_B0": 100.0 * float(np.mean(np.abs(y - f0))),
                "dm_p": dm["p_value"],
                "dm_wins": bool(dm["mean_diff"] < 0),
            }
    return rows


def main() -> None:
    config = yaml.safe_load(
        (ROOT / "config/online_config.yaml").read_text(encoding="utf-8"))
    base = load(ROOT / config["data"]["processed_file"])
    eval_start = pd.Timestamp(config["split"]["eval_start"])
    lag0 = config["metrics"]["diebold_mariano"]["newey_west_lag"]

    records = []
    for ticker, name, label in HOLDOUT:
        series = holdout_series(ticker, name, config["data"]["start"], base.index)
        if series.isna().all() or (series.dropna() <= 0).any():
            print(f"  {label}: bo qua (thieu du lieu hoac gia <= 0)")
            continue
        frame = base.copy()
        frame["gold_price"] = series
        frame = frame.dropna(subset=["gold_price"])
        print(f"\n  {label} ({ticker})  {frame.index[0].date()} -> "
              f"{frame.index[-1].date()}  {len(frame)} phien")

        for design in (PRIMARY, secondary(config)):
            rows = evaluate(frame, design, eval_start, config, lag0,
                            frame["gold_price"])
            for model, r in rows.items():
                records.append({"asset": label, "design": design[4],
                                "model": model, **r})
                if model.startswith("G-"):
                    print(f"    {design[4]:<20} {model:<6} R2oos "
                          f"{r['r2oos_vs_B0']:+7.3f}%  CW p {r['cw_p']:.4f}   "
                          f"MAE {r['mae']:.4f} vs B0 {r['mae_B0']:.4f}  "
                          f"DM p {r['dm_p']:.4f}")

    out = pd.DataFrame(records)
    out.to_csv(ROOT / "results" / "holdout_assets.csv", index=False)

    print(f"\n{'=' * 96}\n  PHAN QUYET THEO TIEU CHI DA DANG KY\n{'=' * 96}")
    primary = out[out["design"] == PRIMARY[4]]
    n_assets = primary["asset"].nunique()
    verdict = "THAT BAI"
    for model in ("G-M1a", "G-SGD"):
        sub = primary[primary["model"] == model]
        hits = sub[(sub["r2oos_vs_B0"] > 0) & (sub["cw_p"] < 0.05)]
        same_sign = int((sub["r2oos_vs_B0"] > 0).sum())
        print(f"  {model}: R2oos > 0 o {same_sign}/{n_assets} tai san;  "
              f"R2oos > 0 VA CW p < 0.05 o {len(hits)}/{n_assets}"
              + (f"  ({', '.join(hits['asset'])})" if not hits.empty else ""))
        if len(hits) >= 2:
            verdict = "DAT"
    print(f"\n  Tieu chi: cung mot bo du bao dat R2oos>0 & CW p<0.05 tren >=2/4.")
    print(f"  -> {verdict}")
    print("\nWrote -> results/holdout_assets.csv")


if __name__ == "__main__":
    main()

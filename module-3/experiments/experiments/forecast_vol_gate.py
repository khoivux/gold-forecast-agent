"""Round 5: gate on FORECAST volatility instead of past volatility.

Where the project stands after four rounds:

* round 1   every return result that beat the zero forecast was drift;
* round 2   nothing beats the historical mean B0 on absolute error, but on
            squared error several configurations do at Clark-West p < 0.05;
* round 3   that squared-error skill lives in the high-volatility tercile,
            monotonically, and survives trimming the largest moves;
* round 4   the pre-registered monthly confirmation on unseen assets FAILED;
            the daily h=5 design, also frozen but not tied to the criterion,
            came out positive on all four precious metals and negative on
            copper and the S&P 500 — a new hypothesis, not a finding.

A power calculation then showed that even the original gold signal sits at
t = 1.75 on 4,469 sessions, and that the only remaining unused window
(2005-2008, ~1,000 sessions) would detect an effect of that size with about
26% power even pooled across four metals. That test was therefore NOT run:
a failure would be uninformative.

So the next step is not another slice of the same data but a sharper version of
the mechanism round 3 found. The gate currently compares TRAILING realised
volatility (RV20) with its own past — a lagging indicator. This project has a
volatility forecaster with genuine, replicated skill (RelMAE 0.928, beats
GARCH, 8/8 regimes). If skill concentrates where volatility is high, a gate
that knows where volatility is GOING should find those periods better.

=============================================================================
PRE-REGISTRATION — committed before the first run.
=============================================================================
One comparison, everything else identical to round 3/4:

    A   G-SGD gated on current RV20         (round 3/4 gate)
    B   G-SGD gated on forecast vol  sigma_hat = RV20 * exp(y_hat_vol)
        where y_hat_vol is the volatility task's own online forecaster
        (SGD, 29 features, shrinkage-calibrated) run on the SAME asset

Both gates use the same cut-offs: terciles of all past daily RV20, pretrain
included, so sigma_hat and RV20 are compared against the same yardstick.

Design     daily, h=5, core feature set, evaluation 2009 onward
Metric     R^2_oos vs B0 on squared loss; Clark-West
Assets     precious metals gold, silver, platinum, palladium (the hypothesis);
           copper and S&P 500 as negative controls

SUCCESS    B improves R^2_oos over A on at least 3 of the 4 precious metals,
           AND B's Clark-West statistic POOLED across the four precious metals
           (equal-weighted average of the adjusted-loss series, HAC) has
           p < 0.05.
FAILURE    anything less.

The pooled test is used because per-asset power is low by the calculation
above; pooling is the pre-stated way to raise it, not a rescue after the fact.
=============================================================================

    python experiments/forecast_vol_gate.py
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

from core.prequential import run_prequential                       # noqa: E402
from data_io.align import load                                     # noqa: E402
from experiments.beat_the_mean import run                          # noqa: E402
from experiments.holdout_assets import holdout_series              # noqa: E402
from experiments.run_experiment import volatility_target           # noqa: E402
from experiments.where_is_the_signal import (                      # noqa: E402
    MIN_HISTORY, causal_vol, daily_rv,
)
from features.online_features import (                             # noqa: E402
    VOLATILITY_FEATURES, OnlineFeatureBuilder,
)
from learners.calibration import ShrinkageCalibrator               # noqa: E402
from learners.online import build_schema, make_learner             # noqa: E402
from metrics import inference                                      # noqa: E402

PRECIOUS = ("vang", "bac", "bach kim", "palladium")
CONTROLS = ("dong", "S&P 500")
HORIZON = 5


def asset_prices(base: pd.DataFrame, config: dict) -> dict[str, pd.Series]:
    out = {"vang": base["gold_price"], "bac": base["silver"],
           "S&P 500": base["sp500"]}
    for ticker, name, label in (("PL=F", "platinum", "bach kim"),
                                ("PA=F", "palladium", "palladium"),
                                ("HG=F", "copper", "dong")):
        out[label] = holdout_series(ticker, name, config["data"]["start"],
                                    base.index)
    return out


def forecast_vol(frame: pd.DataFrame, config: dict,
                 eval_start: pd.Timestamp) -> pd.Series:
    """The volatility task's own forecaster, run on this asset.

    Exactly the production specification (``tasks.volatility``): SGD, the 29
    full + HAR features, shrinkage calibration. Returns y_hat_vol, the forecast
    log ratio of next-five-session volatility to the trailing twenty.
    """
    names = config["features"]["full_set"] + list(VOLATILITY_FEATURES)
    task = config["tasks"]["volatility"]
    cfg = dict(config)
    cfg["learner"] = dict(config["learner"])
    cfg["learner"]["params"] = dict(config["learner"]["params"])
    cfg["learner"]["params"]["sgd"] = dict(task["params"])

    schema = build_schema(names)
    learner = ShrinkageCalibrator(make_learner("sgd", schema, cfg, "VOL"),
                                  alpha=config["metrics"]["fading_alpha"],
                                  name="VOL")
    result = run_prequential(
        frame=frame, learners={"VOL": learner}, feature_names=names,
        horizon=HORIZON, eval_start=eval_start,
        vol_window=config["target"]["vol_window"],
        clip_sigma=config["features"]["winsorize_sigma"],
        learn_from={"VOL": frame.index[0]},
        scale_target=False, target_fn=volatility_target(HORIZON),
        builder=OnlineFeatureBuilder(names, vol_window=config["target"]["vol_window"]),
    )
    return result.predictions["VOL"]


def tercile_against_history(values: pd.Series, history: pd.Series) -> np.ndarray:
    """Tercile of each value against all daily RV20 observed strictly before it."""
    hist = history.dropna()
    h_idx, h_val = hist.index.to_numpy(), hist.to_numpy(dtype=float)
    out = np.full(len(values), -1, dtype=int)
    for t, (ts, v) in enumerate(values.items()):
        past = h_val[h_idx < np.datetime64(ts)]
        if past.size < MIN_HISTORY or not np.isfinite(v):
            continue
        lo, hi = np.quantile(past, [1 / 3, 2 / 3])
        out[t] = 0 if v <= lo else (2 if v > hi else 1)
    return out


def cw_series(y, f0, f):
    return (y - f0) ** 2 - ((y - f) ** 2 - (f0 - f) ** 2)


def hac_t(series: np.ndarray, lag: int) -> tuple[float, float]:
    from scipy import stats
    n = len(series)
    m = float(np.mean(series))
    c = series - m
    v = float(np.mean(c * c))
    for k in range(1, min(lag, n - 1) + 1):
        v += 2.0 * (1 - k / (lag + 1.0)) * float(np.mean(c[k:] * c[:-k]))
    t = m / np.sqrt(v / n) if v > 0 else float("nan")
    return t, float(1.0 - stats.norm.cdf(t))


def main() -> None:
    config = yaml.safe_load(
        (ROOT / "config/online_config.yaml").read_text(encoding="utf-8"))
    base = load(ROOT / config["data"]["processed_file"])
    eval_start = pd.Timestamp(config["split"]["eval_start"])
    lag = max(config["metrics"]["diebold_mariano"]["newey_west_lag"], HORIZON)
    core = config["features"]["core_set"]

    prices = asset_prices(base, config)
    rows, adjusted = [], {}
    for asset in PRECIOUS + CONTROLS:
        frame = base.copy()
        frame["gold_price"] = prices[asset]
        frame = frame.dropna(subset=["gold_price"])

        pred = run(frame, core, HORIZON, 20, eval_start, config)
        y_vol = forecast_vol(frame, config, eval_start).reindex(pred.index)
        rv_now = causal_vol(frame["gold_price"], pred.index)
        sigma_hat = rv_now * np.exp(y_vol)
        history = daily_rv(frame["gold_price"])

        gate_a = tercile_against_history(rv_now, history)
        gate_b = tercile_against_history(sigma_hat, history)
        valid = (gate_a >= 0) & (gate_b >= 0)

        y = pred["y_true"].to_numpy()[valid]
        f0 = pred["B0"].to_numpy()[valid]
        sgd = pred["SGD"].to_numpy()[valid]
        fa = np.where(gate_a[valid] == 2, sgd, f0)
        fb = np.where(gate_b[valid] == 2, sgd, f0)

        r2a = 100 * inference.r2_oos_vs(y, f0, fa)
        r2b = 100 * inference.r2_oos_vs(y, f0, fb)
        cwa = inference.clark_west(y, f0, fa, lag)["p_value"]
        cwb = inference.clark_west(y, f0, fb, lag)["p_value"]
        agree = float(np.mean((gate_a[valid] == 2) == (gate_b[valid] == 2)))
        rows.append({"asset": asset, "n": int(valid.sum()),
                     "share_high_A": float(np.mean(gate_a[valid] == 2)),
                     "share_high_B": float(np.mean(gate_b[valid] == 2)),
                     "gate_agreement": agree,
                     "r2_A": r2a, "cw_p_A": cwa, "r2_B": r2b, "cw_p_B": cwb,
                     "B_better": r2b > r2a})
        if asset in PRECIOUS:
            adjusted[asset] = pd.Series(cw_series(y, f0, fb),
                                        index=pred.index[valid])
        print(f"  {asset:<10} n={valid.sum():>5}  cong A (RV qua khu) "
              f"R2oos {r2a:+.3f}% CW {cwa:.4f} | cong B (vol DU BAO) "
              f"R2oos {r2b:+.3f}% CW {cwb:.4f} | trung {100 * agree:.0f}%")

    out = pd.DataFrame(rows)
    out.to_csv(ROOT / "results" / "forecast_vol_gate.csv", index=False)

    # ---- pooled Clark-West for gate B across the four precious metals --------
    panel = pd.concat(adjusted, axis=1).dropna()
    pooled = panel.mean(axis=1).to_numpy()
    t_pool, p_pool = hac_t(pooled, lag)

    precious = out[out["asset"].isin(PRECIOUS)]
    n_better = int(precious["B_better"].sum())
    print(f"\n{'=' * 96}\n  PHAN QUYET THEO TIEU CHI DA DANG KY\n{'=' * 96}")
    print(f"  Cong B tot hon cong A ve R2oos: {n_better} / 4 kim loai quy "
          "(can >= 3)")
    print(f"  Clark-West GOP 4 kim loai quy, cong B: t = {t_pool:.2f}, "
          f"p = {p_pool:.4f}  (can < 0.05)  [{len(panel)} ngay chung]")
    ok = n_better >= 3 and p_pool < 0.05
    print(f"  -> {'DAT' if ok else 'THAT BAI'}")
    print("\n  Doi chung (khong thuoc gia thuyet):")
    print(out[out["asset"].isin(CONTROLS)][["asset", "r2_A", "r2_B", "cw_p_B"]]
          .round(4).to_string(index=False))
    print("\nWrote -> results/forecast_vol_gate.csv")


if __name__ == "__main__":
    main()

"""Round 14: a fast online learner and a slow full-history learner, combined.

Rounds 10-11 left two forecasters on the volatility task that are equally
accurate and wrong in opposite ways:

    M2        online SGD with Polyak averaging, seeded and calibrated.
              Adapts within days; its memory decays exponentially, so it
              slowly loses older regimes (Forgetting 0.069, round 9b).
    B2-exp    batch Huber regression on the ENTIRE history, refitted yearly.
              Forgets almost nothing (0.0045) but changes once a year.

0.9284 against 0.9216, p = 0.30. Two forecasts of the same quality with
different failure modes is exactly the case in which a combination tends to
beat both (Bates & Granger 1969), and it is also a classical continual-learning
design: Complementary Learning Systems (McClelland, McNaughton & O'Reilly
1995) — a fast learner for the recent past alongside a slow consolidating one
for the long run. It is a second answer to the question this project began
with, "how do you link the offline model to the online one": not by seeding
one from the other (M2), but by running both and blending.

Two combinations, both causal — neither looks at the outcome it forecasts:

    CLS-avg   0.5 * M2 + 0.5 * B2-exp/252            (fixed weights)
    CLS-w     weights proportional to inverse faded squared error, each
              computed only from errors already observed (alpha 0.995)

=============================================================================
PRE-REGISTRATION — committed before the first run.
=============================================================================
Volatility task, h=5, production setup, evaluation 2009 onward.
Assets: gold, silver, platinum, palladium.

PRIMARY — CLS-avg vs M2:
    SUCCESS iff CLS-avg beats M2 with Diebold-Mariano p < 0.05 on gold,
            AND CLS-avg has lower MAE than M2 on at least 3 of the 4 assets.
SECONDARY — CLS-w vs M2 under the same rule; and both CLS arms vs B2-exp/252.
=============================================================================

    python experiments/complementary.py
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")

from continual.drift import build_controller                       # noqa: E402
from core.prequential import run_prequential                       # noqa: E402
from data_io.align import load                                     # noqa: E402
from experiments.holdout_assets import holdout_series              # noqa: E402
from experiments.regime_library import HORIZON, task_setup         # noqa: E402
from experiments.regime_library_control import error_scale         # noqa: E402
from experiments.run_experiment import build_learners              # noqa: E402
from features.online_features import OnlineFeatureBuilder          # noqa: E402
from learners.periodic import PeriodicRetrainLearner               # noqa: E402
from metrics import inference                                      # noqa: E402

FADE = 0.995


def run_asset(frame, config, eval_start):
    cfg, names, kind, target_fn, scale, _ = task_setup("volatility", config)
    args = SimpleNamespace(learner=kind, task="volatility", features="")
    learners, learn_from, controllers = build_learners(
        cfg, frame, names, args, target_fn, scale, HORIZON)
    keep = ("B1", "M2")
    learners = {k: learners[k] for k in keep}
    learn_from = {k: learn_from[k] for k in keep}
    controllers = {k: v for k, v in controllers.items() if k in keep}

    b2 = cfg["configs"]["B2"]
    learners["B2-exp"] = PeriodicRetrainLearner(
        "B2-exp", window=100_000, retrain_every=252, epochs=b2["epochs"],
        huber_delta=cfg["learner"]["huber_delta"])
    learn_from["B2-exp"] = frame.index[0]
    controllers["B2-exp"] = build_controller(cfg, len(names),
                                             error_scale(frame, cfg, target_fn))

    result = run_prequential(
        frame=frame, learners=learners, feature_names=names, horizon=HORIZON,
        eval_start=eval_start, vol_window=cfg["target"]["vol_window"],
        clip_sigma=cfg["features"]["winsorize_sigma"], learn_from=learn_from,
        scale_target=scale, target_fn=target_fn,
        builder=OnlineFeatureBuilder(names, vol_window=cfg["target"]["vol_window"]),
        drift_controllers=controllers,
    )
    return result.predictions


def inverse_error_weights(y, f1, f2, horizon):
    """Causal weight on f1: faded inverse squared error, lagged by the horizon.

    The error of a forecast made at t is only known at t + horizon, so the
    weight used at t may only include errors from forecasts made at or before
    t - horizon. Using the most recent error would read the outcome being
    forecast, by up to ``horizon`` sessions.
    """
    e1, e2 = (y - f1) ** 2, (y - f2) ** 2
    s1 = s2 = 0.0
    w = np.full(len(y), 0.5)
    for t in range(len(y)):
        if t >= horizon:
            k = t - horizon
            s1 = e1[k] + FADE * s1
            s2 = e2[k] + FADE * s2
            if s1 > 0 and s2 > 0:
                w[t] = (1 / s1) / (1 / s1 + 1 / s2)
    return w


def main() -> None:
    config = yaml.safe_load(
        (ROOT / "config/online_config.yaml").read_text(encoding="utf-8"))
    base = load(ROOT / config["data"]["processed_file"])
    eval_start = pd.Timestamp(config["split"]["eval_start"])
    lag = max(config["metrics"]["diebold_mariano"]["newey_west_lag"], HORIZON)

    prices = {"vang": base["gold_price"], "bac": base["silver"]}
    for ticker, name, label in (("PL=F", "platinum", "bach kim"),
                                ("PA=F", "palladium", "palladium")):
        prices[label] = holdout_series(ticker, name, config["data"]["start"], base.index)

    rows = []
    for asset, series in prices.items():
        frame = base.copy()
        frame["gold_price"] = series
        frame = frame.dropna(subset=["gold_price"])
        pred = run_asset(frame, config, eval_start)
        y = pred["y_true"].to_numpy(dtype=float)
        m2, bx = pred["M2"].to_numpy(dtype=float), pred["B2-exp"].to_numpy(dtype=float)
        w = inverse_error_weights(y, m2, bx, HORIZON)
        pred["CLS-avg"] = 0.5 * m2 + 0.5 * bx
        pred["CLS-w"] = w * m2 + (1 - w) * bx
        pred["w_M2"] = w
        pred.to_csv(ROOT / "results" / f"complementary_pred_{asset.replace(' ', '_')}.csv")

        b1 = float(np.mean(np.abs(y - pred["B1"].to_numpy())))
        corr = float(np.corrcoef(y - m2, y - bx)[0, 1])
        print(f"\n  {asset:<10} tuong quan sai so M2 va B2-exp = {corr:.3f}   "
              f"trong so TB cho M2 (CLS-w) = {w.mean():.3f}")
        for arm in ("M2", "B2-exp", "CLS-avg", "CLS-w"):
            f = pred[arm].to_numpy(dtype=float)
            mae = float(np.mean(np.abs(y - f)))
            row = {"asset": asset, "arm": arm, "rel_mae": mae / b1,
                   "err_corr": corr}
            if arm != "M2":
                dm = inference.diebold_mariano(pd.Series(y - f), pd.Series(y - m2), lag)
                row.update({"p_vs_M2": dm["p_value"], "beats_M2": bool(dm["mean_diff"] < 0)})
            if arm.startswith("CLS"):
                dm = inference.diebold_mariano(pd.Series(y - f), pd.Series(y - bx), lag)
                row.update({"p_vs_B2exp": dm["p_value"],
                            "beats_B2exp": bool(dm["mean_diff"] < 0)})
            rows.append(row)
            extra = (f"  vs M2 p={row['p_vs_M2']:.4f} "
                     f"{'thang' if row['beats_M2'] else 'thua'}" if arm != "M2" else "")
            print(f"    {arm:<8} RelMAE {mae / b1:.4f}{extra}")

    out = pd.DataFrame(rows)
    out.to_csv(ROOT / "results" / "complementary.csv", index=False)

    print(f"\n{'=' * 84}\n  PHAN QUYET THEO TIEU CHI DA DANG KY\n{'=' * 84}")
    for arm, tag in (("CLS-avg", "PRIMARY"), ("CLS-w", "SECONDARY")):
        sub = out[out["arm"] == arm]
        gold = sub[sub["asset"] == "vang"].iloc[0]
        c1 = bool(gold["beats_M2"]) and gold["p_vs_M2"] < 0.05
        n_lower = int(sub["beats_M2"].sum())
        ok = c1 and n_lower >= 3
        print(f"  {tag} {arm}: vang p={gold['p_vs_M2']:.4f} "
              f"{'thang' if gold['beats_M2'] else 'thua'};  MAE thap hon M2 tren "
              f"{n_lower}/4 tai san  -> {'DAT' if ok else 'THAT BAI'}")
    print("\nWrote -> results/complementary.csv, results/complementary_pred_*.csv")


if __name__ == "__main__":
    main()

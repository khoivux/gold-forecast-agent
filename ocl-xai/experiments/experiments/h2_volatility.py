"""Round 10: does online learning still beat periodic retraining on volatility?

H2 — "online learning beats periodic retraining" — is one of the thesis's
central hypotheses. It already had a crack: on the volatility task a B2 with an
8-year window (Ridge) tied the best online configuration (0.9308 vs 0.9284,
p = 0.86). Round 9b then produced a sharper warning. A B2 that never discards
data (expanding window) forgot almost nothing and scored RelMAE 0.9222, ahead
of every online configuration in that run. That run withheld one session in
ten as exam data, so it is not comparable with the production numbers. This
round runs the production setup exactly — no exam holdout, M2 seeded and
calibrated as always — and adds the expanding-window and long-window batch
learners to it.

Cost is reported alongside accuracy, because the spec anticipated exactly this
case: a draw or a loss on accuracy combined with a large cost advantage is
still a complete result about online learning. If batch-on-everything is more
accurate but far more expensive, that is a trade-off frontier, not a failure.

=============================================================================
PRE-REGISTRATION — committed before the first run.
=============================================================================
Volatility task, h=5, production setup (run_experiment.py's build_learners),
evaluation 2009 onward. Gold, and silver as replication.

Arms added to production: B2-2016, B2-exp (expanding window), and B2-exp-cal
(B2-exp wrapped in the same shrinkage calibration the online learners get).

PRIMARY — M2 (best online, production) vs B2-exp, Diebold-Mariano, on gold:
    B2-exp better with p < 0.05  -> H2 FAILS on volatility
    M2 better with p < 0.05      -> H2 HOLDS on volatility
    otherwise                    -> accuracy TIE; the verdict rests on cost
A conclusion is called robust only if silver gives the same direction
(same sign of the mean loss difference; significance not required on silver).

SECONDARY — M2 vs B2-exp-cal (calibration given to both sides); B2-2016.
COST — samples touched, mean and max update time, stored samples, per arm.
=============================================================================

    python experiments/h2_volatility.py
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
from experiments.regime_library import HORIZON, task_setup         # noqa: E402
from experiments.regime_library_control import error_scale         # noqa: E402
from experiments.run_experiment import build_learners              # noqa: E402
from features.online_features import OnlineFeatureBuilder          # noqa: E402
from learners.calibration import ShrinkageCalibrator               # noqa: E402
from learners.periodic import PeriodicRetrainLearner               # noqa: E402
from metrics import cost, inference                                # noqa: E402


def run_asset(frame, config, eval_start):
    cfg, names, kind, target_fn, scale, calibrate = task_setup("volatility", config)
    args = SimpleNamespace(learner=kind, task="volatility", features="")
    learners, learn_from, controllers = build_learners(
        cfg, frame, names, args, target_fn, scale, HORIZON)
    keep = ("B1", "B2", "M1a", "M2")
    learners = {k: learners[k] for k in keep}
    learn_from = {k: learn_from[k] for k in keep}
    controllers = {k: v for k, v in controllers.items() if k in keep}

    b2 = cfg["configs"]["B2"]

    def batch(name, window):
        return PeriodicRetrainLearner(
            name, window=window, retrain_every=b2["retrain_every"],
            epochs=b2["epochs"], huber_delta=cfg["learner"]["huber_delta"])

    learners["B2-2016"] = batch("B2-2016", 2016)
    learners["B2-exp"] = batch("B2-exp", 100_000)
    learners["B2-exp-cal"] = ShrinkageCalibrator(
        batch("B2-exp-cal:in", 100_000), alpha=cfg["metrics"]["fading_alpha"],
        name="B2-exp-cal")

    scale_err = error_scale(frame, cfg, target_fn)
    for name in ("B2-2016", "B2-exp", "B2-exp-cal"):
        learn_from[name] = learn_from["B2"]
        controllers[name] = build_controller(cfg, len(names), scale_err)

    return run_prequential(
        frame=frame, learners=learners, feature_names=names, horizon=HORIZON,
        eval_start=eval_start, vol_window=cfg["target"]["vol_window"],
        clip_sigma=cfg["features"]["winsorize_sigma"], learn_from=learn_from,
        scale_target=scale, target_fn=target_fn,
        builder=OnlineFeatureBuilder(names, vol_window=cfg["target"]["vol_window"]),
        drift_controllers=controllers,
    )


def main() -> None:
    config = yaml.safe_load(
        (ROOT / "config/online_config.yaml").read_text(encoding="utf-8"))
    base = load(ROOT / config["data"]["processed_file"])
    eval_start = pd.Timestamp(config["split"]["eval_start"])
    lag = max(config["metrics"]["diebold_mariano"]["newey_west_lag"], HORIZON)

    arms = ("B1", "B2", "B2-2016", "B2-exp", "B2-exp-cal", "M1a", "M2")
    rows, primary = [], {}
    for column, asset in (("gold_price", "vang"), ("silver", "bac")):
        frame = base.copy()
        frame["gold_price"] = base[column]
        result = run_asset(frame, config, eval_start)
        pred = result.predictions
        y = pred["y_true"]
        b1 = float((y - pred["B1"]).abs().mean())
        costs = cost.cost_table(result)

        print(f"\n{'=' * 96}\n  bien dong h=5, {asset} (thiet lap chinh, khong giu tap thi)\n{'=' * 96}")
        print(f"  {'arm':<11} {'RelMAE':>7} {'vs M2 p':>8} {'':>6} "
              f"{'mau cham':>11} {'ms TB':>7} {'ms max':>8} {'luu':>7}")
        for arm in arms:
            mae = float((y - pred[arm]).abs().mean())
            if arm == "M2":
                p, better = np.nan, ""
            else:
                dm = inference.diebold_mariano(y - pred[arm], y - pred["M2"], lag)
                p = dm["p_value"]
                better = "tot hon" if dm["mean_diff"] < 0 else "te hon"
            c = costs.loc[arm] if arm in costs.index else None
            print(f"  {arm:<11} {mae / b1:7.4f} {p:8.4f} {better:>6} "
                  f"{(c['samples_touched'] if c is not None else 0):>11,.0f} "
                  f"{(c['update_ms_mean'] if c is not None else 0):7.3f} "
                  f"{(c['update_ms_max'] if c is not None else 0):8.1f} "
                  f"{(c['stored_samples'] if c is not None else 0):>7,.0f}")
            rows.append({"asset": asset, "arm": arm, "rel_mae": mae / b1,
                         "p_vs_M2": p, "vs_M2": better,
                         **({k: c[k] for k in ("samples_touched", "update_ms_mean",
                                                "update_ms_max", "stored_samples")}
                            if c is not None else {})})
        dm = inference.diebold_mariano(y - pred["B2-exp"], y - pred["M2"], lag)
        primary[asset] = (dm["p_value"], dm["mean_diff"])

    pd.DataFrame(rows).to_csv(ROOT / "results" / "h2_volatility.csv", index=False)

    print(f"\n{'=' * 96}\n  PHAN QUYET (PRIMARY: M2 vs B2-exp, vang)\n{'=' * 96}")
    p, d = primary["vang"]
    if d < 0 and p < 0.05:
        verdict = "H2 THAT BAI tren bien dong: B2-exp chinh xac hon M2"
    elif d > 0 and p < 0.05:
        verdict = "H2 DUNG tren bien dong: M2 chinh xac hon B2-exp"
    else:
        verdict = "HOA ve do chinh xac -- phan quyet dua vao chi phi"
    same = np.sign(primary["bac"][1]) == np.sign(d)
    print(f"  vang: B2-exp - M2 mean diff {d:+.5f}, p={p:.4f}")
    print(f"  bac : B2-exp - M2 mean diff {primary['bac'][1]:+.5f}, "
          f"p={primary['bac'][0]:.4f}  -> {'CUNG chieu' if same else 'NGUOC chieu'}")
    print(f"  -> {verdict}" + (" (ben: bac cung chieu)" if same else
                                 " (KHONG ben: bac nguoc chieu)"))
    print("\nWrote -> results/h2_volatility.csv")


if __name__ == "__main__":
    main()

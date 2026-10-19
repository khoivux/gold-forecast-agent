"""Which online learner? Every CapyMOA regressor that fits the task, compared.

Until now the project has run two linear learners — Passive-Aggressive for
returns, SGD for volatility — because the spec's samples-per-parameter table
pointed there. CapyMOA ships a dozen more, including tree ensembles and a
streaming gradient booster, and none of them had been tried.

Tree learners are given tightened split settings. The Hoeffding bound behind a
split assumes independent samples; these features use overlapping lag windows,
so consecutive days share most of their information and the tree believes it
has more evidence than it does. Left at defaults it splits too early and fits
noise.

Scored on the pretrain window only — picking a learner by its evaluation-period
score would be rule L10 leakage.

    python experiments/compare_learners.py
    python experiments/compare_learners.py volatility
"""

from __future__ import annotations

import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")

from capymoa.regressor import (                                     # noqa: E402
    ARFFIMTDD, AdaptiveRandomForestRegressor, FIMTDD, KNNRegressor, ORTO,
    PassiveAggressiveRegressor, SGDRegressor, SOKNL, SOKNLBT, ShrubsRegressor,
    StochasticGradientTree, StreamingGradientBoostedRegression,
)
from learners.kalman import KalmanLinearLearner                     # noqa: E402
from core.prequential import run_prequential                        # noqa: E402
from data_io.align import load                                      # noqa: E402
from features.online_features import OnlineFeatureBuilder, VOLATILITY_FEATURES  # noqa: E402
from learners.base import ZeroForecast                              # noqa: E402
from learners.calibration import ShrinkageCalibrator                # noqa: E402
from learners.online import CapyMOALearner, PolyakLinearLearner, build_schema  # noqa: E402
from metrics import accuracy                                        # noqa: E402

SCORE_FROM = "2005-01-01"
TIGHT_TREE = "(ARFFIMTDD -g 400 -c 0.001)"


def candidates(schema, polyak: float, huber_delta: float):
    """Name -> learner. Linear ones get Polyak averaging; trees do not."""
    pa = PassiveAggressiveRegressor(schema=schema, loss="epsilon_insensitive",
                                    max_step_size=0.001)
    pa.sklearner.epsilon = 0.5
    yield "PassiveAggressive", PolyakLinearLearner("c", pa, schema, polyak)

    yield "SGD-huber", PolyakLinearLearner("c", SGDRegressor(
        schema=schema, loss="huber", epsilon=huber_delta,
        learning_rate="constant", eta0=1e-3, alpha=1e-2), schema, polyak)

    yield "FIMTDD-tight", CapyMOALearner("c", FIMTDD(
        schema=schema, grace_period=400, split_confidence=0.001), schema)
    yield "FIMTDD-default", CapyMOALearner("c", FIMTDD(schema=schema), schema)

    yield "ARF-Reg(10)", CapyMOALearner("c", AdaptiveRandomForestRegressor(
        schema=schema, ensemble_size=10, tree_learner=TIGHT_TREE), schema)
    yield "ARF-Reg(30)", CapyMOALearner("c", AdaptiveRandomForestRegressor(
        schema=schema, ensemble_size=30, tree_learner=TIGHT_TREE), schema)

    yield "ORTO", CapyMOALearner("c", ORTO(schema=schema), schema)
    yield "SOKNL", CapyMOALearner("c", SOKNL(schema=schema), schema)
    yield "KNN", CapyMOALearner("c", KNNRegressor(schema=schema), schema)
    yield "ShrubsRegressor", CapyMOALearner("c", ShrubsRegressor(schema=schema), schema)
    yield "StochasticGradTree", CapyMOALearner("c", StochasticGradientTree(schema=schema), schema)
    yield "StreamingGBR", CapyMOALearner("c", StreamingGradientBoostedRegression(
        schema=schema), schema)

    # Completing the CapyMOA sweep: the base tree ARF builds on, and the
    # bounded-tree variant of SOKNL.
    yield "ARFFIMTDD", CapyMOALearner("c", ARFFIMTDD(schema=schema), schema)
    yield "SOKNLBT", CapyMOALearner("c", SOKNLBT(schema=schema), schema)

    # The classical statistical counterpart: same hypothesis class as the
    # linear online learners, but the update is derived from a stated model of
    # coefficient drift rather than tuned.
    n_features = schema.get_num_attributes()
    for q in (1e-6, 1e-5, 1e-4):
        yield f"Kalman q={q:g}", KalmanLinearLearner(n_features, q=q, r=1.0)


def main() -> None:
    task = sys.argv[1] if len(sys.argv) > 1 else "return"
    config = yaml.safe_load((ROOT / "config/online_config.yaml").read_text(encoding="utf-8"))
    task_cfg = config.get("tasks", {}).get(task, {})

    if task_cfg.get("features") == "vol":
        names = config["features"]["full_set"] + list(VOLATILITY_FEATURES)
    else:
        names = config["features"][f"{task_cfg.get('features', 'core')}_set"]

    target_fn, scale_target = None, True
    horizon = config["target"]["horizon"]
    if task == "volatility":
        from experiments.run_experiment import volatility_target
        horizon = config["target"]["aux_task"]["window"]
        target_fn = volatility_target(horizon)
        scale_target = False
    calibrate = bool(task_cfg.get("calibrate", False))

    frame = load(ROOT / config["data"]["processed_file"])
    frame = frame.loc[frame.index <= pd.Timestamp(config["split"]["pretrain_end"])]
    schema = build_schema(names)

    print(f"Task {task}, {len(names)} features, calibration {calibrate}")
    print(f"Window {frame.index[0].date()} -> {frame.index[-1].date()}, "
          f"scored from {SCORE_FROM}\n")

    rows = []
    for label, learner in candidates(schema, config["learner"]["polyak"],
                                     config["learner"]["huber_delta"]):
        if calibrate:
            learner = ShrinkageCalibrator(learner, alpha=config["metrics"]["fading_alpha"])
        started = time.perf_counter()
        try:
            result = run_prequential(
                frame=frame,
                learners={"B1": ZeroForecast("B1"), "cand": learner},
                feature_names=names, horizon=horizon,
                eval_start=pd.Timestamp(SCORE_FROM),
                vol_window=config["target"]["vol_window"],
                clip_sigma=config["features"]["winsorize_sigma"],
                scale_target=scale_target, target_fn=target_fn,
                builder=OnlineFeatureBuilder(names,
                                             vol_window=config["target"]["vol_window"]),
            )
        except Exception as error:  # noqa: BLE001 - report, do not abort the sweep
            print(f"  {label:20} FAILED {type(error).__name__}: {str(error)[:60]}")
            continue

        elapsed = time.perf_counter() - started
        rel = accuracy.rel_mae(result.errors("cand"), result.errors("B1"))
        direction = accuracy.direction_accuracy(
            result.predictions["y_true"], result.predictions["cand"])
        rows.append({
            "learner": label, "rel_mae": rel, "direction_pct": direction,
            "pred_scale": float(result.predictions["cand"].std()
                                / result.predictions["y_true"].std()),
            "seconds": round(elapsed, 1),
            "ms_per_update": round(float(np.mean(result.update_ms["cand"])), 3)
            if result.update_ms["cand"] else 0.0,
        })
        print(f"  {label:20} RelMAE {rel:.4f}  huong {direction:5.1f}%  "
              f"{elapsed:5.1f}s")

    table = pd.DataFrame(rows).sort_values("rel_mae")
    print("\n" + "=" * 86)
    print(table.round(4).to_string(index=False))

    out = ROOT / "results" / f"compare_learners_{task}.csv"
    table.to_csv(out, index=False)
    print(f"\nWrote -> {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()

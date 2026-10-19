"""Tune a horizon properly, on the pretrain window only.

The sweep over horizons found a signal at h = 5 that the h = 1 task does not
have, but it was run with parameters tuned for h = 1 and scored on the
evaluation period. Both of those need fixing before the result can be claimed:

* parameters must be chosen on the pretrain window (rule L10);
* the choice of horizon itself is a search over four options, so the final
  p-value has to be read against a Bonferroni-corrected threshold, not 0.05.

This script does the first part — a grid over learner, parameters and feature
set at a fixed horizon, scored on 2005-2008 — and prints the winner so it can
be written into the config and run against the evaluation period exactly once.

    python experiments/tune_horizon.py --horizon 5
    python experiments/tune_horizon.py --horizon 5 --features full
"""

from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")

from core.prequential import run_prequential                        # noqa: E402
from data_io.align import load                                      # noqa: E402
from features.online_features import OnlineFeatureBuilder, VOLATILITY_FEATURES  # noqa: E402
from learners.base import ZeroForecast                              # noqa: E402
from learners.calibration import ShrinkageCalibrator                # noqa: E402
from learners.kalman import KalmanLinearLearner                     # noqa: E402
from learners.online import build_schema, make_learner              # noqa: E402
from metrics import accuracy                                        # noqa: E402

SCORE_FROM = "2005-01-01"

GRID = (
    [("passive_aggressive", {"max_step_size": c, "epsilon": e})
     for c in (0.01, 0.003, 0.001, 0.0003) for e in (0.1, 0.5, 1.0)]
    + [("sgd", {"loss": "huber", "eta0": eta, "learning_rate": "constant", "alpha": a})
       for eta in (3e-3, 1e-3, 3e-4, 1e-4) for a in (1e-4, 1e-2)]
)


def feature_sets(config):
    return {
        "core": config["features"]["core_set"],
        "full": config["features"]["full_set"],
        "vol": config["features"]["full_set"] + list(VOLATILITY_FEATURES),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--horizon", type=int, default=5)
    parser.add_argument("--features", default=None,
                        help="core | full | vol; omit to sweep all three")
    parser.add_argument("--calibrate", action="store_true")
    args = parser.parse_args()

    config = yaml.safe_load((ROOT / "config/online_config.yaml").read_text(encoding="utf-8"))
    frame = load(ROOT / config["data"]["processed_file"])
    frame = frame.loc[frame.index <= pd.Timestamp(config["split"]["pretrain_end"])]

    sets = feature_sets(config)
    if args.features:
        sets = {args.features: sets[args.features]}

    print(f"Horizon {args.horizon}, calibration {args.calibrate}")
    print(f"Cua so {frame.index[0].date()} -> {frame.index[-1].date()}, "
          f"cham diem tu {SCORE_FROM}")
    print(f"{len(GRID)} cau hinh x {len(sets)} bo feature = "
          f"{len(GRID) * len(sets)} lan chay\n")

    rows = []
    for set_name, names in sets.items():
        schema = build_schema(names)
        for kind, params in GRID:
            trial = dict(config)
            trial["learner"] = dict(config["learner"])
            trial["learner"]["params"] = {kind: dict(params)}

            learner = make_learner(kind, schema, trial, "cand")
            if args.calibrate:
                learner = ShrinkageCalibrator(
                    learner, alpha=config["metrics"]["fading_alpha"])

            result = run_prequential(
                frame=frame,
                learners={"B1": ZeroForecast("B1"), "cand": learner},
                feature_names=names, horizon=args.horizon,
                eval_start=pd.Timestamp(SCORE_FROM),
                vol_window=config["target"]["vol_window"],
                clip_sigma=config["features"]["winsorize_sigma"],
                scale_target=config["target"]["scale_by_volatility"],
                builder=OnlineFeatureBuilder(
                    names, vol_window=config["target"]["vol_window"]),
            )
            predictions = result.predictions
            rows.append({
                "features": set_name, "learner": kind, **params,
                "rel_mae": accuracy.rel_mae(result.errors("cand"), result.errors("B1")),
                "direction_pct": accuracy.direction_accuracy(
                    predictions["y_true"], predictions["cand"]),
                "pred_scale": float(
                    predictions["cand"].std() / predictions["y_true"].std()),
            })

    table = pd.DataFrame(rows).sort_values("rel_mae")
    print(table.head(12).round(4).to_string(index=False))
    print("\n  ... " + f"{len(table) - 12} dong con lai trong file")

    best = table.iloc[0]
    print(f"\n  Tot nhat tren pretrain: {best['learner']} / {best['features']}  "
          f"RelMAE {best['rel_mae']:.4f}  huong {best['direction_pct']:.2f}%")
    print("  Ghi vao config roi chay run_experiment.py DUNG MOT LAN.")

    out = ROOT / "results" / f"tune_horizon{args.horizon}.csv"
    table.to_csv(out, index=False)
    print(f"\nWrote -> {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()

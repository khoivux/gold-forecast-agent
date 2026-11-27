"""Hyper-parameter search, confined to the pretrain window.

Rule L10 of the spec: nothing may be tuned on the evaluation period. So this
script never looks past ``pretrain_end`` (2008-12-31). It warms up on the first
two years and scores RelMAE on the rest of the pretrain window, which gives a
fair ranking of settings without spending any of the real evaluation data.

    python experiments/tune_pretrain.py
    python experiments/tune_pretrain.py --learner sgd

Write the winning values into ``config/online_config.yaml`` and only then run
``run_experiment.py``.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core.prequential import run_prequential          # noqa: E402
from data_io.align import load                        # noqa: E402
from learners.base import LastValueForecast, ZeroForecast  # noqa: E402
from learners.online import build_schema, make_learner  # noqa: E402
from metrics import accuracy                          # noqa: E402
from experiments.run_experiment import volatility_target  # noqa: E402

# Warm up on 2003-2004, score on 2005-2008.
TUNE_EVAL_START = "2005-01-01"

GRIDS = {
    "passive_aggressive": [
        {"max_step_size": c, "epsilon": e}
        for c in (1.0, 0.1, 0.01, 0.001)
        for e in (0.1, 0.5, 1.0)
    ],
    # The volatility target is ~0.008, so an epsilon of 0.5 would silence the
    # learner completely. Its band has to be scaled to the target.
    "passive_aggressive_vol": [
        {"max_step_size": c, "epsilon": e}
        for c in (1.0, 0.1, 0.01)
        for e in (1e-4, 1e-3, 1e-2)
    ],
    "sgd": [
        {"eta0": eta, "learning_rate": "constant", "alpha": a}
        for eta in (1e-2, 1e-3, 1e-4, 1e-5)
        for a in (1e-4, 1e-2)
    ],
    "fimtdd": [
        {"grace_period": g, "split_confidence": c}
        for g in (200, 400, 800)
        for c in (1e-7, 1e-3)
    ],
    "arf_reg": [
        {"ensemble_size": 10, "grace_period": g, "split_confidence": c}
        for g in (400, 800)
        for c in (1e-3, 1e-5)
    ],
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--learner", default="passive_aggressive",
                        choices=["passive_aggressive", "sgd", "fimtdd", "arf_reg"])
    parser.add_argument("--features", choices=["core", "full"], default="core")
    parser.add_argument("--task", choices=["return", "volatility"], default="return")
    args = parser.parse_args()

    config = yaml.safe_load((ROOT / "config/online_config.yaml").read_text(encoding="utf-8"))
    feature_names = config["features"][f"{args.features}_set"]
    pretrain_end = pd.Timestamp(config["split"]["pretrain_end"])

    frame = load(ROOT / config["data"]["processed_file"])
    frame = frame.loc[frame.index <= pretrain_end]
    print(f"Tuning window {frame.index[0].date()} -> {frame.index[-1].date()} "
          f"({len(frame)} sessions), scored from {TUNE_EVAL_START}")
    print(f"Learner {args.learner}, {len(feature_names)} features\n")

    target_fn = (
        volatility_target(config["target"]["aux_task"]["window"])
        if args.task == "volatility" else None
    )
    scale_target = config["target"]["scale_by_volatility"] and args.task == "return"
    baseline = ZeroForecast("B1")

    schema = build_schema(feature_names)
    rows = []
    grid_key = args.learner
    if args.task == "volatility" and f"{args.learner}_vol" in GRIDS:
        grid_key = f"{args.learner}_vol"
    for params in GRIDS[grid_key]:
        trial = dict(config)
        trial["learner"] = dict(config["learner"])
        trial["learner"]["params"] = {args.learner: dict(params)}

        learners = {
            "B1": type(baseline)("B1"),
            "cand": make_learner(args.learner, schema, trial, "cand"),
        }
        result = run_prequential(
            frame=frame,
            learners=learners,
            feature_names=feature_names,
            horizon=(config["target"]["aux_task"]["window"]
                     if args.task == "volatility" else config["target"]["horizon"]),
            eval_start=pd.Timestamp(TUNE_EVAL_START),
            vol_window=config["target"]["vol_window"],
            clip_sigma=config["features"]["winsorize_sigma"],
            scale_target=scale_target,
            target_fn=target_fn,
        )
        errors = result.errors("cand")
        base = result.errors("B1")
        rows.append({
            **params,
            "rel_mae": accuracy.rel_mae(errors, base),
            "direction_pct": accuracy.direction_accuracy(
                result.predictions["y_true"], result.predictions["cand"]
            ),
            "pred_std_ratio": float(
                result.predictions["cand"].std() / result.predictions["y_true"].std()
            ),
        })
        print(f"  {params} -> RelMAE {rows[-1]['rel_mae']:.4f}  "
              f"scale {rows[-1]['pred_std_ratio']:.2f}x")

    table = pd.DataFrame(rows).sort_values("rel_mae")
    print("\n" + "=" * 70)
    print(table.round(4).to_string(index=False))
    best = table.iloc[0]
    print(f"\nBest on the pretrain window: RelMAE {best['rel_mae']:.4f}")
    print("Copy these into config/online_config.yaml -> learner.params."
          f"{args.learner}, then run run_experiment.py once.")

    out = ROOT / config["output"]["results_dir"] / f"tuning_{args.task}_{args.learner}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out, index=False)
    print(f"Wrote -> {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()

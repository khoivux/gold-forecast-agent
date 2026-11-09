"""Round 19b (post-hoc, does not change the round-19 decision).

Round 19 tuned the volatility model on GOLD's pretrain window and switched to
(eta0 0.001, Polyak 0.98, calibration alpha 0.99) after a pre-registered
evaluation on gold (0.9284 -> 0.9233, p = 0.0165). Hyperparameters tuned on one
series can simply fit that series. Running the old and new configurations on
silver, platinum and palladium — which played no part in the tuning — shows
whether the change is a property of the model or of gold.

    python experiments/tune_transfer.py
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

from continual.drift import build_controller                       # noqa: E402
from core.prequential import run_prequential                       # noqa: E402
from core.pretrain import build_pretrain_matrix, fit_batch_linear  # noqa: E402
from data_io.align import load                                     # noqa: E402
from experiments.holdout_assets import holdout_series              # noqa: E402
from experiments.regime_library import HORIZON, task_setup         # noqa: E402
from experiments.regime_library_control import error_scale         # noqa: E402
from experiments.tune_joint_volatility import CURRENT, build, tag  # noqa: E402
from features.online_features import OnlineFeatureBuilder          # noqa: E402
from learners.base import ZeroForecast                             # noqa: E402
from learners.online import build_schema                           # noqa: E402
from metrics import inference                                      # noqa: E402

CHOSEN = (0.001, 0.98, 0.99)


def main() -> None:
    config = yaml.safe_load(
        (ROOT / "config/online_config.yaml").read_text(encoding="utf-8"))
    base = load(ROOT / config["data"]["processed_file"])
    cfg, names, _, target_fn, scale, _ = task_setup("volatility", config)
    lag = max(cfg["metrics"]["diebold_mariano"]["newey_west_lag"], HORIZON)
    eval_start = pd.Timestamp(cfg["split"]["eval_start"])
    pretrain_end = pd.Timestamp(cfg["split"]["pretrain_end"])

    prices = {"vang": base["gold_price"], "bac": base["silver"]}
    for ticker, name, label in (("PL=F", "platinum", "bach kim"),
                                ("PA=F", "palladium", "palladium")):
        prices[label] = holdout_series(ticker, name, cfg["data"]["start"], base.index)

    rows = []
    for asset, series in prices.items():
        frame = base.copy()
        frame["gold_price"] = series
        frame = frame.dropna(subset=["gold_price"])
        feats, labels = build_pretrain_matrix(
            frame, names, pretrain_end, horizon=HORIZON,
            vol_window=cfg["target"]["vol_window"],
            clip_sigma=cfg["features"]["winsorize_sigma"],
            scale_target=scale, target_fn=target_fn)
        seed = fit_batch_linear(feats, labels, cfg["learner"]["huber_delta"])
        schema = build_schema(names)
        learners = {"B1": ZeroForecast("B1"),
                    "old": build(cfg, schema, CURRENT, "old", seed),
                    "new": build(cfg, schema, CHOSEN, "new", seed)}
        err = error_scale(frame, cfg, target_fn)
        result = run_prequential(
            frame=frame, learners=learners, feature_names=names, horizon=HORIZON,
            eval_start=eval_start, vol_window=cfg["target"]["vol_window"],
            clip_sigma=cfg["features"]["winsorize_sigma"],
            learn_from={"B1": frame.index[0], "old": eval_start, "new": eval_start},
            scale_target=scale, target_fn=target_fn,
            builder=OnlineFeatureBuilder(names, vol_window=cfg["target"]["vol_window"]),
            drift_controllers={n: build_controller(cfg, len(names), err)
                               for n in ("old", "new")},
        )
        pred = result.predictions
        y = pred["y_true"]
        b1 = float((y - pred["B1"]).abs().mean())
        dm = inference.diebold_mariano(y - pred["new"], y - pred["old"], lag)
        row = {"asset": asset,
               "rel_old": float((y - pred["old"]).abs().mean()) / b1,
               "rel_new": float((y - pred["new"]).abs().mean()) / b1,
               "p": dm["p_value"], "new_better": bool(dm["mean_diff"] < 0)}
        rows.append(row)
        print(f"  {asset:<10} cu {tag(CURRENT)} {row['rel_old']:.4f}   "
              f"moi {tag(CHOSEN)} {row['rel_new']:.4f}   p={row['p']:.4f} "
              f"{'moi tot hon' if row['new_better'] else 'moi te hon'}")

    out = pd.DataFrame(rows)
    out.to_csv(ROOT / "results" / "tune_transfer.csv", index=False)
    n_better = int(out["new_better"].sum())
    print(f"\n  Cau hinh moi tot hon tren {n_better}/{len(out)} tai san "
          f"(co y nghia p<0.05: {int(((out['p'] < 0.05) & out['new_better']).sum())})")
    print("\nWrote -> results/tune_transfer.csv")


if __name__ == "__main__":
    main()

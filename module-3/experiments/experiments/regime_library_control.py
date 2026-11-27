"""Round 6b: separate the recall effect from the no-reset effect.

Round 6 (``regime_library.py``, left untouched since it was pre-registered and
run) produced a confounded result. The regime library LIB beat plain online
learning M1a on the volatility task — gold p = 0.024, silver p = 0.027 — but
recalled an archived model only once per asset. On its other drift events it
kept the active model and did nothing, whereas M1a responds to every drift by
collapsing its Polyak average onto the live weights. So LIB differs from M1a in
two ways, and the gain could come from either.

Three arms, identical learner, features, calibration and detector:

    M1a   on drift: reset the Polyak average          (the existing reflex)
    NR    on drift: nothing                           (``IgnoreDrift``)
    LIB   on drift: archive, compare, maybe recall

    LIB vs NR   is the pure effect of recalling a past regime's model
    NR  vs M1a  is the effect of the Polyak reset this project has used since
                its first commit

=============================================================================
PRE-REGISTRATION — committed before the first run.
=============================================================================
Volatility task, h=5, gold and silver, evaluation 2009 onward.

Interpretation rules, fixed now:
  (a) LIB vs NR not significant (p >= 0.05) on both assets, and NR beats M1a
      with p < 0.05 on both
          -> round 6's gain came from SKIPPING THE RESET; recall contributed
             nothing measurable. The Polyak reset is harmful on this task.
  (b) LIB beats NR with p < 0.05 on both assets
          -> recall has an effect of its own.
  (c) anything else -> inconclusive, reported as such.
=============================================================================

    python experiments/regime_library_control.py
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
from experiments.run_experiment import build_learners              # noqa: E402
from features.online_features import OnlineFeatureBuilder          # noqa: E402
from learners.base import IgnoreDrift                              # noqa: E402
from learners.calibration import ShrinkageCalibrator               # noqa: E402
from learners.online import build_schema, make_learner, seed_linear_weights  # noqa: E402
from learners.regime_pool import RegimeLibraryLearner              # noqa: E402
from metrics import inference                                      # noqa: E402


def error_scale(frame, cfg, target_fn):
    pre = frame.loc[frame.index <= pd.Timestamp(cfg["split"]["pretrain_end"])]
    raw = (np.diff(np.log(pre["gold_price"].to_numpy(dtype=float)))
           if target_fn is None else
           np.array([target_fn(pre, j, j + HORIZON)
                     for j in range(len(pre) - HORIZON)]))
    return float(3.0 * np.std(raw))


def run_arms(frame, config, eval_start):
    cfg, names, kind, target_fn, scale, calibrate = task_setup("volatility", config)
    args = SimpleNamespace(learner=kind, task="volatility", features="")
    learners, learn_from, controllers = build_learners(
        cfg, frame, names, args, target_fn, scale, HORIZON)
    keep = {"B1", "M1a"}
    learners = {k: v for k, v in learners.items() if k in keep}
    controllers = {k: v for k, v in controllers.items() if k in keep}

    schema = build_schema(names)
    alpha = cfg["metrics"]["fading_alpha"]
    lib = RegimeLibraryLearner(make_learner(kind, schema, cfg, "LIB:in"),
                               seed_linear_weights, name="LIB")
    nr = IgnoreDrift(make_learner(kind, schema, cfg, "NR:in"), name="NR")
    learners["LIB"] = ShrinkageCalibrator(lib, alpha=alpha, name="LIB") if calibrate else lib
    learners["NR"] = ShrinkageCalibrator(nr, alpha=alpha, name="NR") if calibrate else nr

    scale_err = error_scale(frame, cfg, target_fn)
    for name in ("LIB", "NR"):
        learn_from[name] = learn_from["M1a"]
        controllers[name] = build_controller(cfg, len(names), scale_err)

    result = run_prequential(
        frame=frame, learners=learners, feature_names=names, horizon=HORIZON,
        eval_start=eval_start, vol_window=cfg["target"]["vol_window"],
        clip_sigma=cfg["features"]["winsorize_sigma"], learn_from=learn_from,
        scale_target=scale, target_fn=target_fn,
        builder=OnlineFeatureBuilder(names, vol_window=cfg["target"]["vol_window"]),
        drift_controllers=controllers,
    )
    return result, lib


def compare(pred, a, b, lag):
    y = pred["y_true"]
    dm = inference.diebold_mariano(y - pred[a], y - pred[b], lag)
    return dm["p_value"], bool(dm["mean_diff"] < 0)


def main() -> None:
    config = yaml.safe_load(
        (ROOT / "config/online_config.yaml").read_text(encoding="utf-8"))
    base = load(ROOT / config["data"]["processed_file"])
    eval_start = pd.Timestamp(config["split"]["eval_start"])
    lag = max(config["metrics"]["diebold_mariano"]["newey_west_lag"], HORIZON)

    rows, verdicts = [], {}
    for column, asset in (("gold_price", "vang"), ("silver", "bac")):
        frame = base.copy()
        frame["gold_price"] = base[column]
        result, lib = run_arms(frame, config, eval_start)
        pred = result.predictions
        base_mae = float((pred["y_true"] - pred["B1"]).abs().mean())
        print(f"\n{'=' * 80}\n  bien dong h=5, {asset}   LIB: {lib.report()}\n{'=' * 80}")
        for name in ("B1", "M1a", "NR", "LIB"):
            mae = float((pred["y_true"] - pred[name]).abs().mean())
            print(f"  {name:<4} MAE {mae:.5f}  RelMAE {mae / base_mae:.4f}")
        p_lib_nr, lib_wins = compare(pred, "LIB", "NR", lag)
        p_nr_m1a, nr_wins = compare(pred, "NR", "M1a", lag)
        p_lib_m1a, _ = compare(pred, "LIB", "M1a", lag)
        print(f"\n  LIB vs NR  (hieu ung GOI LAI)     p={p_lib_nr:.4f}  "
              f"{'LIB tot hon' if lib_wins else 'NR tot hon'}")
        print(f"  NR  vs M1a (hieu ung RESET Polyak) p={p_nr_m1a:.4f}  "
              f"{'NR tot hon -> reset CO HAI' if nr_wins else 'M1a tot hon -> reset CO LOI'}")
        print(f"  LIB vs M1a (vong 6, de doi chieu)  p={p_lib_m1a:.4f}")

        drift_counts = (result.drift_events[result.drift_events["level"] == "drift"]
                        .groupby("config").size().to_dict()
                        if not result.drift_events.empty else {})
        print(f"  so drift xac nhan theo cau hinh: {drift_counts}")

        verdicts[asset] = (p_lib_nr, lib_wins, p_nr_m1a, nr_wins)
        rows.append({"asset": asset, "p_LIB_vs_NR": p_lib_nr, "LIB_wins": lib_wins,
                     "p_NR_vs_M1a": p_nr_m1a, "NR_wins": nr_wins,
                     "p_LIB_vs_M1a": p_lib_m1a,
                     "recalls": lib.report()["recalls"],
                     **{f"drifts_{k}": v for k, v in drift_counts.items()}})

    pd.DataFrame(rows).to_csv(ROOT / "results" / "regime_library_control.csv",
                              index=False)

    print(f"\n{'=' * 80}\n  DIEN GIAI THEO QUY TAC DA DANG KY\n{'=' * 80}")
    a = all(v[0] >= 0.05 for v in verdicts.values()) and \
        all(v[3] and v[2] < 0.05 for v in verdicts.values())
    b = all(v[1] and v[0] < 0.05 for v in verdicts.values())
    if a:
        print("  (a) Loi the vong 6 den tu viec BO RESET. Goi lai khong dong gop "
              "gi do duoc.\n      Phan xa reset Polyak CO HAI tren task nay.")
    elif b:
        print("  (b) Goi lai co hieu ung RIENG.")
    else:
        print("  (c) KHONG KET LUAN DUOC.")
    print("\nWrote -> results/regime_library_control.csv")


if __name__ == "__main__":
    main()

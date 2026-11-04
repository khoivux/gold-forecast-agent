"""Round 6: recall a past regime's model instead of retraining — does it help?

The user's question, verbatim: when drift is detected, is there a way to learn
without forgetting? This project's answer so far was M3 (retrain on recent data
plus replay, gated against forgetting), and the 8x8 regime matrix showed it did
not reduce forgetting relative to plain online learning. ``RegimeLibraryLearner``
is the other classical answer: keep every regime's model, and when a regime
returns, recall the one that was learned last time.

It is tested where it can show value. Continual learning only has something to
preserve when there is skill to preserve, and on the return task there was none
(BWT about zero). The volatility task has real, replicated skill, and
volatility regimes — calm and stressed — are the textbook case of states that
recur.

The comparison is a clean A/B. LIB and M1a are the same learner with the same
features, calibration and drift detector. They differ in ONE thing — what they
do when drift is confirmed:

    M1a   reset the Polyak average onto the live weights (a reflex)
    LIB   archive the current model, score the library on the last 60
          sessions, recall the best one if it wins by more than 2%

M3 (retrain + replay + gate) is reported alongside as the other continual
method, and B1 as the baseline.

=============================================================================
PRE-REGISTRATION — committed before the first run.
=============================================================================
PRIMARY   volatility task, h=5, gold, evaluation 2009 onward
SUCCESS   LIB has lower MAE than M1a with Diebold-Mariano p < 0.05,
          AND lower MAE than M3,
          AND on silver (same settings) LIB again beats M1a with DM p < 0.05.
SECONDARY return task h=5 core, gold — reported, not part of the criterion.

Pre-stated risk: drift is confirmed only a handful of times per run, so the
library may act rarely. If LIB performs FEWER THAN 3 RECALLS on gold, the result
is reported as "mechanism did not engage", not as evidence against the idea:
an A/B in which arm B never does anything different cannot test B.
=============================================================================

    python experiments/regime_library.py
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
from experiments.run_experiment import (                           # noqa: E402
    build_learners, volatility_target,
)
from features.online_features import (                             # noqa: E402
    GVZ_FEATURES, VOLATILITY_FEATURES, OnlineFeatureBuilder,
)
from learners.calibration import ShrinkageCalibrator               # noqa: E402
from learners.online import build_schema, make_learner, seed_linear_weights  # noqa: E402
from learners.regime_pool import RegimeLibraryLearner              # noqa: E402
from metrics import inference                                      # noqa: E402

HORIZON = 5


def task_setup(task: str, config: dict):
    """Feature names, target function, learner kind — as run_experiment does."""
    cfg = yaml.safe_load(yaml.safe_dump(config))      # deep copy
    tcfg = cfg["tasks"][task]
    kind = tcfg["learner"]
    cfg["learner"]["params"][kind] = dict(tcfg.get("params", {}))
    if "polyak" in tcfg:                       # per-task override (round 19)
        cfg["learner"]["polyak"] = float(tcfg["polyak"])
    if tcfg.get("features") == "vol":
        names = cfg["features"]["full_set"] + list(VOLATILITY_FEATURES)
    elif tcfg.get("features") == "vol_gvz":          # round 27
        names = cfg["features"]["full_set"] + list(VOLATILITY_FEATURES) + list(GVZ_FEATURES)
    else:
        names = cfg["features"][f"{tcfg.get('features', 'core')}_set"]
    target_fn = volatility_target(HORIZON) if task == "volatility" else None
    scale = task != "volatility"
    return cfg, names, kind, target_fn, scale, bool(tcfg.get("calibrate", False))


def run_one(frame, task, config, eval_start):
    cfg, names, kind, target_fn, scale, calibrate = task_setup(task, config)
    args = SimpleNamespace(learner=kind, task=task, features="")
    learners, learn_from, controllers = build_learners(
        cfg, frame, names, args, target_fn, scale, HORIZON)

    # LIB: identical learner, identical calibration, identical detector.
    schema = build_schema(names)
    inner = make_learner(kind, schema, cfg, "LIB:in")
    lib = RegimeLibraryLearner(inner, seed_linear_weights, name="LIB")
    learners["LIB"] = (ShrinkageCalibrator(lib, alpha=cfg["metrics"]["fading_alpha"],
                                           name="LIB") if calibrate else lib)
    learn_from["LIB"] = learn_from["M1a"]
    if controllers:
        any_ctrl = next(iter(controllers.values()))
        scale_err = getattr(any_ctrl, "error_scale", None)
        if scale_err is None:
            # Recompute exactly as build_learners does.
            pre = frame.loc[frame.index <= pd.Timestamp(cfg["split"]["pretrain_end"])]
            raw = (np.diff(np.log(pre["gold_price"].to_numpy(dtype=float)))
                   if target_fn is None else
                   np.array([target_fn(pre, j, j + HORIZON)
                             for j in range(len(pre) - HORIZON)]))
            scale_err = float(3.0 * np.std(raw))
        controllers["LIB"] = build_controller(cfg, len(names), scale_err)

    result = run_prequential(
        frame=frame, learners=learners, feature_names=names, horizon=HORIZON,
        eval_start=eval_start, vol_window=cfg["target"]["vol_window"],
        clip_sigma=cfg["features"]["winsorize_sigma"], learn_from=learn_from,
        scale_target=scale, target_fn=target_fn,
        builder=OnlineFeatureBuilder(names, vol_window=cfg["target"]["vol_window"]),
        drift_controllers=controllers,
    )
    return result, lib


def table(result, lag):
    pred = result.predictions
    y = pred["y_true"]
    base = y - pred["B1"]
    rows = {}
    for name in ("B1", "M1a", "M2", "M3", "LIB"):
        if name not in pred.columns:
            continue
        e = y - pred[name]
        vs_m1a = inference.diebold_mariano(e, y - pred["M1a"], lag)
        rows[name] = {
            "MAE": float(e.abs().mean()),
            "RelMAE": float(e.abs().mean() / base.abs().mean()),
            "p vs B1": inference.diebold_mariano(e, base, lag)["p_value"],
            "p vs M1a": np.nan if name == "M1a" else vs_m1a["p_value"],
            "thang M1a": np.nan if name == "M1a" else float(vs_m1a["mean_diff"] < 0),
        }
    return pd.DataFrame(rows).T


def main() -> None:
    config = yaml.safe_load(
        (ROOT / "config/online_config.yaml").read_text(encoding="utf-8"))
    base = load(ROOT / config["data"]["processed_file"])
    eval_start = pd.Timestamp(config["split"]["eval_start"])
    lag = max(config["metrics"]["diebold_mariano"]["newey_west_lag"], HORIZON)

    out, verdict_rows = [], {}
    for task in ("volatility", "return_h5"):
        for column, asset in (("gold_price", "vang"), ("silver", "bac")):
            if task == "return_h5" and asset == "bac":
                continue
            frame = base.copy()
            frame["gold_price"] = base[column]
            result, lib = run_one(frame, task, config, eval_start)
            t = table(result, lag)
            rep = lib.report()
            print(f"\n{'=' * 90}\n  {task}  {asset}   LIB: {rep}\n{'=' * 90}")
            print(t.round(4).to_string())
            if lib.events:
                ev = pd.DataFrame([{"step": e.step, "chosen": e.chosen,
                                    "mae_active": e.mae_active,
                                    "mae_best": e.mae_best,
                                    "library": e.library_size}
                                   for e in lib.events])
                print("\n  Su kien drift cua LIB:")
                print(ev.round(5).to_string(index=False))
            for name, row in t.iterrows():
                out.append({"task": task, "asset": asset, "model": name,
                            **row.to_dict(), **({f"lib_{k}": v for k, v in rep.items()}
                                                if name == "LIB" else {})})
            verdict_rows[(task, asset)] = (t, rep)

    frame_out = pd.DataFrame(out)
    frame_out.to_csv(ROOT / "results" / "regime_library.csv", index=False)

    print(f"\n{'=' * 90}\n  PHAN QUYET THEO TIEU CHI DA DANG KY\n{'=' * 90}")
    t_g, rep_g = verdict_rows[("volatility", "vang")]
    t_s, _ = verdict_rows[("volatility", "bac")]
    if rep_g["recalls"] < 3:
        print(f"  LIB chi goi lai {rep_g['recalls']} lan tren vang (< 3)")
        print("  -> CO CHE KHONG KICH HOAT. A/B khong kiem duoc B.")
    else:
        c1 = t_g.loc["LIB", "MAE"] < t_g.loc["M1a", "MAE"] and t_g.loc["LIB", "p vs M1a"] < 0.05
        c2 = t_g.loc["LIB", "MAE"] < t_g.loc["M3", "MAE"]
        c3 = t_s.loc["LIB", "MAE"] < t_s.loc["M1a", "MAE"] and t_s.loc["LIB", "p vs M1a"] < 0.05
        print(f"  (1) LIB thang M1a tren vang, p<0.05 : {'DAT' if c1 else 'truot'}")
        print(f"  (2) LIB tot hon M3 tren vang       : {'DAT' if c2 else 'truot'}")
        print(f"  (3) LIB thang M1a tren bac, p<0.05  : {'DAT' if c3 else 'truot'}")
        print(f"  -> {'DAT' if (c1 and c2 and c3) else 'THAT BAI'}")
    print("\nWrote -> results/regime_library.csv")


if __name__ == "__main__":
    main()

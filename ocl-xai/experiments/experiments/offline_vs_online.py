"""Round 17: a model trained once offline, against the same model learning online.

The comparison the thesis title implies — offline versus online — has never
been in this project's tables. Every configuration either learns online (M1a,
M2, M3) or retrains on a schedule (B2). None is trained once and left alone,
which is what "an offline model" means in deployment.

Round 16 showed, on a seasonal toy model, that a frozen model is destroyed when
the pattern it learned breaks (R^2_oos -27%), while a fading online learner
loses almost nothing. This round asks the same question of the project's own
models.

Three arms, all starting from the SAME batch Huber fit on 2003-2008:

    STATIC   never updated again                      (offline, deployed)
    M2-raw   learns online from 2009, no calibration  (the only difference
                                                       from STATIC: it learns)
    M2       production: online + shrinkage calibration

Pre-registration: ``results/preregistration.log``, round 17.

    python experiments/offline_vs_online.py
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
from core.pretrain import build_pretrain_matrix, fit_batch_linear  # noqa: E402
from data_io.align import load                                     # noqa: E402
from experiments.regime_library import task_setup                  # noqa: E402
from experiments.run_experiment import build_learners              # noqa: E402
from features.online_features import OnlineFeatureBuilder          # noqa: E402
from learners.base import Frozen                                   # noqa: E402
from learners.online import build_schema, make_learner, seed_linear_weights  # noqa: E402
from metrics import inference                                      # noqa: E402


def run(task: str, config: dict, frame: pd.DataFrame):
    cfg, names, kind, target_fn, scale, _ = task_setup(task, config)
    if task == "volatility":
        horizon = cfg["target"]["aux_task"]["window"]
    else:
        horizon = cfg["tasks"][task].get("horizon") or cfg["target"]["horizon"]
    args = SimpleNamespace(learner=kind, task=task, features="")
    learners, learn_from, controllers = build_learners(
        cfg, frame, names, args, target_fn, scale, horizon)
    learners = {k: learners[k] for k in ("B1", "M2")}
    learn_from = {k: learn_from[k] for k in learners}
    controllers = {k: v for k, v in controllers.items() if k in learners}

    # The same batch fit that seeds M2, written into two fresh learners.
    pretrain_end = pd.Timestamp(cfg["split"]["pretrain_end"])
    feats, labels = build_pretrain_matrix(
        frame, names, pretrain_end, horizon=horizon,
        vol_window=cfg["target"]["vol_window"],
        clip_sigma=cfg["features"]["winsorize_sigma"],
        scale_target=scale, target_fn=target_fn)
    coef, intercept = fit_batch_linear(feats, labels, cfg["learner"]["huber_delta"])
    schema = build_schema(names)
    static_inner = make_learner(kind, schema, cfg, "STATIC:in")
    raw = make_learner(kind, schema, cfg, "M2-raw")
    seed_linear_weights(static_inner, coef, intercept)
    seed_linear_weights(raw, coef, intercept)
    learners["STATIC"] = Frozen(static_inner, name="STATIC")
    learners["M2-raw"] = raw
    for name in ("STATIC", "M2-raw"):
        learn_from[name] = learn_from["M2"]
    # Same drift reflex as the production online learners. STATIC gets none: a
    # model that never learns has nothing to do when drift is confirmed.
    controllers["M2-raw"] = build_controller(cfg, len(names),
                                             _scale(frame, cfg, target_fn, horizon))

    result = run_prequential(
        frame=frame, learners=learners, feature_names=names, horizon=horizon,
        eval_start=pd.Timestamp(cfg["split"]["eval_start"]),
        vol_window=cfg["target"]["vol_window"],
        clip_sigma=cfg["features"]["winsorize_sigma"], learn_from=learn_from,
        scale_target=scale, target_fn=target_fn,
        builder=OnlineFeatureBuilder(names, vol_window=cfg["target"]["vol_window"]),
        drift_controllers=controllers,
    )
    lag = max(cfg["metrics"]["diebold_mariano"]["newey_west_lag"], horizon)
    return result.predictions, lag


def _scale(frame, cfg, target_fn, horizon):
    pre = frame.loc[frame.index <= pd.Timestamp(cfg["split"]["pretrain_end"])]
    raw = (np.diff(np.log(pre["gold_price"].to_numpy(float))) if target_fn is None
           else np.array([target_fn(pre, j, j + horizon) for j in range(len(pre) - horizon)]))
    return float(3.0 * np.std(raw))


def main() -> None:
    config = yaml.safe_load(
        (ROOT / "config/online_config.yaml").read_text(encoding="utf-8"))
    frame = load(ROOT / config["data"]["processed_file"])

    rows, primary = [], None
    for task, label in (("volatility", "bien dong h=5"), ("return", "return h=1"),
                        ("return_h5", "return h=5")):
        pred, lag = run(task, config, frame)
        y = pred["y_true"]
        b1 = float((y - pred["B1"]).abs().mean())
        print(f"\n{'=' * 84}\n  {label}\n{'=' * 84}")
        for arm in ("STATIC", "M2-raw", "M2"):
            e = y - pred[arm]
            rel = float(e.abs().mean()) / b1
            row = {"task": label, "arm": arm, "rel_mae": rel}
            if arm != "STATIC":
                dm = inference.diebold_mariano(e, y - pred["STATIC"], lag)
                row.update({"p_vs_STATIC": dm["p_value"],
                            "beats_STATIC": bool(dm["mean_diff"] < 0)})
            rows.append(row)
            tail = (f"   vs STATIC p={row['p_vs_STATIC']:.4f} "
                    f"{'tot hon' if row['beats_STATIC'] else 'te hon'}"
                    if arm != "STATIC" else "")
            print(f"  {arm:<7} RelMAE {rel:.4f}{tail}")

        # Does the frozen model degrade with distance from 2008?
        yearly = pd.DataFrame({
            a: (y - pred[a]).abs().groupby(pred.index.year).mean()
            / (y - pred["B1"]).abs().groupby(pred.index.year).mean()
            for a in ("STATIC", "M2-raw")})
        print("  RelMAE theo nam:  " + "  ".join(
            f"{yr}:{r['STATIC']:.3f}/{r['M2-raw']:.3f}"
            for yr, r in yearly.iloc[::3].iterrows()) + "   (STATIC/M2-raw)")
        yearly.to_csv(ROOT / "results" / f"offline_vs_online_yearly_{task}.csv")

        if task == "volatility":
            dm = inference.diebold_mariano(y - pred["M2-raw"], y - pred["STATIC"], lag)
            primary = (dm["p_value"], dm["mean_diff"])

    pd.DataFrame(rows).to_csv(ROOT / "results" / "offline_vs_online.csv", index=False)
    p, d = primary
    print(f"\n{'=' * 84}\n  PHAN QUYET (PRIMARY: bien dong, M2-raw vs STATIC)\n{'=' * 84}")
    ok = d < 0 and p < 0.05
    print(f"  M2-raw - STATIC mean diff {d:+.5f}, p={p:.4f}  -> "
          f"{'DAT: hoc online thang model offline dong bang' if ok else 'THAT BAI'}")
    print("\nWrote -> results/offline_vs_online.csv")


if __name__ == "__main__":
    main()

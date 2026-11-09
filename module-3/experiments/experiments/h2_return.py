"""Round 13: is "online beats periodic retraining" on the return task an artefact?

The document prepared for the thesis advisor states, in its section 8, that the
ONLY robust conclusion of the return task is "online beats periodic
retraining": B2 at h=5 had MAE 1.8656% against the baseline's 1.8013%,
p = 0.0024 — significantly worse than doing nothing, and clearly worse than the
online learners.

That B2 used a 504-session window. Round 9b then showed what a 504-session
window does: it discards everything older than two years and forgets
catastrophically (Forgetting 0.856, against 0.0045 for an expanding window).
The same short window had already produced a false H2 win on the volatility
task, which rounds 10 and 11 corrected into a tie. So the advisor's document
may be resting its one robust return-task conclusion on a badly configured
opponent. It has to be checked before that document is sent.

=============================================================================
PRE-REGISTRATION — committed before the first run.
=============================================================================
Return task, gold, production setup, evaluation 2009 onward; h=5 (where the
claim was made) and h=1.

Arms: B1, M1a, M2, B2 (production, 504-session window), B2-exp/63 and
B2-exp/252 (expanding window, retrained quarterly and yearly).

PRIMARY, at h=5: M1a vs B2-exp/63, Diebold-Mariano.
    M1a better with p < 0.05  -> the conclusion is ROBUST to B2's window.
    otherwise                 -> the conclusion is an ARTEFACT of the 2-year
                                 window and must be restated as
                                 "online beats ROLLING-WINDOW retraining".
Reported alongside: every arm vs B1, and the same comparison at h=1.
=============================================================================

    python experiments/h2_return.py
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
from experiments.regime_library import task_setup                  # noqa: E402
from experiments.regime_library_control import error_scale         # noqa: E402
from experiments.run_experiment import build_learners              # noqa: E402
from features.online_features import OnlineFeatureBuilder          # noqa: E402
from learners.periodic import PeriodicRetrainLearner               # noqa: E402
from metrics import inference                                      # noqa: E402

BATCH = {"B2-exp/63": (100_000, 63), "B2-exp/252": (100_000, 252)}


def run(task: str, config: dict, frame: pd.DataFrame):
    cfg, names, kind, target_fn, scale, _ = task_setup(task, config)
    horizon = cfg["tasks"][task].get("horizon") or cfg["target"]["horizon"]
    args = SimpleNamespace(learner=kind, task=task, features="")
    learners, learn_from, controllers = build_learners(
        cfg, frame, names, args, target_fn, scale, horizon)
    keep = ("B1", "B2", "M1a", "M2")
    learners = {k: learners[k] for k in keep}
    learn_from = {k: learn_from[k] for k in keep}
    controllers = {k: v for k, v in controllers.items() if k in keep}

    b2 = cfg["configs"]["B2"]
    # error_scale is defined in terms of a 5-session label; recompute for h.
    pre = frame.loc[frame.index <= pd.Timestamp(cfg["split"]["pretrain_end"])]
    scale_err = float(3.0 * np.std(np.diff(np.log(pre["gold_price"].to_numpy(float)))))
    for name, (window, every) in BATCH.items():
        learners[name] = PeriodicRetrainLearner(
            name, window=window, retrain_every=every, epochs=b2["epochs"],
            huber_delta=cfg["learner"]["huber_delta"])
        learn_from[name] = learn_from["B2"]
        controllers[name] = build_controller(cfg, len(names), scale_err)

    result = run_prequential(
        frame=frame, learners=learners, feature_names=names, horizon=horizon,
        eval_start=pd.Timestamp(cfg["split"]["eval_start"]),
        vol_window=cfg["target"]["vol_window"],
        clip_sigma=cfg["features"]["winsorize_sigma"], learn_from=learn_from,
        scale_target=scale, target_fn=target_fn,
        builder=OnlineFeatureBuilder(names, vol_window=cfg["target"]["vol_window"]),
        drift_controllers=controllers,
    )
    return result.predictions, max(cfg["metrics"]["diebold_mariano"]["newey_west_lag"], horizon)


def main() -> None:
    config = yaml.safe_load(
        (ROOT / "config/online_config.yaml").read_text(encoding="utf-8"))
    frame = load(ROOT / config["data"]["processed_file"])

    rows, primary = [], None
    for task, label in (("return_h5", "h=5"), ("return", "h=1")):
        pred, lag = run(task, config, frame)
        y = pred["y_true"]
        print(f"\n{'=' * 80}\n  return {label}\n{'=' * 80}")
        print(f"  {'arm':<11} {'MAE %':>7} {'vs B1 p':>8} {'':>6} {'vs M1a p':>9} {'':>6}")
        for arm in ("B1", "B2", "B2-exp/63", "B2-exp/252", "M1a", "M2"):
            e = y - pred[arm]
            mae = 100 * float(e.abs().mean())
            d1 = inference.diebold_mariano(e, y - pred["B1"], lag)
            dm = inference.diebold_mariano(e, y - pred["M1a"], lag)
            print(f"  {arm:<11} {mae:7.4f} "
                  f"{(d1['p_value'] if arm != 'B1' else np.nan):8.4f} "
                  f"{('' if arm == 'B1' else ('tot hon' if d1['mean_diff'] < 0 else 'te hon')):>6} "
                  f"{(dm['p_value'] if arm != 'M1a' else np.nan):9.4f} "
                  f"{('' if arm == 'M1a' else ('tot hon' if dm['mean_diff'] < 0 else 'te hon')):>6}")
            rows.append({"task": label, "arm": arm, "mae_pct": mae,
                         "p_vs_B1": d1["p_value"], "diff_vs_B1": d1["mean_diff"],
                         "p_vs_M1a": dm["p_value"], "diff_vs_M1a": dm["mean_diff"]})
        if task == "return_h5":
            dm = inference.diebold_mariano(y - pred["M1a"], y - pred["B2-exp/63"], lag)
            primary = (dm["p_value"], dm["mean_diff"])

    pd.DataFrame(rows).to_csv(ROOT / "results" / "h2_return.csv", index=False)
    p, d = primary
    print(f"\n{'=' * 80}\n  PHAN QUYET (PRIMARY: M1a vs B2-exp/63, h=5)\n{'=' * 80}")
    print(f"  M1a - B2-exp/63 mean diff {d:+.6f}, p={p:.4f}")
    if d < 0 and p < 0.05:
        print("  -> BEN: online thang retrain dinh ky ke ca khi B2 khong vut du lieu.")
    else:
        print("  -> ARTEFACT cua cua so 2 nam. Phai phat bieu lai:")
        print("     'online thang retrain CUA SO TRUOT'.")
    print("\nWrote -> results/h2_return.csv")


if __name__ == "__main__":
    main()

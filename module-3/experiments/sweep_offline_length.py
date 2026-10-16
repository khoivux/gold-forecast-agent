"""Does a longer offline period help? And does a longer retraining window?

Two separate questions hide behind "more years of training":

1. **M2's pretrain length** — how much history the batch fit that seeds the
   online learner gets to see.
2. **B2's rolling window** — how much history each periodic retrain uses.

Only those two configurations have an "offline period" at all. M1a and M1b are
online from the first session: for them the training set *is* the stream, and
asking for more years only means starting earlier.

The comparison is only meaningful if every setting is scored on the **same**
sessions, so the evaluation window is pinned at 2013 onward throughout and the
pretrain cut-off is moved underneath it. Letting the evaluation window shrink
as the pretrain grows would confound the two.

    python experiments/sweep_offline_length.py
    python experiments/sweep_offline_length.py volatility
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

from core.prequential import run_prequential                        # noqa: E402
from core.pretrain import build_pretrain_matrix, fit_batch_linear   # noqa: E402
from data_io.align import load                                      # noqa: E402
from features.online_features import OnlineFeatureBuilder, VOLATILITY_FEATURES  # noqa: E402
from learners.base import ZeroForecast                              # noqa: E402
from learners.online import build_schema, make_learner, seed_linear_weights  # noqa: E402
from learners.periodic import PeriodicRetrainLearner                # noqa: E402
from metrics import accuracy                                        # noqa: E402

# Pinned so every row is scored on identical sessions.
EVAL_START = "2013-01-01"
PRETRAIN_ENDS = ["2005-12-31", "2006-12-31", "2008-12-31", "2010-12-31", "2012-12-31"]
B2_WINDOWS = [252, 504, 1008, 2016]


def setup(task, config):
    task_cfg = config.get("tasks", {}).get(task, {})
    kind = task_cfg.get("learner", config["learner"]["default"])
    config["learner"] = dict(config["learner"])
    config["learner"]["params"] = dict(config["learner"]["params"])
    if task_cfg.get("params"):
        config["learner"]["params"][kind] = dict(task_cfg["params"])

    if task_cfg.get("features") == "vol":
        names = config["features"]["full_set"] + list(VOLATILITY_FEATURES)
    else:
        names = config["features"][f"{task_cfg.get('features', 'core')}_set"]

    if task == "volatility":
        from experiments.run_experiment import volatility_target
        horizon = config["target"]["aux_task"]["window"]
        return kind, names, volatility_target(horizon), horizon, False
    return kind, names, None, config["target"]["horizon"], True


def main() -> None:
    task = sys.argv[1] if len(sys.argv) > 1 else "return"
    config = yaml.safe_load((ROOT / "config/online_config.yaml").read_text(encoding="utf-8"))
    kind, names, target_fn, horizon, scale_target = setup(task, config)
    frame = load(ROOT / config["data"]["processed_file"])

    print(f"Task {task}, learner {kind}, {len(names)} features")
    print(f"Evaluation pinned at {EVAL_START} onward for every row\n")

    def run(learners, learn_from):
        return run_prequential(
            frame=frame, learners=learners, feature_names=names, horizon=horizon,
            eval_start=pd.Timestamp(EVAL_START),
            vol_window=config["target"]["vol_window"],
            clip_sigma=config["features"]["winsorize_sigma"],
            learn_from=learn_from, scale_target=scale_target, target_fn=target_fn,
            builder=OnlineFeatureBuilder(names, vol_window=config["target"]["vol_window"]),
        )

    rows = []
    print("--- M2: how long should the pretrain window be? ---")
    for end in PRETRAIN_ENDS:
        pretrain_end = pd.Timestamp(end)
        features, labels = build_pretrain_matrix(
            frame, names, pretrain_end, horizon=horizon,
            vol_window=config["target"]["vol_window"],
            clip_sigma=config["features"]["winsorize_sigma"],
            scale_target=scale_target, target_fn=target_fn,
        )
        coef, intercept = fit_batch_linear(features, labels, config["learner"]["huber_delta"])
        m2 = make_learner(kind, build_schema(names), config, "M2")
        seed_linear_weights(m2, coef, intercept)

        learners = {"B1": ZeroForecast("B1"), "M2": m2}
        result = run(learners, {"B1": frame.index[0], "M2": pretrain_end})
        rel = accuracy.rel_mae(result.errors("M2"), result.errors("B1"))
        years = (pretrain_end - frame.index[0]).days / 365.25
        rows.append({"knob": "M2 pretrain", "value": end, "years": round(years, 1),
                     "n_train": len(labels), "rel_mae": rel})
        print(f"  pretrain -> {end}  ({years:4.1f} nam, {len(labels):>4} mau)  "
              f"RelMAE {rel:.4f}")

    print("\n--- B2: how long should the rolling retrain window be? ---")
    for window in B2_WINDOWS:
        b2 = PeriodicRetrainLearner(
            "B2", window=window,
            retrain_every=config["configs"]["B2"]["retrain_every"],
            epochs=config["configs"]["B2"]["epochs"],
            huber_delta=config["learner"]["huber_delta"],
        )
        learners = {"B1": ZeroForecast("B1"), "B2": b2}
        result = run(learners, {"B1": frame.index[0], "B2": frame.index[0]})
        rel = accuracy.rel_mae(result.errors("B2"), result.errors("B1"))
        rows.append({"knob": "B2 window", "value": window,
                     "years": round(window / 252, 1), "n_train": window, "rel_mae": rel})
        print(f"  window = {window:>4} phien ({window/252:4.1f} nam)  "
              f"RelMAE {rel:.4f}  retrains {b2.n_retrains}")

    table = pd.DataFrame(rows)
    out = ROOT / "results" / f"sweep_offline_{task}.csv"
    table.to_csv(out, index=False)
    print(f"\nWrote -> {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()

"""Ablation: does replay actually prevent forgetting, and does the gate matter?

Two dials, one question each.

``replay_samples``
    How much of the candidate's training set comes from old regimes.
    ``0`` means "train on the recent window only", which is the textbook recipe
    for catastrophic forgetting and therefore the baseline that has to fail.
    If it does not fail, replay is not earning its place and the report should
    say so.

``delta``
    The margin a candidate must clear on recent data. ``0.0`` promotes anything
    that is merely better; the pre-registered value is ``0.02``. Running both
    shows whether the gate is protecting the model or just blocking it.

What is measured, per configuration:

* **RelMAE** — overall accuracy, same definition as everywhere else.
* **promoted / rejected** — how often the gate fired.
* **forgetting** — mean difference between the candidate's and the champion's
  error on the exam sets, averaged over every verdict. Positive means the
  candidate was worse on old regimes, i.e. it had started to forget.
* **BWT** (backward transfer) — the same quantity with the sign flipped, to
  match the continual-learning convention where negative is bad.

This is a sensitivity analysis, not a tuning run. The headline numbers stay at
the pre-registered settings; this table says how much they depend on them.

    python experiments/ablate_continual.py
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

from continual.continual_learner import ContinualLearner     # noqa: E402
from continual.drift import build_controller                 # noqa: E402
from continual.replay import SegmentedReplayBuffer           # noqa: E402
from core.prequential import run_prequential                 # noqa: E402
from data_io.align import load                               # noqa: E402
from learners.base import ZeroForecast                       # noqa: E402
from learners.online import build_schema, make_learner, seed_linear_weights  # noqa: E402
from metrics import accuracy                                 # noqa: E402

GRID = [
    {"replay_samples": 200, "delta": 0.02, "epsilon": 0.05, "label": "full gate (pre-registered)"},
    {"replay_samples": 200, "delta": 0.02, "epsilon": 1e9,  "label": "NO forgetting gate"},
    {"replay_samples": 0,   "delta": 0.02, "epsilon": 0.05, "label": "no replay"},
    {"replay_samples": 0,   "delta": 0.02, "epsilon": 1e9,  "label": "no replay + NO gate"},
    {"replay_samples": 100, "delta": 0.02, "epsilon": 0.05, "label": "500:100"},
    {"replay_samples": 400, "delta": 0.02, "epsilon": 0.05, "label": "500:400"},
    {"replay_samples": 200, "delta": 0.00, "epsilon": 0.05, "label": "no margin on recent"},
]


def run_one(config, frame, feature_names, spec, task="return") -> dict:
    from experiments.run_experiment import volatility_target
    target_fn = (volatility_target(config["target"]["aux_task"]["window"])
                 if task == "volatility" else None)
    horizon = (config["target"]["aux_task"]["window"] if task == "volatility"
               else config["target"]["horizon"])
    scale_target = config["target"]["scale_by_volatility"] and task == "return"
    schema = build_schema(feature_names)
    kind = config["learner"]["default"]
    cl_cfg = config["continual"]

    buffer = SegmentedReplayBuffer(**cl_cfg["replay_buffer"])
    m3 = ContinualLearner(
        factory=lambda nm: make_learner(kind, schema, config, nm),
        seed_weights=seed_linear_weights,
        buffer=buffer,
        name="M3",
        recent_window=cl_cfg["recent_window"],
        replay_samples=spec["replay_samples"],
        delta=spec["delta"],
        epsilon=spec.get("epsilon", cl_cfg["epsilon"]),
        shadow_bars=cl_cfg["shadow_bars"],
        huber_delta=config["learner"]["huber_delta"],
    )

    learners = {"B1": ZeroForecast("B1"), "M3": m3}
    # Scale must come from the TASK's own raw target. Using the return scale on
    # the volatility task makes every error clip at 1.0, the stream goes flat,
    # and the detector never fires - which looks exactly like "no drift".
    pretrain = frame.loc[frame.index <= pd.Timestamp(config["split"]["pretrain_end"])]
    if target_fn is None:
        raw_targets = np.diff(np.log(pretrain["gold_price"].to_numpy(float)))
    else:
        raw_targets = np.array([target_fn(pretrain, j, j + horizon)
                                for j in range(len(pretrain) - horizon)])
    error_scale = float(3.0 * np.std(raw_targets))

    result = run_prequential(
        frame=frame,
        learners=learners,
        feature_names=feature_names,
        horizon=horizon,
        eval_start=pd.Timestamp(config["split"]["eval_start"]),
        vol_window=config["target"]["vol_window"],
        clip_sigma=config["features"]["winsorize_sigma"],
        learn_from={"B1": frame.index[0], "M3": frame.index[0]},
        scale_target=scale_target,
        target_fn=target_fn,
        drift_controllers={"M3": build_controller(config, len(feature_names), error_scale)},
    )

    rel = accuracy.rel_mae(result.errors("M3"), result.errors("B1"))

    # Forgetting: candidate minus champion on the held-out exam sets.
    gaps = [
        r.mae_candidate_exam - r.mae_champion_exam
        for r in m3.promotions
        if np.isfinite(r.mae_candidate_exam) and np.isfinite(r.mae_champion_exam)
    ]
    forgetting = float(np.mean(gaps)) if gaps else float("nan")

    return {
        "config": spec["label"],
        "replay": spec["replay_samples"],
        "delta": spec["delta"],
        "epsilon": spec.get("epsilon", cl_cfg["epsilon"]),
        "rel_mae": rel,
        "candidates": m3.n_candidates,
        "promoted": m3.n_promoted,
        "rejected": m3.n_rejected,
        "forgetting": forgetting,
        "bwt": -forgetting if np.isfinite(forgetting) else float("nan"),
        "segments": buffer.n_segments,
    }


def main() -> None:
    task = sys.argv[1] if len(sys.argv) > 1 else "return"
    config = yaml.safe_load((ROOT / "config/online_config.yaml").read_text(encoding="utf-8"))
    task_cfg = config.get("tasks", {}).get(task, {})
    if task_cfg:
        config["learner"] = dict(config["learner"])
        config["learner"]["default"] = task_cfg.get("learner", config["learner"]["default"])
        config["learner"]["params"] = dict(config["learner"]["params"])
        config["learner"]["params"][config["learner"]["default"]] = dict(task_cfg["params"])
    feature_names = config["features"][f"{task_cfg.get('features', 'core')}_set"]
    frame = load(ROOT / config["data"]["processed_file"])

    print(f"Ablation over {len(frame)} sessions, {len(GRID)} configurations\n")
    rows = []
    for spec in GRID:
        row = run_one(config, frame, feature_names, spec, task)
        rows.append(row)
        print(f"  {row['config']:26} RelMAE {row['rel_mae']:.4f}  "
              f"promoted {row['promoted']}/{row['candidates']}  "
              f"forgetting {row['forgetting']:+.4f}")

    table = pd.DataFrame(rows)
    print("\n" + "=" * 100)
    print(table.round(4).to_string(index=False))
    print("\nforgetting > 0  = candidate was worse than champion on old regimes")
    print("BWT (= -forgetting) negative is the continual-learning convention for forgetting")

    out = ROOT / "results" / f"ablation_continual_{task}.csv"
    table.to_csv(out, index=False)
    print(f"\nWrote -> {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()

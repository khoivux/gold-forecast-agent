"""Neural results need several seeds before they mean anything.

A single run of a randomly initialised network on a target this noisy says very
little: the seed moves the result by roughly as much as the architecture does.
Five seeds per model, reported as mean +/- standard deviation, against the
linear learner — which is deterministic and therefore has no error bar.

The comparison only counts if the linear learner falls outside the neural
model's spread. A neural mean that is better but whose range straddles the
linear result is not evidence of anything.

Pretrain window only; choosing an architecture on the evaluation period would
be rule L10 leakage.

    python experiments/deep_seeds.py
    python experiments/deep_seeds.py volatility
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
from data_io.align import load                                      # noqa: E402
from features.online_features import OnlineFeatureBuilder, VOLATILITY_FEATURES  # noqa: E402
from learners.base import ZeroForecast                              # noqa: E402
from learners.calibration import ShrinkageCalibrator                # noqa: E402
from learners.online import build_schema, make_learner              # noqa: E402
from learners.torch_online import OnlineTorchLearner                # noqa: E402
from metrics import accuracy                                        # noqa: E402

SEEDS = [0, 1, 2, 3, 4]
SCORE_FROM = "2005-01-01"
MODELS = [
    ("mlp", 4, 1), ("mlp", 8, 1),
    ("gru", 4, 1), ("gru", 8, 1), ("gru", 8, 5), ("gru", 8, 20),
    ("lstm", 8, 1), ("lstm", 16, 1),
]


def main() -> None:
    task = sys.argv[1] if len(sys.argv) > 1 else "return"
    config = yaml.safe_load((ROOT / "config/online_config.yaml").read_text(encoding="utf-8"))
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
    n_features = len(names)

    def score(learner) -> float:
        if calibrate:
            learner = ShrinkageCalibrator(learner, alpha=config["metrics"]["fading_alpha"])
        result = run_prequential(
            frame=frame,
            learners={"B1": ZeroForecast("B1"), "cand": learner},
            feature_names=names, horizon=horizon,
            eval_start=pd.Timestamp(SCORE_FROM),
            vol_window=config["target"]["vol_window"],
            clip_sigma=config["features"]["winsorize_sigma"],
            scale_target=scale_target, target_fn=target_fn,
            builder=OnlineFeatureBuilder(names, vol_window=config["target"]["vol_window"]),
        )
        return accuracy.rel_mae(result.errors("cand"), result.errors("B1"))

    print(f"Task {task}, {n_features} features, calibration {calibrate}, "
          f"{len(SEEDS)} seeds")
    reference = score(make_learner(kind, build_schema(names), config, "c"))
    print(f"\n  {kind} (deterministic)   RelMAE {reference:.4f}\n")

    rows = [{"model": f"{kind} (linear)", "n_params": n_features + 1,
             "mean": reference, "std": 0.0, "min": reference, "max": reference,
             "beats_linear": False}]

    for arch, hidden, tbptt in MODELS:
        label = f"{arch}-{hidden}" + (f" tbptt={tbptt}" if tbptt > 1 else "")
        scores = []
        for seed in SEEDS:
            try:
                scores.append(score(OnlineTorchLearner(
                    n_features, arch, hidden, lr=1e-3, tbptt=tbptt, seed=seed)))
            except Exception as error:  # noqa: BLE001
                print(f"  {label:22} FAILED {type(error).__name__}: {str(error)[:50]}")
                break
        if len(scores) < len(SEEDS):
            continue

        values = np.asarray(scores)
        n_params = OnlineTorchLearner(n_features, arch, hidden).n_parameters
        # "Better" only counts when the whole spread clears the linear result.
        decisive = values.max() < reference
        rows.append({"model": label, "n_params": n_params,
                     "mean": values.mean(), "std": values.std(ddof=1),
                     "min": values.min(), "max": values.max(),
                     "beats_linear": bool(decisive)})
        verdict = "  <- thang han" if decisive else (
            "  (trung binh tot hon, nhung pham vi chong lan)"
            if values.mean() < reference else "")
        print(f"  {label:22} {values.mean():.4f} +/- {values.std(ddof=1):.4f}  "
              f"[{values.min():.4f}, {values.max():.4f}]  "
              f"{n_params:>5} tham so{verdict}")

    table = pd.DataFrame(rows).sort_values("mean")
    print("\n" + "=" * 92)
    print(table.round(4).to_string(index=False))

    out = ROOT / "results" / f"deep_seeds_{task}.csv"
    table.to_csv(out, index=False)
    print(f"\nWrote -> {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()

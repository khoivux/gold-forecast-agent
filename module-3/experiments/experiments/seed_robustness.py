"""Round 12: are the M3 and POOL numbers a single roll of the dice?

Two configurations in this project contain randomness, and every number
reported for them so far comes from one seed:

    M3     the replay buffer samples by reservoir and splits off exam sets at
           random (``SegmentedReplayBuffer``, seed fixed at 42)
    POOL   one of its three experts is an adaptive random forest
           (CapyMOA ``AdaptiveRandomForestRegressor``, seed left at default)

Several conclusions rest on comparing them with the deterministic online
learner M1a — "continual learning does not improve on plain online learning",
"the pool does not help" — on gaps of a few thousandths of RelMAE. A seed
effect of that size would turn each of those conclusions into "within noise".

=============================================================================
PRE-REGISTRATION — committed before the first run.
=============================================================================
Seeds 1, 2, 3, 4, 5 for both the replay buffer (M3) and the forest (POOL).
Production setup otherwise. Tasks: volatility h=5 and return h=1.

For each task and each of M3, POOL:
    "does not improve on M1a" is ROBUST iff its RelMAE >= M1a's on at least
    4 of the 5 seeds.
    If it beats M1a on 2 or more seeds, the reported conclusion is downgraded
    to "indistinguishable from M1a within seed variation".
Reported in full: mean, standard deviation, min and max RelMAE across seeds.
=============================================================================

    python experiments/seed_robustness.py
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

from core.prequential import run_prequential                       # noqa: E402
from data_io.align import load                                     # noqa: E402
from experiments.regime_library import task_setup                  # noqa: E402
from experiments.run_experiment import build_learners              # noqa: E402
from features.online_features import OnlineFeatureBuilder          # noqa: E402

SEEDS = (1, 2, 3, 4, 5)
KEEP = ("B1", "M1a", "M3", "POOL")


def run_seed(task: str, seed: int, config: dict, frame: pd.DataFrame):
    cfg, names, kind, target_fn, scale, _ = task_setup(task, config)
    cfg["continual"]["replay_buffer"]["seed"] = seed
    cfg["learner"]["params"].setdefault("arf_reg", {})
    cfg["learner"]["params"]["arf_reg"] = dict(cfg["learner"]["params"]["arf_reg"])
    cfg["learner"]["params"]["arf_reg"]["random_seed"] = seed

    horizon = (cfg["target"]["aux_task"]["window"] if task == "volatility"
               else (cfg["tasks"][task].get("horizon") or cfg["target"]["horizon"]))
    args = SimpleNamespace(learner=kind, task=task, features="")
    learners, learn_from, controllers = build_learners(
        cfg, frame, names, args, target_fn, scale, horizon)
    learners = {k: learners[k] for k in KEEP if k in learners}
    learn_from = {k: learn_from[k] for k in learners}
    controllers = {k: v for k, v in controllers.items() if k in learners}

    result = run_prequential(
        frame=frame, learners=learners, feature_names=names, horizon=horizon,
        eval_start=pd.Timestamp(cfg["split"]["eval_start"]),
        vol_window=cfg["target"]["vol_window"],
        clip_sigma=cfg["features"]["winsorize_sigma"], learn_from=learn_from,
        scale_target=scale, target_fn=target_fn,
        builder=OnlineFeatureBuilder(names, vol_window=cfg["target"]["vol_window"]),
        drift_controllers=controllers,
    )
    pred = result.predictions
    y = pred["y_true"]
    b1 = float((y - pred["B1"]).abs().mean())
    return {k: float((y - pred[k]).abs().mean()) / b1 for k in learners if k != "B1"}


def main() -> None:
    config = yaml.safe_load(
        (ROOT / "config/online_config.yaml").read_text(encoding="utf-8"))
    frame = load(ROOT / config["data"]["processed_file"])

    rows = []
    for task in ("volatility", "return"):
        for seed in SEEDS:
            rel = run_seed(task, seed, config, frame)
            rows.append({"task": task, "seed": seed, **rel})
            print(f"  {task:<10} seed {seed}: " + "  ".join(
                f"{k} {v:.4f}" for k, v in rel.items()))

    out = pd.DataFrame(rows)
    out.to_csv(ROOT / "results" / "seed_robustness.csv", index=False)

    print(f"\n{'=' * 84}\n  PHAN QUYET THEO TIEU CHI DA DANG KY\n{'=' * 84}")
    for task, grp in out.groupby("task", sort=False):
        print(f"\n  {task}:  M1a (tat dinh) = {grp['M1a'].iloc[0]:.4f}")
        for arm in ("M3", "POOL"):
            if arm not in grp:
                continue
            v = grp[arm]
            beats = int((v < grp["M1a"]).sum())
            verdict = ("BEN: khong cai thien M1a" if beats <= 1 else
                       "HA CAP: khong phan biet duoc voi M1a trong bien thien seed")
            print(f"    {arm:<5} TB {v.mean():.4f}  sd {v.std(ddof=1):.4f}  "
                  f"[{v.min():.4f}, {v.max():.4f}]   thang M1a {beats}/5 seed  -> {verdict}")
    print("\nWrote -> results/seed_robustness.csv")


if __name__ == "__main__":
    main()

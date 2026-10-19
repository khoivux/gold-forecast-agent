"""Round 9: test the explanation, not another variant.

Five continual-learning results in this project have come back negative or
unreplicated:

* M3 (retrain + replay + forgetting gate) did not reduce forgetting relative
  to plain online learning on the 8x8 regime matrix (p = 0.684);
* yet ablating M3's protection made it WORSE than the baseline (1.0221);
* the regime library helped twice on the assets it was discovered on, hurt
  significantly on the one fresh asset where it engaged (soybeans, p = 0.0013),
  and chased noise when consulted on a schedule;
* with a proper statistical switching rule it recalled 2 times in ~500
  opportunities — it almost never found an archived model significantly better
  than the current one.

One explanation covers all of them:

    H9  Catastrophic forgetting is a property of BATCH RETRAINING, not of
        online learning with a constant step. A constant-step online learner
        forgets gradually, so its current model is always reasonably recent:
        there is nothing for a library to recall, and nothing for a gate to
        protect. Machinery that retrains in batches (M3's candidate, B2)
        creates the forgetting it then has to manage.

This makes a testable prediction that none of the earlier rounds checked. B2
refits a batch model on the last 504 sessions every 63 sessions; after two
years it retains nothing of an older regime. If H9 is right, B2 must forget
far more than the online learner on the regime matrix.

The primary comparison holds everything but the learning mode fixed: B2 and
M1a-raw are both UNCALIBRATED linear models on the same features, target and
withheld exam sets. (The production M1a on the volatility task is wrapped in
shrinkage calibration, whose lambda also moves over time and would add its own
variation to the matrix; it is reported as a secondary comparison.)

=============================================================================
PRE-REGISTRATION — committed before the first run.
=============================================================================
Task: volatility, h=5 (where there is skill to forget). Regime matrix exactly
as in regime_matrix.py: 1 in 10 sessions withheld as exam data, snapshots at
the regime boundaries, paired bootstrap (1,000 draws) over the exam sets.

PRIMARY — B2 minus M1a-raw:
    H9 SUPPORTED  iff  Forgetting difference > 0 with 95% CI lower bound > 0
                  AND  BWT difference > 0 with 95% CI lower bound > 0.
    H9 REFUTED    iff  either difference has 95% CI upper bound < 0
                       (batch retraining forgets LESS).
    Otherwise     NOT SUPPORTED — the explanation is not confirmed.
SECONDARY: B2 minus calibrated M1a; and the return task h=5, reported only.
=============================================================================

    python experiments/forgetting_mechanism.py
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
from data_io.align import load                                     # noqa: E402
from experiments.regime_matrix import (                            # noqa: E402
    HOLDOUT_EVERY, MIN_EXAM, N_RESAMPLES, bootstrap_summaries, matrix_of,
    regime_of, summarise_matrix,
)
from experiments.run_experiment import volatility_target           # noqa: E402
from features.online_features import (                             # noqa: E402
    VOLATILITY_FEATURES, OnlineFeatureBuilder,
)
from learners.calibration import ShrinkageCalibrator               # noqa: E402
from learners.online import build_schema, make_learner             # noqa: E402
from learners.periodic import PeriodicRetrainLearner               # noqa: E402


def run_task(task: str, config: dict):
    cfg = yaml.safe_load(yaml.safe_dump(config))
    tcfg = cfg["tasks"][task]
    kind = tcfg["learner"]
    cfg["learner"]["params"][kind] = dict(tcfg.get("params", {}))
    names = (cfg["features"]["full_set"] + list(VOLATILITY_FEATURES)
             if tcfg.get("features") == "vol"
             else cfg["features"][f"{tcfg.get('features', 'core')}_set"])
    if task == "volatility":
        horizon = cfg["target"]["aux_task"]["window"]
        target_fn, scale_target = volatility_target(horizon), False
    else:
        horizon = tcfg.get("horizon") or cfg["target"]["horizon"]
        target_fn, scale_target = None, True

    frame = load(ROOT / cfg["data"]["processed_file"])
    regimes = cfg["regimes"]
    schema = build_schema(names)
    boundaries = [pd.Timestamp(r["start"]) - pd.Timedelta(days=1) for r in regimes[1:]]
    boundaries.append(frame.index[-1])

    b2cfg = cfg["configs"]["B2"]
    learners = {
        "M1a-raw": make_learner(kind, schema, cfg, "M1a-raw"),
        "B2": PeriodicRetrainLearner(
            "B2", window=b2cfg["window"], retrain_every=b2cfg["retrain_every"],
            epochs=b2cfg["epochs"], huber_delta=cfg["learner"]["huber_delta"]),
    }
    if tcfg.get("calibrate"):
        learners["M1a"] = ShrinkageCalibrator(
            make_learner(kind, schema, cfg, "M1a"),
            alpha=cfg["metrics"]["fading_alpha"], name="M1a")

    pre = frame.loc[frame.index <= pd.Timestamp(cfg["split"]["pretrain_end"])]
    raw = (np.diff(np.log(pre["gold_price"].to_numpy(dtype=float)))
           if target_fn is None else
           np.array([target_fn(pre, j, j + horizon) for j in range(len(pre) - horizon)]))
    controllers = {n: build_controller(cfg, len(names), float(3.0 * np.std(raw)))
                   for n in learners}

    result = run_prequential(
        frame=frame, learners=learners, feature_names=names, horizon=horizon,
        eval_start=pd.Timestamp(cfg["split"]["eval_start"]),
        vol_window=cfg["target"]["vol_window"],
        clip_sigma=cfg["features"]["winsorize_sigma"],
        learn_from={n: frame.index[0] for n in learners},
        scale_target=scale_target, target_fn=target_fn,
        builder=OnlineFeatureBuilder(names, vol_window=cfg["target"]["vol_window"]),
        drift_controllers=controllers,
        snapshot_dates=boundaries, holdout_every=HOLDOUT_EVERY,
    )

    exams: dict[int, dict] = {}
    for sample in result.exam_samples:
        rid = regime_of(sample["timestamp"], regimes)
        if rid is None:
            continue
        bucket = exams.setdefault(rid, {"X": [], "y": []})
        bucket["X"].append(sample["features"])
        bucket["y"].append(sample["y_scaled"])
    for bucket in exams.values():
        bucket["X"] = np.vstack(bucket["X"])
        bucket["y"] = np.asarray(bucket["y"], dtype=float)
    ids = sorted(exams)
    reliable = [j for j, r in enumerate(ids) if len(exams[r]["y"]) >= MIN_EXAM]
    return result, exams, ids, reliable, regimes, cfg


def main() -> None:
    config = yaml.safe_load(
        (ROOT / "config/online_config.yaml").read_text(encoding="utf-8"))
    seed = config["output"]["random_seed"]
    rows, verdict = [], None

    for task in ("volatility", "return_h5"):
        result, exams, ids, reliable, regimes, cfg = run_task(task, config)
        print(f"\n{'#' * 84}\n#  {task}\n{'#' * 84}")
        print("  tap thi: " + "  ".join(f"R{r}={len(exams[r]['y'])}" for r in ids))

        for name in [n for n in ("M1a-raw", "M1a", "B2") if n in result.snapshots]:
            states = result.snapshots[name]
            ordered = [states[d] for d in sorted(states)]
            if any(s is None for s in ordered):
                print(f"  {name}: thieu snapshot (model chua fit)")
                continue
            stats = summarise_matrix(matrix_of(ordered, exams, ids), reliable, len(ids))
            print(f"  {name:<8} BWT {stats['bwt']:+.4f}   Forgetting "
                  f"{stats['forgetting']:+.4f}   FWT {stats['fwt']:+.4f}")
            rows.append({"task": task, "model": name, "bwt": stats["bwt"],
                         "forgetting": stats["forgetting"], "fwt": stats["fwt"]})

        for pair in (("M1a-raw", "B2"), ("M1a", "B2")):
            if not all(p in result.snapshots for p in pair):
                continue
            snaps = {p: result.snapshots[p] for p in pair}
            cis = bootstrap_summaries(snaps, exams, ids, reliable, N_RESAMPLES, seed)
            diff = cis.get("diff")
            if not diff:
                continue
            print(f"\n  HIEU {pair[1]} - {pair[0]}  (duong = B2 QUEN NHIEU HON)")
            for key in ("forgetting", "bwt", "fwt"):
                mean, lo, hi, pv, _ = diff[key]
                print(f"    {key:<10} {mean:+.4f}  CI95 [{lo:+.4f}, {hi:+.4f}]  p={pv:.3f}")
                rows.append({"task": task, "model": f"{pair[1]}-{pair[0]}",
                             "metric": key, "diff": mean, "ci_low": lo,
                             "ci_high": hi, "p": pv})
            if task == "volatility" and pair == ("M1a-raw", "B2"):
                f, b = diff["forgetting"], diff["bwt"]
                if f[0] > 0 and f[1] > 0 and b[0] > 0 and b[1] > 0:
                    verdict = "H9 DUOC UNG HO"
                elif f[2] < 0 or b[2] < 0:
                    verdict = "H9 BI BAC BO (retrain theo lo quen IT hon)"
                else:
                    verdict = "H9 KHONG DUOC UNG HO"

    pd.DataFrame(rows).to_csv(ROOT / "results" / "forgetting_mechanism.csv", index=False)
    print(f"\n{'=' * 84}\n  PHAN QUYET (PRIMARY: bien dong, B2 - M1a-raw)\n{'=' * 84}")
    print(f"  -> {verdict}")
    print("\nWrote -> results/forgetting_mechanism.csv")


if __name__ == "__main__":
    main()

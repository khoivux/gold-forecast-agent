"""Round 9b: is it batch fitting, or is it discarding old data?

Round 9 supported H9 decisively: on the volatility task the periodically
retrained B2 forgot 12.5 times more than the online learner (Forgetting 0.856
against 0.069, difference CI [0.54, 1.11]). The first objection anyone will
raise is that B2's window is short — 504 sessions, two years — and a longer
window would forget less.

That objection is right, and taking it seriously sharpens the claim. There are
two things B2 does that the online learner does not:

    (1) it fits in BATCHES, from scratch, every 63 sessions
    (2) it DISCARDS everything older than its window

A constant-step online learner never discards anything outright; its memory
fades exponentially. So the question is which of the two causes the
forgetting. Three B2 variants separate them:

    B2-504    discard beyond 2 years          (round 9)
    B2-2016   discard beyond 8 years          (the "fair" B2 of compare_b2.py,
                                               RelMAE 0.9308 on this task)
    B2-exp    expanding window: batch fitting, NOTHING discarded

If B2-exp forgets about as little as online learning, the mechanism is the hard
window, not batch fitting — and the precise statement is "forgetting comes from
discarding data with a hard cut-off; online learning has a soft, decaying
memory instead".

=============================================================================
PRE-REGISTRATION — committed before the first run.
=============================================================================
Volatility task, h=5; regime matrix exactly as rounds 1 and 9; M1a-raw as the
online reference; paired bootstrap, 1,000 draws.

ROBUSTNESS (H9 survives a 4x longer window):
    SUPPORTED iff B2-2016 minus M1a-raw has Forgetting CI95 lower bound > 0
              AND BWT CI95 lower bound > 0.

MECHANISM (no directional prediction, reported to locate the cause):
    If B2-exp minus M1a-raw has a Forgetting CI95 that includes 0 or lies
    below 0, the forgetting is attributed to the hard window, not to batch
    fitting. If it lies above 0, batch fitting itself forgets.
=============================================================================

    python experiments/forgetting_window.py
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
from learners.online import build_schema, make_learner             # noqa: E402
from learners.periodic import PeriodicRetrainLearner               # noqa: E402

WINDOWS = {"B2-504": 504, "B2-2016": 2016, "B2-exp": 100_000}


def main() -> None:
    config = yaml.safe_load(
        (ROOT / "config/online_config.yaml").read_text(encoding="utf-8"))
    cfg = yaml.safe_load(yaml.safe_dump(config))
    tcfg = cfg["tasks"]["volatility"]
    kind = tcfg["learner"]
    cfg["learner"]["params"][kind] = dict(tcfg.get("params", {}))
    names = cfg["features"]["full_set"] + list(VOLATILITY_FEATURES)
    horizon = cfg["target"]["aux_task"]["window"]
    target_fn = volatility_target(horizon)

    frame = load(ROOT / cfg["data"]["processed_file"])
    regimes = cfg["regimes"]
    schema = build_schema(names)
    boundaries = [pd.Timestamp(r["start"]) - pd.Timedelta(days=1) for r in regimes[1:]]
    boundaries.append(frame.index[-1])

    b2 = cfg["configs"]["B2"]
    learners = {"M1a-raw": make_learner(kind, schema, cfg, "M1a-raw")}
    for name, window in WINDOWS.items():
        learners[name] = PeriodicRetrainLearner(
            name, window=window, retrain_every=b2["retrain_every"],
            epochs=b2["epochs"], huber_delta=cfg["learner"]["huber_delta"])

    pre = frame.loc[frame.index <= pd.Timestamp(cfg["split"]["pretrain_end"])]
    raw = np.array([target_fn(pre, j, j + horizon) for j in range(len(pre) - horizon)])
    controllers = {n: build_controller(cfg, len(names), float(3.0 * np.std(raw)))
                   for n in learners}

    result = run_prequential(
        frame=frame, learners=learners, feature_names=names, horizon=horizon,
        eval_start=pd.Timestamp(cfg["split"]["eval_start"]),
        vol_window=cfg["target"]["vol_window"],
        clip_sigma=cfg["features"]["winsorize_sigma"],
        learn_from={n: frame.index[0] for n in learners},
        scale_target=False, target_fn=target_fn,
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

    pred = result.predictions
    base_mae = float((pred["y_true"]).abs().mean())       # B1 forecasts 0
    print(f"{'model':<9} {'RelMAE':>7}  {'BWT':>8} {'Forgetting':>11} {'FWT':>8}")
    rows = []
    for name in learners:
        states = result.snapshots.get(name, {})
        ordered = [states[d] for d in sorted(states)]
        rel = float((pred["y_true"] - pred[name]).abs().mean()) / base_mae
        if not ordered or any(s is None for s in ordered):
            print(f"{name:<9} {rel:7.4f}  (thieu snapshot)")
            continue
        st = summarise_matrix(matrix_of(ordered, exams, ids), reliable, len(ids))
        print(f"{name:<9} {rel:7.4f}  {st['bwt']:+8.4f} {st['forgetting']:+11.4f} "
              f"{st['fwt']:+8.4f}")
        rows.append({"model": name, "rel_mae": rel, **{k: st[k] for k in
                     ("bwt", "forgetting", "fwt")}})

    verdicts = {}
    for name in WINDOWS:
        snaps = {"M1a-raw": result.snapshots["M1a-raw"], name: result.snapshots[name]}
        diff = bootstrap_summaries(snaps, exams, ids, reliable, N_RESAMPLES,
                                   cfg["output"]["random_seed"]).get("diff")
        if not diff:
            continue
        print(f"\n  {name} - M1a-raw  (duong = B2 quen nhieu hon)")
        for key in ("forgetting", "bwt", "fwt"):
            mean, lo, hi, pv, _ = diff[key]
            print(f"    {key:<10} {mean:+.4f}  CI95 [{lo:+.4f}, {hi:+.4f}]  p={pv:.3f}")
            rows.append({"model": f"{name}-M1a-raw", "metric": key, "diff": mean,
                         "ci_low": lo, "ci_high": hi, "p": pv})
        verdicts[name] = diff

    pd.DataFrame(rows).to_csv(ROOT / "results" / "forgetting_window.csv", index=False)

    print(f"\n{'=' * 80}\n  PHAN QUYET THEO TIEU CHI DA DANG KY\n{'=' * 80}")
    d = verdicts["B2-2016"]
    robust = d["forgetting"][1] > 0 and d["bwt"][1] > 0
    print(f"  DO BEN (B2-2016): {'H9 VAN DUNG voi cua so dai gap 4' if robust else 'H9 KHONG ben voi cua so dai hon'}")
    e = verdicts["B2-exp"]["forgetting"]
    if e[1] > 0:
        mech = "chinh viec FIT THEO LO gay quen (ke ca khi khong vut du lieu)"
    else:
        mech = "quen do CUA SO CUNG vut du lieu cu, khong phai do fit theo lo"
    print(f"  CO CHE (B2-exp): Forgetting CI95 [{e[1]:+.4f}, {e[2]:+.4f}] -> {mech}")
    print("\nWrote -> results/forgetting_window.csv")


if __name__ == "__main__":
    main()

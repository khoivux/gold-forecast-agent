"""The direction task, as a task of its own.

Not a regression whose sign is read off afterwards: a Bernoulli target with a
classification loss, a probability output, a proper scoring rule and its own
baseline. The factorisation is

    y = sign(y) * |y|

and this script owns the first factor. The second already has a task.

Almost nothing had to be built for this. The delay queue, the prequential
pass, the drift controller, the replay buffer, the promotion gate and the
regime matrix all work unchanged, because to them a forecast is a number and an
error is a difference. Two things are genuinely new: learners that emit a
probability (``learners/classify.py``) and metrics that can score one
(``metrics/direction.py``).

One detail does the most work here. The baseline is a *causal* base rate — the
share of up-moves seen strictly before each session — not the 55.2% computed
over the whole sample. Scoring against the full-sample figure would use 2026 to
judge a forecast made in 2009, and since that is the number everything is
measured relative to, it would quietly set the result.

    python experiments/run_direction.py
    python experiments/run_direction.py --horizon 21 --learner arf_class
"""

from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")

from continual.continual_learner import ContinualLearner      # noqa: E402
from continual.drift import build_controller                   # noqa: E402
from continual.replay import SegmentedReplayBuffer             # noqa: E402
from core.prequential import run_prequential                   # noqa: E402
from data_io.align import load                                 # noqa: E402
from features.online_features import (                         # noqa: E402
    VOLATILITY_FEATURES, OnlineFeatureBuilder, feature_names_for,
)
from learners.classify import (                                # noqa: E402
    CausalBaseRate, LogitCalibrator, build_class_schema, logistic_batch_fit,
    make_classifier, seed_logistic_weights,
)
from learners.periodic import PeriodicRetrainLearner           # noqa: E402
from learners.pool import WeightedPool                         # noqa: E402
from metrics import direction, inference                       # noqa: E402
from experiments.run_experiment import build_pretrain_matrix    # noqa: E402


def direction_target(horizon: int):
    """``1`` if the price is higher ``horizon`` sessions later, else ``0``.

    Flat sessions are labelled 0. They are rare at a five-session horizon and
    treating them as "not up" keeps the target strictly Bernoulli rather than
    introducing a third outcome that no classifier here can represent.
    """
    def target(frame: pd.DataFrame, emit_step: int, _mature_step: int) -> float:
        prices = frame["gold_price"].to_numpy(dtype=float)
        end = min(emit_step + horizon, len(prices) - 1)
        return 1.0 if prices[end] > prices[emit_step] else 0.0
    return target


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--horizon", type=int, default=5)
    parser.add_argument("--learner", default="logistic",
                        help="logistic | pa_classifier | arf_class | hat")
    parser.add_argument(
        "--features", choices=["core", "full", "vol", "vol_gvz", "m1", "core+m1"],
        default="core",
        help="m1 = chi lop thong tin moi tu data-pipeline; core+m1 = ca hai")
    parser.add_argument("--calibrate", action="store_true",
                        help="wrap every model in online Platt scaling")
    args = parser.parse_args()

    config = yaml.safe_load(
        (ROOT / "config/online_config.yaml").read_text(encoding="utf-8")
    )
    task_cfg = config.get("tasks", {}).get("direction", {})
    if task_cfg.get("params"):
        config["learner"] = dict(config["learner"])
        config["learner"]["params"] = dict(config["learner"]["params"])
        config["learner"]["params"][args.learner] = dict(task_cfg["params"])

    if args.features in ("vol", "vol_gvz"):
        names = feature_names_for(args.features, config)
    elif args.features == "core+m1":
        names = config["features"]["core_set"] + config["features"]["m1_set"]
    else:
        names = config["features"][f"{args.features}_set"]

    frame = load(ROOT / config["data"]["processed_file"])
    schema = build_class_schema(names)
    horizon = args.horizon
    target_fn = direction_target(horizon)
    eval_start = pd.Timestamp(config["split"]["eval_start"])
    pretrain_end = pd.Timestamp(config["split"]["pretrain_end"])

    print(f"Data   {frame.index[0].date()} -> {frame.index[-1].date()}  "
          f"{len(frame)} sessions")
    print(f"Task   direction, horizon {horizon}, learner {args.learner}, "
          f"{len(names)} features")

    learners = {
        # The honest null: "gold usually goes up", learned from the past only.
        "B1": CausalBaseRate(name="B1"),
        "B2": PeriodicRetrainLearner(
            "B2", model="logistic",
            window=config["configs"]["B2"]["window"],
            retrain_every=config["configs"]["B2"]["retrain_every"],
            epochs=config["configs"]["B2"]["epochs"],
        ),
        "M1a": make_classifier(args.learner, schema, config, "M1a"),
        "M1b": make_classifier(args.learner, schema, config, "M1b"),
        "M2": make_classifier(args.learner, schema, config, "M2"),
    }

    # M2: seed the online classifier from a batch logistic fit on the pretrain
    # window, which is the parameter-level offline/online link.
    builder = OnlineFeatureBuilder(names, vol_window=config["target"]["vol_window"])
    # Reused from the regression runner so the pretrain matrix is built by the
    # same streaming code the live pass uses - a second implementation here
    # would be a second chance to introduce look-ahead.
    pre_features, pre_labels = build_pretrain_matrix(
        frame, names, pretrain_end, horizon=horizon,
        vol_window=config["target"]["vol_window"],
        clip_sigma=config["features"]["winsorize_sigma"],
        scale_target=False,
        target_fn=target_fn,
    )
    seeded = False
    if len(pre_labels) > 50:
        coef, intercept = logistic_batch_fit(
            pre_features, np.asarray(pre_labels), np.ones(len(pre_labels))
        )
        seeded = seed_logistic_weights(learners["M2"], coef, intercept)
    print(f"  pretrain {len(pre_labels)} samples, up-share "
          f"{np.mean(pre_labels):.4f}, weights seeded: {seeded}")

    cl_cfg = config.get("continual", {})
    if cl_cfg.get("enabled"):
        learners["M3"] = ContinualLearner(
            factory=lambda nm: make_classifier(args.learner, schema, config, nm),
            seed_weights=seed_logistic_weights,
            buffer=SegmentedReplayBuffer(**cl_cfg.get("replay_buffer", {})),
            name="M3",
            recent_window=cl_cfg.get("recent_window", 500),
            replay_samples=cl_cfg.get("replay_samples", 200),
            delta=cl_cfg.get("delta", 0.02),
            epsilon=cl_cfg.get("epsilon", 0.05),
            shadow_bars=cl_cfg.get("shadow_bars", 20),
            # A Huber fit on a 0/1 label is a linear probability model; the
            # candidate gets a logistic fit instead.
            batch_fit=logistic_batch_fit,
        )

    pool_cfg = config.get("pool", {})
    if pool_cfg.get("enabled"):
        # Three genuinely different experts. The first version of this built the
        # dict from ("logistic", args.learner), which collapses to one key when
        # the two coincide - POOL then scored identically to M1a, which looked
        # like a bug in the pool and was a bug in this line.
        experts = {
            "base": CausalBaseRate(name="POOL:base"),
            "logistic": make_classifier("logistic", schema, config, "POOL:logistic"),
            "hat": make_classifier("hat", schema, config, "POOL:hat"),
        }
        learners["POOL"] = WeightedPool(
            experts, eta=pool_cfg.get("eta", 3.0), name="POOL"
        )

    if args.calibrate:
        # Platt scaling on top of every learner, including the baselines, so
        # the comparison stays like-for-like. B1 is a probability already and
        # the map should leave it alone, which is a useful check on the wrapper.
        for key in list(learners):
            learners[key] = LogitCalibrator(learners[key], name=key)
        print("  online Platt calibration on for every configuration")

    # On a 0/1 target the error is already in [-1, 1], so the detector's scale
    # is 1 by construction - no need to derive it from the pretrain spread the
    # way the regression tasks do.
    controllers = {
        name: build_controller(config, len(names), 1.0)
        for name in learners if name != "B1"
    }

    print("\nRunning prequential pass")
    result = run_prequential(
        frame=frame, learners=learners, feature_names=names, horizon=horizon,
        eval_start=eval_start,
        vol_window=config["target"]["vol_window"],
        clip_sigma=config["features"]["winsorize_sigma"],
        learn_from={n: frame.index[0] for n in learners},
        scale_target=False,          # a probability must not be rescaled
        target_fn=target_fn,
        builder=builder,
        drift_controllers=controllers,
    )
    predictions = result.predictions
    y = predictions["y_true"]
    print(f"  {len(predictions)} sessions  "
          f"{predictions.index[0].date()} -> {predictions.index[-1].date()}")
    print(f"  up-share in eval = {y.mean():.4f}  "
          f"(full-sample base rate; NOT the reference used below)")

    table = direction.summarise(predictions, config_names=result.config_names)

    print(f"\n{'=' * 104}")
    print("  TASK HUONG  --  bss = Brier skill score vs base rate NHAN QUA  "
          "(0 = khong ky nang)")
    print("=" * 104)
    print(table[["brier", "bss", "log_loss", "auc", "hit_pct", "pt_expected",
                 "pt_p"]].round(4).to_string())
    print("\n  Phan ra Brier (Murphy):  BS = reliability - resolution + uncertainty")
    print(table[["reliability", "resolution", "p_mean", "p_sd"]].round(5).to_string())
    print("  resolution = luong THONG TIN; bang 0 voi moi du bao hang so, du "
          "hieu chuan tot the nao")

    # Family-wise control over the whole set, on the Brier loss series.
    squared = pd.DataFrame(
        {n: (y - predictions[n]) ** 2 for n in result.config_names},
        index=predictions.index,
    )
    squared["y_true"] = 0.0
    rw = inference.romano_wolf_stepdown(
        squared, [c for c in result.config_names if c != "B1"], baseline="B1",
        block_length=config["metrics"]["bootstrap"]["block_length"],
        n_resamples=config["metrics"]["bootstrap"]["n_resamples"],
        seed=config["output"]["random_seed"],
    )
    print("\n  Romano-Wolf tren chuoi loss Brier (p_fwer la so phai doc):")
    print(rw.round(4).to_string() if not rw.empty else "  (none)")

    best = table["bss"].drop("B1", errors="ignore").idxmax()
    curve = direction.reliability_curve(
        y.to_numpy(dtype=float), predictions[best].to_numpy(dtype=float)
    )
    print(f"\n  Duong hieu chuan -- {best}  (gap = thuc te - du bao)")
    print(curve.round(4).to_string(index=False) if not curve.empty else "  (flat)")

    suffix = "_cal" if args.calibrate else ""
    tag = args.features.replace("+", "")
    out = ROOT / "results" / f"direction_h{horizon}_{tag}{suffix}"
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "table1_direction.csv")
    rw.to_csv(out / "table6_romano_wolf.csv")
    curve.to_csv(out / "reliability.csv", index=False)
    predictions.to_csv(out / "predictions.csv")
    if not result.drift_events.empty:
        result.drift_events.to_csv(out / "drift_events.csv", index=False)
        drifts = result.drift_events[result.drift_events["level"] == "drift"]
        print(f"\n  DRIFT: {len(drifts)} confirmed")
        if not drifts.empty:
            print(drifts.to_string(index=False))

    # --calibrate wraps every learner, so unwrap before asking for the report.
    m3 = learners.get("M3")
    m3 = getattr(m3, "inner", m3)
    if m3 is not None and hasattr(m3, "report"):
        print(f"\n  M3: {m3.report()}")
        promotions = m3.promotions_frame()
        if not promotions.empty:
            print(promotions.round(4).to_string(index=False))

    print(f"\nWrote -> {out.relative_to(ROOT)}/")


if __name__ == "__main__":
    main()

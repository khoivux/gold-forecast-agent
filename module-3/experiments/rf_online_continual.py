"""Round 31: a random forest as the online and the continual learner.

The project's chosen models are linear (PassiveAggressive for the return,
HAR + GVZ by recursive least squares for volatility). This round puts the
Adaptive Random Forest regressor (ARF-Reg, Gomes et al. 2018) in both roles,
with everything else held fixed - causal standardisation, the drift controller,
the task's shrinkage calibration, the evaluation window:

Both follow M2's design: pretrain on 2003-2008, then online from 2009. A forest
has no weight vector to seed, so it is pretrained the standard way for Hoeffding
trees - one pass over M2's pretrain matrix (same causal standardisation, same
label) in time order. Several passes would repeat samples and break the
independence the Hoeffding bound already over-trusts. From 2009 the forest
learns online and the drift controller and the calibration start, as for M2.
(The first run of this round let both arms learn and detect drift from 2003;
the user pointed out that is not M2's design. Both runs are in the log.)

    RF-OL  pretrained ARF learning online from 2009. Drift adaptation is ARF's
           own: every tree carries ADWIN warning/drift detectors and a
           background tree that replaces it when its error drifts.
    RF-CL  the project's continual learner (M3) with ARF inside, pretrained
           through the same learner so 2003-2008 is segment 0 of its replay
           buffer (the memory of the oldest regime). From 2009 a confirmed
           drift builds a fresh ARF streamed over replay samples (older regimes
           first) and then the 500 most recent samples, runs it in shadow for 20
           sessions, and promotes it only if it beats the champion by 2% on new
           data without losing more than 5% on the exam sets of past regimes.

ARF hyper-parameters are the ones already in the config (10 trees, grace 400,
split confidence 0.001), not tuned here. Seed 1 is the primary run; seeds 2 and
3 show how much of a difference is the forest's randomness. Rules:
results/preregistration.log, round 31.

    python experiments/rf_online_continual.py
"""

from __future__ import annotations

import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")

from continual.continual_learner import ContinualLearner           # noqa: E402
from continual.replay import SegmentedReplayBuffer                 # noqa: E402
from core.prequential import run_prequential                       # noqa: E402
from core.pretrain import build_pretrain_matrix                    # noqa: E402
from data_io.align import load                                     # noqa: E402
from experiments.fix_scaling import compare                        # noqa: E402
from experiments.regime_library import task_setup                  # noqa: E402
from experiments.run_experiment import build_learners              # noqa: E402
from features.online_features import OnlineFeatureBuilder          # noqa: E402
from learners.base import CausalMeanForecast                       # noqa: E402
from learners.calibration import ShrinkageCalibrator               # noqa: E402
from learners.online import build_schema, make_learner, seed_linear_weights  # noqa: E402

# Same information as HAR + GVZ (daily, weekly, monthly volatility; implied
# against realised; change in implied). Trees are invariant to monotone
# transforms of a single input, so |r| and ln|r| are the same feature to them.
HAR_GVZ = ["abs_ret_1", "log_vol_5", "log_vol_20", "gvzr_level", "gvzd_level"]
SEEDS = (1, 2, 3)


def load_config() -> dict:
    return yaml.safe_load((ROOT / "config/online_config.yaml").read_text(encoding="utf-8"))


def horizon_for(task: str, cfg: dict) -> int:
    return (cfg["target"]["aux_task"]["window"] if task == "volatility"
            else cfg["tasks"][task].get("horizon") or cfg["target"]["horizon"])


def run_rf(task: str, names: list[str], seed: int, frame: pd.DataFrame | None = None,
           split: dict | None = None) -> tuple[pd.DataFrame, dict]:
    """B1, B0, RF-OL and RF-CL in one prequential pass (on ``frame``, default: the processed file).

    ``split`` overrides ``config["split"]`` (round 33: pretrain to 2017, online from 2018).
    """
    config = load_config()
    config["split"].update(split or {})
    config["features"]["round31_set"] = list(names)
    tcfg = config["tasks"][task]
    tcfg["features"] = "round31"
    tcfg["learner"] = "arf_reg"
    tcfg["params"] = {**config["learner"]["params"]["arf_reg"], "random_seed": seed}
    cfg, names, kind, target_fn, scale, calibrate = task_setup(task, config)
    horizon = horizon_for(task, cfg)
    if frame is None:
        frame = load(ROOT / cfg["data"]["processed_file"])

    args = SimpleNamespace(learner=kind, task=task, features="")
    built, learn_from, controllers = build_learners(cfg, frame, names, args, target_fn, scale, horizon)
    schema = build_schema(names)

    def streamed(name, features, labels, _weights):
        # ARF has no per-sample weight in this wrapper, so the replay's age
        # weights are dropped (stated in the pre-registration).
        model = make_learner(kind, schema, cfg, name)
        for x, y in zip(features, labels):
            model.learn(x, y)
        return model

    cl_cfg = cfg["continual"]
    rf_cl = ContinualLearner(
        factory=lambda nm: make_learner(kind, schema, cfg, nm),
        seed_weights=seed_linear_weights,
        buffer=SegmentedReplayBuffer(**cl_cfg.get("replay_buffer", {})),
        name="RF-CL",
        recent_window=cl_cfg.get("recent_window", 500),
        replay_samples=cl_cfg.get("replay_samples", 200),
        delta=cl_cfg.get("delta", 0.02),
        epsilon=cl_cfg.get("epsilon", 0.05),
        shadow_bars=cl_cfg.get("shadow_bars", 20),
        huber_delta=cfg["learner"]["huber_delta"],
        candidate_builder=streamed,
    )
    cl_outer = rf_cl
    if calibrate:   # same wrapper as the task's M2, so only the learner differs
        alpha = cfg["tasks"][task].get("calibration_alpha", cfg["metrics"]["fading_alpha"])
        cl_outer = ShrinkageCalibrator(rf_cl, alpha=alpha, name="RF-CL")

    # Pretrain 2003-2008, as M2: one ordered pass over M2's pretrain matrix. The
    # calibration wrapper is left untouched, as M2's is, and starts in 2009.
    x_pre, y_pre = build_pretrain_matrix(
        frame, names, pd.Timestamp(cfg["split"]["pretrain_end"]), horizon=horizon,
        vol_window=cfg["target"]["vol_window"], clip_sigma=cfg["features"]["winsorize_sigma"],
        scale_target=scale, target_fn=target_fn)
    rf_ol = built["M2"]
    rf_ol_inner = getattr(rf_ol, "inner", rf_ol)
    for x, y in zip(x_pre, y_pre):
        rf_ol_inner.learn(x, y)
        rf_cl.learn(x, y)

    learners = {"B1": built["B1"], "B0": CausalMeanForecast("B0"),
                "RF-OL": rf_ol, "RF-CL": cl_outer}
    start = frame.index[0]
    online_from = pd.Timestamp(cfg["split"]["eval_start"])
    result = run_prequential(
        frame=frame, learners=learners, feature_names=names, horizon=horizon,
        eval_start=pd.Timestamp(cfg["split"]["eval_start"]),
        vol_window=cfg["target"]["vol_window"], clip_sigma=cfg["features"]["winsorize_sigma"],
        learn_from={"B1": learn_from["B1"], "B0": start, "RF-OL": online_from, "RF-CL": online_from},
        scale_target=scale, target_fn=target_fn,
        builder=OnlineFeatureBuilder(names, vol_window=cfg["target"]["vol_window"]),
        drift_controllers={"RF-OL": controllers["M2"], "RF-CL": controllers["M3"]},
    )
    events = result.drift_events
    drifts = (events[(events["level"] == "drift")].groupby("config").size().to_dict()
              if len(events) else {})
    stats = {**rf_cl.report(), "pretrain_samples": len(y_pre),
             "drift_RF-OL": int(drifts.get("RF-OL", 0)), "drift_RF-CL": int(drifts.get("RF-CL", 0)),
             "first_drift": (str(events.loc[events["level"] == "drift", "timestamp"].min().date())
                             if len(events) and (events["level"] == "drift").any() else "")}
    return result.predictions, stats


def chosen_model(task: str) -> pd.Series:
    """The project's current model for the task, on the same frame and window."""
    from experiments.final_metrics import run
    config = load_config()
    frame = load(ROOT / config["data"]["processed_file"])
    pred, _, cfg = run(task, config, frame)
    if task == "volatility" and cfg["tasks"]["volatility"].get("chosen_model") == "har_iv_online":
        from experiments.gvz_volatility import add_gvz
        from learners.har_online import run_har_iv
        g = add_gvz(frame)
        online = run_har_iv(g["gold_price"].to_numpy(), g["gvz_raw"].to_numpy(),
                            g["gvz_raw"].shift(5).to_numpy())
        return pd.Series(online[frame.index.get_indexer(pred.index)], index=pred.index, name="HG")
    return pred["M2"].rename("M2")


def table(task: str, pred: pd.DataFrame, chosen: str, lag: int, pct: bool) -> pd.DataFrame:
    y = pred["y_true"].to_numpy()
    sst = float(((y - y.mean()) ** 2).sum())
    scale = 100.0 if pct else 1.0
    rows = []
    for arm in [c for c in pred.columns if c != "y_true"]:
        f = pred[arm].to_numpy()
        e = y - f
        row = {"task": task, "arm": arm, "MAE": scale * np.mean(np.abs(e)),
               "RMSE": scale * np.sqrt(np.mean(e ** 2)), "R2": 1 - float(e @ e) / sst}
        if pct:
            row["DA %"] = 100 * np.mean((f > 0) == (y > 0))
        for ref in ("B1", "B0", chosen):
            if arm == ref:
                continue
            c = compare(y, f, pred[ref].to_numpy(), lag)
            row[f"MAE x {ref}"] = 1 - c["mae_gain"]
            row[f"p MAE vs {ref}"] = c["p_mae"]
        rows.append(row)
    return pd.DataFrame(rows).set_index("arm")


def main() -> None:
    config = load_config()
    jobs = {("return", "core", s): ("return", list(config["features"]["core_set"]), s) for s in SEEDS}
    jobs.update({("volatility", "har_gvz", s): ("volatility", HAR_GVZ, s) for s in SEEDS})
    jobs[("volatility", "vol_gvz31", 1)] = ("volatility", None, 1)

    with ProcessPoolExecutor(max_workers=4) as pool:
        chosen_f = {t: pool.submit(chosen_model, t) for t in ("return", "volatility")}
        futures = {}
        for key, (task, names, seed) in jobs.items():
            if names is None:     # M2's own 31 volatility inputs
                from features.online_features import feature_names_for
                names = feature_names_for("vol_gvz", config)
            futures[key] = pool.submit(run_rf, task, names, seed)
        runs = {k: f.result() for k, f in futures.items()}
        chosen = {t: f.result() for t, f in chosen_f.items()}

    out_rows, stat_rows = [], []
    for task, pct, inputs in (("return", True, "core"), ("volatility", False, "har_gvz")):
        lag = max(config["metrics"]["diebold_mariano"]["newey_west_lag"], horizon_for(task, config))
        base, _ = runs[(task, inputs, 1)]
        c = chosen[task]
        pred = base.drop(columns=["price"], errors="ignore").join(c, how="inner").dropna()
        extra = []
        if task == "volatility":
            p31, _ = runs[("volatility", "vol_gvz31", 1)]
            pred = pred.join(p31[["RF-OL", "RF-CL"]].add_suffix(" (31 feat)"), how="inner")
        for s in SEEDS[1:]:
            ps, _ = runs[(task, inputs, s)]
            assert np.allclose(ps["y_true"].reindex(pred.index), pred["y_true"])
            pred = pred.join(ps[["RF-OL", "RF-CL"]].add_suffix(f" seed{s}"), how="inner")
            extra.append(s)
        t = table(task, pred, c.name, lag, pct)
        label = "Log return 1 ngay (%)" if pct else "Bien dong h=5 (log ty so)"
        print(f"\n{'=' * 100}\n  {label}: {len(pred)} phien {pred.index[0].date()} -> {pred.index[-1].date()}"
              f" | mo hinh chot = {c.name}\n{'=' * 100}")
        cols = [k for k in t.columns if k != "task"]
        print(t[cols].round(4).to_string())
        out_rows.append(t)
        for key, (_, st) in runs.items():
            if key[0] == task:
                stat_rows.append({"task": task, "inputs": key[1], "seed": key[2], **st})
        rf_ol, rf_cl = pred["RF-OL"].to_numpy(), pred["RF-CL"].to_numpy()
        cc = compare(pred["y_true"].to_numpy(), rf_cl, rf_ol, lag)
        print(f"  RF-CL vs RF-OL: MAE {100 * cc['mae_gain']:+.2f}% (p={cc['p_mae']:.3f}) | "
              f"MSE {100 * cc['mse_gain']:+.2f}% (p={cc['p_mse']:.3f})")

    stats = pd.DataFrame(stat_rows)
    print("\nDrift va continual learning (RF-CL):")
    print(stats.to_string(index=False))
    pd.concat(out_rows).to_csv(ROOT / "results" / "rf_online_continual.csv")
    stats.to_csv(ROOT / "results" / "rf_online_continual_cl.csv", index=False)
    print("\nWrote -> results/rf_online_continual.csv, results/rf_online_continual_cl.csv")


if __name__ == "__main__":
    main()

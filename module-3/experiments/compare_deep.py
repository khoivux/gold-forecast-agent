"""Do recurrent models help? Measured, not asserted.

The spec rejects LSTM on samples-per-parameter. This runs small recurrent
models anyway, against the linear learner currently in use, on the pretrain
window only. Parameter counts are printed so the counting argument can be
checked against the result rather than replacing it.

    python experiments/compare_deep.py
    python experiments/compare_deep.py volatility
"""
from __future__ import annotations
import sys, time, warnings
from pathlib import Path
import numpy as np, pandas as pd, yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT)); warnings.filterwarnings("ignore")

from core.prequential import run_prequential
from data_io.align import load
from features.online_features import OnlineFeatureBuilder, VOLATILITY_FEATURES
from learners.base import ZeroForecast
from learners.calibration import ShrinkageCalibrator
from learners.online import build_schema, make_learner
from learners.torch_online import OnlineTorchLearner
from metrics import accuracy

SCORE_FROM = "2005-01-01"

def main() -> None:
    task = sys.argv[1] if len(sys.argv) > 1 else "return"
    cfg = yaml.safe_load((ROOT / "config/online_config.yaml").read_text(encoding="utf-8"))
    tc = cfg.get("tasks", {}).get(task, {})
    kind = tc.get("learner", cfg["learner"]["default"])
    cfg["learner"] = dict(cfg["learner"]); cfg["learner"]["params"] = dict(cfg["learner"]["params"])
    if tc.get("params"): cfg["learner"]["params"][kind] = dict(tc["params"])

    names = (cfg["features"]["full_set"] + list(VOLATILITY_FEATURES)
             if tc.get("features") == "vol"
             else cfg["features"][f"{tc.get('features','core')}_set"])
    target_fn, scale_target = None, True
    horizon = cfg["target"]["horizon"]
    if task == "volatility":
        from experiments.run_experiment import volatility_target
        horizon = cfg["target"]["aux_task"]["window"]
        target_fn = volatility_target(horizon); scale_target = False
    calibrate = bool(tc.get("calibrate", False))

    frame = load(ROOT / cfg["data"]["processed_file"])
    frame = frame.loc[frame.index <= pd.Timestamp(cfg["split"]["pretrain_end"])]
    n = len(names)

    def linear():
        return make_learner(kind, build_schema(names), cfg, "c")

    builds = [(f"{kind} (tuyen tinh)", linear, n + 1)]
    for arch in ("mlp", "gru", "lstm"):
        for hidden in (4, 8, 16):
            probe = OnlineTorchLearner(n, arch, hidden)
            builds.append((f"{arch}-{hidden}",
                           lambda a=arch, h=hidden: OnlineTorchLearner(n, a, h, lr=1e-3),
                           probe.n_parameters))
    # give the recurrent models a real gradient horizon too
    for tb in (5, 20):
        probe = OnlineTorchLearner(n, "gru", 8, tbptt=tb)
        builds.append((f"gru-8 tbptt={tb}",
                       lambda t=tb: OnlineTorchLearner(n, "gru", 8, lr=1e-3, tbptt=t),
                       probe.n_parameters))

    print(f"Task {task}, {n} features, calibration {calibrate}")
    print(f"Window {frame.index[0].date()} -> {frame.index[-1].date()}, scored from {SCORE_FROM}\n")

    rows = []
    for label, factory, n_params in builds:
        learner = factory()
        if calibrate:
            learner = ShrinkageCalibrator(learner, alpha=cfg["metrics"]["fading_alpha"])
        t0 = time.perf_counter()
        try:
            r = run_prequential(
                frame=frame, learners={"B1": ZeroForecast("B1"), "cand": learner},
                feature_names=names, horizon=horizon,
                eval_start=pd.Timestamp(SCORE_FROM),
                vol_window=cfg["target"]["vol_window"],
                clip_sigma=cfg["features"]["winsorize_sigma"],
                scale_target=scale_target, target_fn=target_fn,
                builder=OnlineFeatureBuilder(names, vol_window=cfg["target"]["vol_window"]))
        except Exception as e:
            print(f"  {label:20} FAILED {type(e).__name__}: {str(e)[:60]}"); continue
        secs = time.perf_counter() - t0
        rel = accuracy.rel_mae(r.errors("cand"), r.errors("B1"))
        n_scored = len(r.predictions)
        rows.append({"model": label, "n_params": n_params,
                     "samples_per_param": round(n_scored / n_params, 1),
                     "rel_mae": rel,
                     "direction_pct": accuracy.direction_accuracy(
                         r.predictions["y_true"], r.predictions["cand"]),
                     "seconds": round(secs, 1)})
        print(f"  {label:20} {n_params:>6} tham so  {rows[-1]['samples_per_param']:>7.1f} mau/ts  "
              f"RelMAE {rel:.4f}  {secs:5.1f}s")

    table = pd.DataFrame(rows).sort_values("rel_mae")
    print("\n" + "=" * 86); print(table.round(4).to_string(index=False))
    out = ROOT / "results" / f"compare_deep_{task}.csv"
    table.to_csv(out, index=False); print(f"\nWrote -> {out.relative_to(ROOT)}")

if __name__ == "__main__":
    main()

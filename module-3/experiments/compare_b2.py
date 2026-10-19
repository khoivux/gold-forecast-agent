"""Give the periodic-retrain opponent a fair fight.

B2 has so far been a Huber linear regression refit every quarter. That is the
pre-registered specification, but it is also the weakest reasonable choice, and
a claim that "online beats periodic retraining" is only worth making against an
opponent that was given a real chance.

Two dimensions are varied: the batch learner (Huber, Ridge, LightGBM, XGBoost)
and the rolling window (2 or 8 years). The 8-year window matters because the
earlier sweep showed it alone was enough to overturn the H2 conclusion on the
volatility task.

Scored on the full evaluation period against the same B1, so these numbers
drop straight into the report's main table.

    python experiments/compare_b2.py
    python experiments/compare_b2.py volatility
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
from learners.periodic import PeriodicRetrainLearner
from metrics import accuracy, inference

GRID = [(m, w) for m in ("huber", "ridge", "lightgbm", "xgboost") for w in (504, 2016)]

def main() -> None:
    task = sys.argv[1] if len(sys.argv) > 1 else "return"
    cfg = yaml.safe_load((ROOT / "config/online_config.yaml").read_text(encoding="utf-8"))
    tc = cfg.get("tasks", {}).get(task, {})
    names = (cfg["features"]["full_set"] + list(VOLATILITY_FEATURES)
             if tc.get("features") == "vol"
             else cfg["features"][f"{tc.get('features','core')}_set"])
    target_fn, scale_target, horizon = None, True, cfg["target"]["horizon"]
    if task == "volatility":
        from experiments.run_experiment import volatility_target
        horizon = cfg["target"]["aux_task"]["window"]
        target_fn = volatility_target(horizon); scale_target = False

    frame = load(ROOT / cfg["data"]["processed_file"])
    online = pd.read_csv(
        ROOT / f"results/{'return_h1_core' if task=='return' else 'volatility_h5_vol'}/predictions.csv",
        index_col=0, parse_dates=True)

    print(f"Task {task}, {len(names)} feature, doan danh gia "
          f"{online.index[0].date()} -> {online.index[-1].date()}\n")
    rows = []
    for model, window in GRID:
        b2 = PeriodicRetrainLearner("B2", window=window,
                                    retrain_every=cfg["configs"]["B2"]["retrain_every"],
                                    epochs=cfg["configs"]["B2"]["epochs"],
                                    huber_delta=cfg["learner"]["huber_delta"], model=model)
        t0 = time.perf_counter()
        r = run_prequential(frame=frame, learners={"B1": ZeroForecast("B1"), "B2": b2},
            feature_names=names, horizon=horizon,
            eval_start=pd.Timestamp(cfg["split"]["eval_start"]),
            vol_window=cfg["target"]["vol_window"],
            clip_sigma=cfg["features"]["winsorize_sigma"],
            learn_from={"B1": frame.index[0], "B2": frame.index[0]},
            scale_target=scale_target, target_fn=target_fn,
            builder=OnlineFeatureBuilder(names, vol_window=cfg["target"]["vol_window"]))
        secs = time.perf_counter() - t0
        rel = accuracy.rel_mae(r.errors("B2"), r.errors("B1"))
        lo, hi = inference.moving_block_bootstrap_ci(r.errors("B2"), r.errors("B1"), 20, 2000)
        rows.append({"model": model, "window": window, "nam": round(window/252,1),
                     "rel_mae": rel, "ci_low": lo, "ci_high": hi,
                     "retrains": b2.n_retrains,
                     "cham_mau": r.samples_touched["B2"],
                     "ms_max": round(max(r.update_ms["B2"]), 1) if r.update_ms["B2"] else 0,
                     "giay": round(secs, 1)})
        print(f"  B2 {model:9} window {window:>4} ({window/252:.0f} nam)  "
              f"RelMAE {rel:.4f} [{lo:.4f}, {hi:.4f}]  {secs:5.0f}s")

    # doi chieu voi model online tot nhat
    base = online["y_true"] - online["B1"]
    for nm in ("M1a", "M2"):
        e = online["y_true"] - online[nm]
        rows.append({"model": f"{nm} (online)", "window": 0, "nam": 0,
                     "rel_mae": accuracy.rel_mae(e, base),
                     "ci_low": np.nan, "ci_high": np.nan, "retrains": 0,
                     "cham_mau": 0, "ms_max": 0, "giay": 0})

    t = pd.DataFrame(rows).sort_values("rel_mae")
    print("\n" + "="*96); print(t.round(4).to_string(index=False))
    out = ROOT / "results" / f"compare_b2_{task}.csv"
    t.to_csv(out, index=False); print(f"\nWrote -> {out.relative_to(ROOT)}")

if __name__ == "__main__":
    main()

"""Round 22: repair the feature scaling that round 21 exposed.

Round 21's post-hoc check found that the causal standardiser — running
statistics that never stop updating — cost the online learner about 6% against
HAR on 5-minute realized volatility, while recursive least squares on fixed
scaling matched HAR exactly. Two candidates were fixed before running
(results/preregistration.log):

    A  the current M2 recipe with the standardiser frozen from 2009-01-01;
    B  RLS (forgetting 1.0, i.e. online expanding OLS) on the same frozen
       scaling, seeded by OLS on the pretrain window, no calibration.

Primary test: the project's own volatility task, 2009-2026, each candidate
against the current M2 on MAE (Diebold-Mariano, HAC lag 5, Holm over the two),
with MSE required not to be significantly worse. If both qualify, A is chosen
because it changes less — a rule fixed in advance, not a score comparison.

Secondary, reported only: the same two candidates on Risk Lab RV against HAR
(round 21's data), and candidate A on the return task.

    python experiments/fix_scaling.py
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

import experiments.literature_rv as L                              # noqa: E402
import experiments.literature_rv_diagnose as D                     # noqa: E402
from core.prequential import run_prequential                       # noqa: E402
from core.pretrain import build_pretrain_matrix                    # noqa: E402
from data_io.align import load                                     # noqa: E402
from experiments.regime_library import task_setup                  # noqa: E402
from experiments.run_experiment import build_learners              # noqa: E402
from features.online_features import OnlineFeatureBuilder          # noqa: E402
from learners.base import CausalMeanForecast                       # noqa: E402
from learners.online import RLSLearner                             # noqa: E402

FREEZE = pd.Timestamp("2009-01-01")


def run_task(task, config, frame, freeze):
    """B1, B0, M2 (and RLS when frozen, volatility only) in one prequential pass."""
    cfg, names, kind, target_fn, scale, _ = task_setup(task, config)
    horizon = (cfg["target"]["aux_task"]["window"] if task == "volatility"
               else cfg["tasks"][task].get("horizon") or cfg["target"]["horizon"])
    args = SimpleNamespace(learner=kind, task=task, features="")
    built, learn_from, controllers = build_learners(cfg, frame, names, args, target_fn, scale, horizon)
    learners = {"B1": built["B1"], "B0": CausalMeanForecast("B0"), "M2": built["M2"]}
    lf = {"B1": learn_from["B1"], "B0": frame.index[0], "M2": learn_from["M2"]}
    if freeze is not None and task == "volatility":
        x, y = build_pretrain_matrix(
            frame, names, pd.Timestamp(cfg["split"]["pretrain_end"]), horizon=horizon,
            vol_window=cfg["target"]["vol_window"], clip_sigma=cfg["features"]["winsorize_sigma"],
            scale_target=scale, target_fn=target_fn)
        rls = RLSLearner("RLS", len(names))
        rls.seed_batch(x, y)
        learners["RLS"], lf["RLS"] = rls, learn_from["M2"]
    result = run_prequential(
        frame=frame, learners=learners, feature_names=names, horizon=horizon,
        eval_start=pd.Timestamp(cfg["split"]["eval_start"]),
        vol_window=cfg["target"]["vol_window"], clip_sigma=cfg["features"]["winsorize_sigma"],
        learn_from=lf, scale_target=scale, target_fn=target_fn,
        builder=OnlineFeatureBuilder(names, vol_window=cfg["target"]["vol_window"]),
        drift_controllers={k: v for k, v in controllers.items() if k == "M2"},
        freeze_scaling_after=freeze,
    )
    return result.predictions, max(cfg["metrics"]["diebold_mariano"]["newey_west_lag"], horizon)


def holm(pvals):
    order = np.argsort(pvals)
    adj, running = np.empty(len(pvals)), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(pvals) - rank) * pvals[i]))
        adj[i] = running
    return adj


def compare(y, f_new, f_old, lag):
    e_new, e_old = y - f_new, y - f_old
    return {"mae_gain": 1 - np.mean(np.abs(e_new)) / np.mean(np.abs(e_old)),
            "p_mae": L.hac_dm(np.abs(e_new), np.abs(e_old), lag),
            "mse_gain": 1 - np.mean(e_new ** 2) / np.mean(e_old ** 2),
            "p_mse": L.hac_dm(e_new ** 2, e_old ** 2, lag)}


def main() -> None:
    config = yaml.safe_load((ROOT / "config/online_config.yaml").read_text(encoding="utf-8"))
    frame = load(ROOT / config["data"]["processed_file"])
    rows = []

    # --- primary: the project's volatility task ------------------------------
    cur, lag = run_task("volatility", config, frame, None)
    new, _ = run_task("volatility", config, frame, FREEZE)
    assert cur.index.equals(new.index) and np.allclose(cur["y_true"], new["y_true"])
    y = cur["y_true"].to_numpy()
    b1 = np.mean(np.abs(y - cur["B1"].to_numpy()))
    arms = {"M2 hien tai": cur["M2"], "A: M2 + chuan hoa dong bang": new["M2"],
            "B: RLS + chuan hoa dong bang": new["RLS"]}
    print(f"\nBien dong h=5, {len(y)} phien {cur.index[0].date()} -> {cur.index[-1].date()}")
    for name, f in arms.items():
        e = y - f.to_numpy()
        print(f"  {name:<30} MAE {np.mean(np.abs(e)):.4f} ({np.mean(np.abs(e)) / b1:.4f} x B1)  "
              f"RMSE {np.sqrt(np.mean(e ** 2)):.4f}")
    tests = {k: compare(y, arms[k].to_numpy(), cur["M2"].to_numpy(), lag)
             for k in ("A: M2 + chuan hoa dong bang", "B: RLS + chuan hoa dong bang")}
    adj = holm(np.array([t["p_mae"] for t in tests.values()]))
    qualified = []
    for (name, t), p_adj in zip(tests.items(), adj):
        ok = t["mae_gain"] > 0 and p_adj < 0.05 and not (t["mse_gain"] < 0 and t["p_mse"] < 0.05)
        if ok:
            qualified.append(name)
        print(f"  {name:<30} vs M2 hien tai: MAE {100 * t['mae_gain']:+.2f}% p={t['p_mae']:.4f} "
              f"(Holm {p_adj:.4f}), MSE {100 * t['mse_gain']:+.2f}% p={t['p_mse']:.4f} -> "
              f"{'DAT' if ok else 'khong dat'}")
        rows.append({"test": "volatility", "arm": name, **t, "p_mae_holm": p_adj, "qualified": ok})
    decision = ("A" if any(q.startswith("A") for q in qualified) else
                "B" if qualified else "giu nguyen")
    print(f"  => QUYET DINH (theo dang ky): {decision}")

    # --- secondary 1: Risk Lab RV against HAR ---------------------------------
    t = L.load_table()
    print("\nPhu 1 -- RV 5 phut Risk Lab, MSE log so voi HAR:")
    for h in L.HORIZONS:
        yy = L.targets(t, h)
        mask = (t.index >= L.EVAL_START) & np.isfinite(yy)
        har = L.ols_expanding(np.hstack([np.ones((len(t), 1)), t[L.HAR].to_numpy()]), yy, h, mask)
        for label, lrn in (("A: M2 + dong bang", "M2"), ("B: RLS + dong bang", "RLS")):
            f = D.run(t, yy, h, mask, "frozen", lrn, config)
            ok = mask & np.isfinite(har) & np.isfinite(f)
            loss, base = (yy[ok] - f[ok]) ** 2, (yy[ok] - har[ok]) ** 2
            gain, p = 1 - loss.mean() / base.mean(), L.hac_dm(loss, base, max(5, h))
            print(f"  h={h:<2} {label:<20} {100 * gain:+6.2f}%  p={p:.4f}")
            rows.append({"test": f"risklab_h{h}", "arm": label, "mse_gain": gain, "p_mse": p})

    # --- secondary 2: return task, candidate A only ---------------------------
    cur_r, lag_r = run_task("return", config, frame, None)
    new_r, _ = run_task("return", config, frame, FREEZE)
    yr = cur_r["y_true"].to_numpy()
    t2 = compare(yr, new_r["M2"].to_numpy(), cur_r["M2"].to_numpy(), lag_r)
    b0 = np.mean(np.abs(yr - cur_r["B0"].to_numpy()))
    print(f"\nPhu 2 -- return h=1: A vs M2 hien tai MAE {100 * t2['mae_gain']:+.3f}% "
          f"p={t2['p_mae']:.4f}; MAE/B0: hien tai "
          f"{np.mean(np.abs(yr - cur_r['M2'].to_numpy())) / b0:.4f}, A "
          f"{np.mean(np.abs(yr - new_r['M2'].to_numpy())) / b0:.4f}")
    rows.append({"test": "return_h1", "arm": "A: M2 + chuan hoa dong bang", **t2})

    pd.DataFrame(rows).to_csv(ROOT / "results" / "fix_scaling.csv", index=False)
    print("\nWrote -> results/fix_scaling.csv")


if __name__ == "__main__":
    main()

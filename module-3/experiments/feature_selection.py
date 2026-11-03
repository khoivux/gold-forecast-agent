"""Round 38: from the spec's 21 inputs to a small set, by backward elimination on MAE, MSE and DA.

The 8 core inputs were never selected by ablation: they are the compact set the
spec fixed for round 1, and compare_features.py only compared whole designs
(8 / 21 / 77 / flattened windows) by RelMAE. This script does the selection
properly, with the metrics the user asked for:

1. Selection, on the pretrain window only (as compare_features.py): a
   PassiveAggressive learner with the return task's parameters learns online
   from 2003 and is scored on 2005-2008. Starting from all 21 inputs, each step
   removes the input whose removal gives the best criterion, down to a single
   input, so the whole path is recorded. Three separate criteria - MAE, MSE
   (RMSE ranks identically) and DA. Each criterion's chosen set is the point of
   its path with the best value (ties -> fewer inputs).
2. One test on 2009 -> end with the full M2 protocol (Huber seed on 2003-2008,
   online, drift controller): the current core 8, the full 21 and the three
   chosen sets, against B0 and B1.

Rules: results/preregistration.log, round 38.

    python experiments/feature_selection.py
"""

from __future__ import annotations

import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")

from experiments.fix_scaling import compare, run_task              # noqa: E402

SCORE_FROM = pd.Timestamp("2005-01-01")
CRITERIA = {"MAE": ("MAE %", min), "MSE": ("MSE %^2", min), "DA": ("DA %", max)}
_FRAME = None


def metrics(y: np.ndarray, f: np.ndarray) -> dict:
    e = y - f
    return {"MAE %": 100 * np.mean(np.abs(e)), "MSE %^2": 1e4 * np.mean(e ** 2),
            "RMSE %": 100 * np.sqrt(np.mean(e ** 2)), "DA %": 100 * np.mean((f > 0) == (y > 0))}


def validation_score(names: tuple[str, ...]) -> dict:
    """Online PA on the pretrain window, scored 2005-2008 (no evaluation-period data)."""
    global _FRAME
    from core.prequential import run_prequential
    from data_io.align import load
    from experiments.regime_library import task_setup
    from features.online_features import OnlineFeatureBuilder
    from learners.base import ZeroForecast
    from learners.online import build_schema, make_learner
    config = yaml.safe_load((ROOT / "config/online_config.yaml").read_text(encoding="utf-8"))
    cfg, _, kind, *_ = task_setup("return", config)
    if _FRAME is None:
        frame = load(ROOT / config["data"]["processed_file"])
        _FRAME = frame[frame.index <= pd.Timestamp(config["split"]["pretrain_end"])]
    names = list(names)
    res = run_prequential(
        frame=_FRAME, learners={"B1": ZeroForecast("B1"), "cand": make_learner(kind, build_schema(names), cfg, "cand")},
        feature_names=names, horizon=1, eval_start=SCORE_FROM, vol_window=cfg["target"]["vol_window"],
        clip_sigma=cfg["features"]["winsorize_sigma"], scale_target=True,
        builder=OnlineFeatureBuilder(names, vol_window=cfg["target"]["vol_window"]))
    p = res.predictions
    return metrics(p["y_true"].to_numpy(), p["cand"].to_numpy())


def backward_path(pool: ProcessPoolExecutor, start: list[str], criterion: str) -> pd.DataFrame:
    column, better = CRITERIA[criterion]
    current = list(start)
    steps = [{"so feature": len(current), "bo": "", "feature con lai": ", ".join(current),
              **pool.submit(validation_score, tuple(current)).result()}]
    while len(current) > 1:
        trials = {n: pool.submit(validation_score, tuple(m for m in current if m != n)) for n in current}
        scores = {n: f.result() for n, f in trials.items()}
        drop = better(scores, key=lambda n: scores[n][column])
        current.remove(drop)
        steps.append({"so feature": len(current), "bo": drop, "feature con lai": ", ".join(current), **scores[drop]})
        print(f"  [{criterion}] {len(current):>2} feature, bo {drop:<18} {column} {scores[drop][column]:.4f}")
    return pd.DataFrame(steps)


def chosen(path: pd.DataFrame, criterion: str) -> list[str]:
    column, better = CRITERIA[criterion]
    best = path[column].min() if better is min else path[column].max()
    row = path[np.isclose(path[column], best)].sort_values("so feature").iloc[0]
    return row["feature con lai"].split(", ")


def test_run(names: list[str]) -> pd.DataFrame:
    """Full M2 protocol on 2009 -> end."""
    from data_io.align import load
    config = yaml.safe_load((ROOT / "config/online_config.yaml").read_text(encoding="utf-8"))
    config["features"]["round38_set"] = list(names)
    config["tasks"]["return"]["features"] = "round38"
    pred, _ = run_task("return", config, load(ROOT / config["data"]["processed_file"]), None)
    return pred


def main() -> None:
    config = yaml.safe_load((ROOT / "config/online_config.yaml").read_text(encoding="utf-8"))
    full = list(config["features"]["full_set"])
    core = list(config["features"]["core_set"])
    paths, sets = {}, {}
    with ProcessPoolExecutor(max_workers=4) as pool:
        print("CHON tren cua so pretrain (cham 2005-2008):")
        for criterion in CRITERIA:
            paths[criterion] = backward_path(pool, full, criterion)
            sets[f"chon theo {criterion}"] = chosen(paths[criterion], criterion)
        core_val = pool.submit(validation_score, tuple(core)).result()
        arms = {"core 8 (hien tai)": core, "full 21": full, **sets}
        futures = {k: pool.submit(test_run, v) for k, v in arms.items()}
        tests = {k: f.result() for k, f in futures.items()}

    print("\nDUONG DI LOAI NGUOC (cua so pretrain, cham 2005-2008):")
    for criterion, path in paths.items():
        print(f"\n  Tieu chi {criterion}:")
        print(path[["so feature", "bo", "MAE %", "MSE %^2", "RMSE %", "DA %"]].round(4).to_string(index=False))
    print(f"\n  core 8 tren cua so nay: " + ", ".join(f"{k} {v:.4f}" for k, v in core_val.items()))
    for name, s in sets.items():
        print(f"  {name} ({len(s)}): {', '.join(s)}")

    base = tests["core 8 (hien tai)"]
    y = base["y_true"].to_numpy()
    up = y > 0
    core_f = base["M2"].to_numpy()
    b0 = base["B0"].to_numpy()
    rows = [{"bien the": "B1 (loi suat = 0)", "so feature": 0, **metrics(y, base["B1"].to_numpy())},
            {"bien the": "B0 (TB lich su = luon tang)", "so feature": 0, **metrics(y, b0)}]
    for name, pred in tests.items():
        assert np.allclose(pred["y_true"].to_numpy(), y), name
        f = pred["M2"].to_numpy()
        row = {"bien the": name, "so feature": len(arms[name]), **metrics(y, f)}
        for ref_name, ref in (("core", core_f), ("B0", b0)):
            if name == "core 8 (hien tai)" and ref_name == "core":
                continue
            c = compare(y, f, ref, 5)
            hit, ref_hit = (f > 0) == up, (ref > 0) == up
            w, l = int((hit & ~ref_hit).sum()), int((~hit & ref_hit).sum())
            row[f"doi MAE vs {ref_name} %"] = -100 * c["mae_gain"]
            row[f"p MAE vs {ref_name}"] = c["p_mae"]
            row[f"doi MSE vs {ref_name} %"] = -100 * c["mse_gain"]
            row[f"p MSE vs {ref_name}"] = c["p_mse"]
            row[f"p DA vs {ref_name}"] = binomtest(w, w + l, 0.5).pvalue if w + l else np.nan
        rows.append(row)
    table = pd.DataFrame(rows).set_index("bien the")
    print(f"\nKIEM TRA MOT LAN 2009 -> het ({len(y)} phien, luon tang {100 * up.mean():.2f}%):")
    print(table[["so feature", "MAE %", "MSE %^2", "RMSE %", "DA %"]].round(4).to_string())
    print(table[[c for c in table.columns if c.startswith(("doi", "p "))]].round(4).to_string())

    for criterion, path in paths.items():
        path.to_csv(ROOT / "results" / f"feature_selection_path_{criterion}.csv", index=False)
    table.to_csv(ROOT / "results" / "feature_selection_test.csv")
    print("\nWrote -> results/feature_selection_path_{MAE,MSE,DA}.csv, results/feature_selection_test.csv")


if __name__ == "__main__":
    main()

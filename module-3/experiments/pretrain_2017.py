"""Round 33: pretrain on 2003-2017, learn online from 2018.

The project pretrains on 2003-2008 and learns online from 2009. Here the same
models are pretrained on fifteen years instead of six and go online in 2018,
and both versions are scored on the same window, 2018 -> 2026, forecasting the
direction every day. Nothing else changes: M2 keeps its learner and parameters,
the forest keeps round 31's settings (seed 1, one ordered pass over the
pretrain matrix). Original dataset, as rounds 29 and 32.

The 2018-2026 window was the test set of round 32 and has been looked at in
aggregate before, so this is a design comparison, not a fresh test. Gold rose
on 53.76% of its days, so that is what "always up" scores. Rules:
results/preregistration.log, round 33.

    python experiments/pretrain_2017.py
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

from data_io.align import load                                     # noqa: E402
from experiments.fix_scaling import compare, run_task              # noqa: E402
from experiments.rf_online_continual import run_rf                 # noqa: E402
from experiments.select_return_model import ORIGINAL               # noqa: E402
from metrics import inference                                      # noqa: E402

START = pd.Timestamp("2018-01-01")
P17 = {"pretrain_end": "2017-12-31", "eval_start": "2018-01-01"}


def m2(split: dict | None) -> pd.DataFrame:
    config = yaml.safe_load((ROOT / "config/online_config.yaml").read_text(encoding="utf-8"))
    config["split"].update(split or {})
    pred, _ = run_task("return", config, load(ORIGINAL), None)
    return pred


def rf(split: dict | None) -> pd.DataFrame:
    config = yaml.safe_load((ROOT / "config/online_config.yaml").read_text(encoding="utf-8"))
    pred, _ = run_rf("return", list(config["features"]["core_set"]), 1, load(ORIGINAL), split)
    return pred


def sign_p(hit: np.ndarray, ref_hit: np.ndarray) -> float:
    wins, losses = int((hit & ~ref_hit).sum()), int((~hit & ref_hit).sum())
    return binomtest(wins, wins + losses, 0.5, alternative="greater").pvalue if wins + losses else float("nan")


def main() -> None:
    with ProcessPoolExecutor(max_workers=4) as pool:
        jobs = {"M2-P08": pool.submit(m2, None), "M2-P17": pool.submit(m2, P17),
                "RF-P08": pool.submit(rf, None), "RF-P17": pool.submit(rf, P17)}
        preds = {k: f.result() for k, f in jobs.items()}

    base = preds["M2-P17"]
    frame = pd.DataFrame({"y": base["y_true"], "B1": base["B1"], "B0": base["B0"]})
    for name, p in preds.items():
        frame[name] = p["RF-OL" if name.startswith("RF") else "M2"].reindex(frame.index)
        assert np.allclose(p["y_true"].reindex(frame.index), frame["y"]), name
    frame = frame.loc[frame.index >= START].dropna()

    y = frame["y"].to_numpy()
    up = y > 0
    b0 = frame["B0"].to_numpy()
    b0_hit = (b0 > 0) == up
    lag = 5
    print(f"Log return 1 ngay, du bao MOI ngay: {len(y)} phien {frame.index[0].date()} -> "
          f"{frame.index[-1].date()} | luon tang {100 * up.mean():.2f}%")
    rows = []
    for arm in ("B1", "B0", "M2-P08", "M2-P17", "RF-P08", "RF-P17"):
        f = frame[arm].to_numpy()
        e = y - f
        hit = (f > 0) == up
        row = {"arm": arm, "MAE %": 100 * np.mean(np.abs(e)), "RMSE %": 100 * np.sqrt(np.mean(e ** 2)),
               "R2oos vs B0 %": 100 * inference.r2_oos_vs(y, b0, f), "DA %": 100 * hit.mean(),
               "doan tang %": 100 * np.mean(f > 0),
               "p DA vs luon tang": sign_p(hit, up), "p DA vs dau B0": sign_p(hit, b0_hit)}
        if arm != "B0":
            row["p MAE vs B0"] = compare(y, f, b0, lag)["p_mae"]
        rows.append(row)
    table = pd.DataFrame(rows).set_index("arm")
    print(table.round(4).to_string())

    print("\nP17 vs P08 (duong = P17 tot hon):")
    for kind in ("M2", "RF"):
        new, old = frame[f"{kind}-P17"].to_numpy(), frame[f"{kind}-P08"].to_numpy()
        c = compare(y, new, old, lag)
        p_da = sign_p((new > 0) == up, (old > 0) == up)
        print(f"  {kind}: MAE {100 * c['mae_gain']:+.2f}% (p={c['p_mae']:.3f}) | MSE {100 * c['mse_gain']:+.2f}% "
              f"(p={c['p_mse']:.3f}) | DA {100 * np.mean((new > 0) == up):.2f}% vs "
              f"{100 * np.mean((old > 0) == up):.2f}% (p={p_da:.3f})")
    table.to_csv(ROOT / "results" / "pretrain_2017.csv")
    frame.to_csv(ROOT / "results" / "pretrain_2017_predictions.csv")
    print("\nWrote -> results/pretrain_2017.csv")


if __name__ == "__main__":
    main()

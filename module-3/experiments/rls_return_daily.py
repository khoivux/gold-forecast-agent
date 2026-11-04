"""Round 26: recursive least squares on the original data's daily return task.

The volatility task already had an RLS arm on the project's own data (round 22:
ties M2). The daily return — the forecast the user actually wants — had not.
Same construction as round 22's candidate B: RLS with forgetting 1.0 (online
expanding OLS), scaling frozen from 2009, seeded by OLS on 2003-2008, on the
return task's 8 core features. Compared with B0 (historical mean), B1 (zero)
and the current M2. Criteria were logged before running.

    python experiments/rls_return_daily.py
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

import experiments.literature_rv as L                              # noqa: E402
from core.pretrain import build_pretrain_matrix                    # noqa: E402
from data_io.align import load                                     # noqa: E402
from experiments.fix_scaling import FREEZE, run_task               # noqa: E402
from experiments.regime_library import task_setup                  # noqa: E402
from learners.online import RLSLearner                             # noqa: E402
from metrics import inference                                      # noqa: E402
from core.prequential import run_prequential                       # noqa: E402
from features.online_features import OnlineFeatureBuilder          # noqa: E402
from learners.base import CausalMeanForecast                       # noqa: E402


def rls_pass(config, frame):
    cfg, names, _, target_fn, scale, _ = task_setup("return", config)
    h = cfg["tasks"]["return"].get("horizon") or cfg["target"]["horizon"]
    vw, clip = cfg["target"]["vol_window"], cfg["features"]["winsorize_sigma"]
    x, y = build_pretrain_matrix(frame, names, pd.Timestamp(cfg["split"]["pretrain_end"]),
                                 horizon=h, vol_window=vw, clip_sigma=clip,
                                 scale_target=scale, target_fn=target_fn)
    rls = RLSLearner("RLS", len(names))
    rls.seed_batch(x, y)
    res = run_prequential(
        frame=frame, learners={"RLS": rls, "B0": CausalMeanForecast("B0")}, feature_names=names,
        horizon=h, eval_start=pd.Timestamp(cfg["split"]["eval_start"]), vol_window=vw,
        clip_sigma=clip, learn_from={"RLS": pd.Timestamp(cfg["split"]["eval_start"]),
                                     "B0": frame.index[0]},
        scale_target=scale, target_fn=target_fn,
        builder=OnlineFeatureBuilder(names, vol_window=vw), freeze_scaling_after=FREEZE)
    return res.predictions


def main() -> None:
    config = yaml.safe_load((ROOT / "config/online_config.yaml").read_text(encoding="utf-8"))
    frame = load(ROOT / config["data"]["processed_file"])
    cur, lag = run_task("return", config, frame, None)
    rls = rls_pass(config, frame)
    pred = cur[["y_true", "B1", "B0", "M2"]].join(rls[["RLS"]], how="inner")
    y = pred["y_true"].to_numpy()
    b0 = pred["B0"].to_numpy()
    print(f"\nLoi suat ngay h=1, {len(y)} phien {pred.index[0].date()} -> {pred.index[-1].date()}")
    print(f"  {'':<4} {'MAE %':>8} {'/B0':>7} {'R2oos vs B0':>12} {'DM p vs B0':>11} "
          f"{'CW p vs B0':>11} {'dung huong':>11}")
    rows = []
    for arm in ("B1", "B0", "M2", "RLS"):
        f = pred[arm].to_numpy()
        e = y - f
        row = {"arm": arm, "mae_pct": 100 * float(np.mean(np.abs(e))),
               "mae_vs_b0": float(np.mean(np.abs(e)) / np.mean(np.abs(y - b0))),
               "r2oos_vs_b0": 1 - float(np.sum(e ** 2) / np.sum((y - b0) ** 2)),
               "hit": float((np.sign(f) == np.sign(y)).mean())}
        if arm != "B0":
            row["dm_p"] = inference.diebold_mariano(pd.Series(e), pd.Series(y - b0), lag)["p_value"]
            row["cw_p"] = inference.clark_west(y, b0, f, lag)["p_value"]
        rows.append(row)
        print(f"  {arm:<4} {row['mae_pct']:8.4f} {row['mae_vs_b0']:7.4f} {100 * row['r2oos_vs_b0']:+11.3f}% "
              f"{row.get('dm_p', np.nan):11.4f} {row.get('cw_p', np.nan):11.4f} {100 * row['hit']:10.1f}%")
    print(f"  ty le ngay tang: {100 * (y > 0).mean():.1f}%")
    r = rows[-1]
    ok = r["mae_vs_b0"] < 1 and r["dm_p"] < 0.05 and r["cw_p"] < 0.05
    print(f"  => RLS {'DU BAO DUOC (dat tieu chi)' if ok else 'KHONG hon trung binh lich su'}")
    pd.DataFrame(rows).to_csv(ROOT / "results" / "rls_return_daily.csv", index=False)
    print("Wrote -> results/rls_return_daily.csv")


if __name__ == "__main__":
    main()

"""Round 30: does M2 forecast the daily log return once it sees the economic drivers?

Every earlier return feature set was built from what the project had already
downloaded, mostly gold's own past. This round gives M2 fifteen inputs chosen
from the channels the gold literature names (WGC GRAM drivers plus positioning,
ETF demand and policy) before looking at any result, four of them from sources
added for the purpose (``data_io/drivers.py``):

    8 drivers   real_yield_diff_5, dxy_ret_5, vix_diff_5, gpr_ratio_30,
                breakeven_diff_5, nominal_2y_diff_5, sp500_ret_5, mom_20
    4 new       gldf_level (GLD flow), cftcn_level (COT net), epu_log_ratio_30,
                effr_diff_20
    3 existing  vix_level, yield_curve_slope, cpi_ret_252

Nothing about M2 changes (PassiveAggressive, same parameters, seeded on
2003-2008, drift controller, target divided by vol20); only the inputs do. The
pipeline standardises every input causally (expanding mean and sd, transform
before update) and winsorises at 3 sigma, so the inputs only need to be
dimensionless, which ``features.online_features`` already makes them.

Arms: B1 (zero return), B0 (historical mean), M2-core (the 8 current inputs),
M2-D8, M2-D11 (D15 without the four new sources), M2-D15. Then a leave-one-out
ablation of D15. Rules and thresholds: results/preregistration.log, round 30.

    python experiments/driver_features.py            # arms + ablation
    python experiments/driver_features.py --no-ablation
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
from data_io.drivers import add_driver_columns                     # noqa: E402
from experiments.fix_scaling import compare, holm, run_task        # noqa: E402
from features.online_features import DRIVER_FEATURES              # noqa: E402
from metrics import inference                                      # noqa: E402

D8 = ["real_yield_diff_5", "dxy_ret_5", "vix_diff_5", "gpr_ratio_30",
      "breakeven_diff_5", "nominal_2y_diff_5", "sp500_ret_5", "mom_20"]
EXISTING = ["vix_level", "yield_curve_slope", "cpi_ret_252"]
D15 = D8 + list(DRIVER_FEATURES) + EXISTING
D11 = D8 + EXISTING


def driver_frame(config: dict) -> pd.DataFrame:
    frame = load(ROOT / config["data"]["processed_file"])
    frame = frame.drop(columns=[c for c in ("gvzr", "gvzd") if c in frame])
    return add_driver_columns(frame, ROOT / "data" / "raw" / "nguon_moi")


def run_arm(names: list[str]) -> pd.DataFrame:
    """One prequential pass of the return task with M2 on ``names``."""
    config = yaml.safe_load((ROOT / "config/online_config.yaml").read_text(encoding="utf-8"))
    config["features"]["round30_set"] = list(names)
    config["tasks"]["return"]["features"] = "round30"
    pred, _ = run_task("return", config, driver_frame(config), None)
    return pred


def summary(y, f, b0, price) -> dict:
    e = y - f
    return {"MAE %": 100 * np.mean(np.abs(e)), "RMSE %": 100 * np.sqrt(np.mean(e ** 2)),
            "R2oos vs B0 %": 100 * inference.r2_oos_vs(y, b0, f),
            "DA %": 100 * np.mean((f > 0) == (y > 0)),
            "MAE USD": float(np.mean(price * np.abs(np.exp(f) - np.exp(y))))}


def main() -> None:
    config = yaml.safe_load((ROOT / "config/online_config.yaml").read_text(encoding="utf-8"))
    frame = driver_frame(config)
    arms = {"M2-core": list(config["features"]["core_set"]), "M2-D8": D8, "M2-D11": D11, "M2-D15": D15}
    jobs = dict(arms)
    if "--no-ablation" not in sys.argv:
        jobs.update({f"-{n}": [m for m in D15 if m != n] for n in D15})

    with ProcessPoolExecutor(max_workers=6) as pool:
        futures = {k: pool.submit(run_arm, v) for k, v in jobs.items()}
        preds = {k: f.result() for k, f in futures.items()}

    base = preds["M2-D15"]
    for k, p in preds.items():
        assert p.index.equals(base.index) and np.allclose(p["y_true"], base["y_true"]), k
    y, b0, b1 = base["y_true"].to_numpy(), base["B0"].to_numpy(), base["B1"].to_numpy()
    price = frame["gold_price"].reindex(base.index).to_numpy()
    lag = max(config["metrics"]["diebold_mariano"]["newey_west_lag"], 1)
    up = y > 0

    print(f"\nLog return 1 ngay, {len(y)} phien {base.index[0].date()} -> {base.index[-1].date()}"
          f" | ngay tang {100 * up.mean():.2f}%")
    rows = []
    for name, f in [("B1", b1), ("B0", b0)] + [(a, preds[a]["M2"].to_numpy()) for a in arms]:
        row = {"arm": name, **summary(y, f, b0, price)}
        if name != "B0":
            row["DM MAE p vs B0"] = inference.diebold_mariano(
                pd.Series(np.abs(y - f)), pd.Series(np.abs(y - b0)), lag)["p_value"]
            row["CW p vs B0"] = inference.clark_west(y, b0, f, lag)["p_value"]
            hit = (f > 0) == up
            wins, loses = int((hit & ~up).sum()), int((~hit & up).sum())
            row["DA p vs luon tang"] = binomtest(wins, wins + loses, 0.5, alternative="greater").pvalue
        rows.append(row)
    table = pd.DataFrame(rows).set_index("arm")
    print(table.round(4).to_string())

    d15 = preds["M2-D15"]["M2"].to_numpy()
    print("\nSo sanh cap (duong = ve trai tot hon; p hai phia, DM HAC):")
    for left, right in (("M2-D15", "B0"), ("M2-D15", "M2-core"), ("M2-D15", "M2-D11"), ("M2-D8", "B0")):
        fl = preds[left]["M2"].to_numpy()
        fr = b0 if right == "B0" else preds[right]["M2"].to_numpy()
        c = compare(y, fl, fr, lag)
        print(f"  {left:<7} vs {right:<7} MAE {100 * c['mae_gain']:+.2f}% (p={c['p_mae']:.3f}) | "
              f"MSE {100 * c['mse_gain']:+.2f}% (p={c['p_mse']:.3f})")
    ok = (table.loc["M2-D15", "MAE %"] < table.loc["B0", "MAE %"]
          and table.loc["M2-D15", "DM MAE p vs B0"] < 0.05 and table.loc["M2-D15", "CW p vs B0"] < 0.05)
    print(f"\nCHINH (dang ky): M2-D15 du bao duoc log return? -> {'DAT' if ok else 'KHONG DAT'}")
    out = ROOT / "results" / "driver_features.csv"
    table.to_csv(out)

    if "--no-ablation" in sys.argv:
        return
    abl = []
    for n in D15:
        c = compare(y, preds[f"-{n}"]["M2"].to_numpy(), d15, lag)
        # gain > 0: dropping the feature HELPS; < 0: the feature was pulling its weight
        abl.append({"feature": n, "MAE doi khi bo %": -100 * c["mae_gain"], "p MAE": c["p_mae"],
                    "MSE doi khi bo %": -100 * c["mse_gain"], "p MSE": c["p_mse"]})
    abl = pd.DataFrame(abl)
    abl["Holm MAE"] = holm(abl["p MAE"].to_numpy())
    abl["Holm MSE"] = holm(abl["p MSE"].to_numpy())
    abl = abl.sort_values("MAE doi khi bo %", ascending=False)
    print("\nAblation bo tung feature khoi M2-D15 (duong = bo di thi TE hon, tuc feature co ich):")
    print(abl.round(4).to_string(index=False))
    abl.to_csv(ROOT / "results" / "driver_features_ablation.csv", index=False)
    print(f"\nWrote -> results/driver_features.csv, results/driver_features_ablation.csv")


if __name__ == "__main__":
    main()

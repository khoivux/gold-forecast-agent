"""Round 37: what each input does to M2's daily log-return forecast, on MAE, MSE, RMSE and DA.

Diagnostic, not selection. Two directions from the chosen 8 core inputs:

    drop  remove one core input at a time (8 runs)
    add   add one candidate at a time (13 runs): the economic drivers and new
          sources of round 30

Everything else is M2 as configured (PassiveAggressive, pretrained 2003-2008,
online from 2009), on round 30's frame (corrected data plus the four new
source columns) so CPI carries its 45-day lag. Absolute metrics for every
variant, its change against the full core model, Diebold-Mariano (HAC, lag 5)
for MAE and MSE, a two-sided sign test on the days the two disagree for DA, and
Holm within each family. Rules: results/preregistration.log, round 37.

    python experiments/ablation_core.py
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

from experiments.driver_features import run_arm                    # noqa: E402
from experiments.fix_scaling import compare, holm                  # noqa: E402

CANDIDATES = ["vix_diff_5", "gpr_ratio_30", "breakeven_diff_5", "nominal_2y_diff_5", "sp500_ret_5", "mom_20",
              "gldf_level", "cftcn_level", "epu_log_ratio_30", "effr_diff_20",
              "vix_level", "yield_curve_slope", "cpi_ret_252"]


def metrics(y: np.ndarray, f: np.ndarray) -> dict:
    e = y - f
    return {"MAE %": 100 * np.mean(np.abs(e)), "MSE %^2": 1e4 * np.mean(e ** 2),
            "RMSE %": 100 * np.sqrt(np.mean(e ** 2)), "DA %": 100 * np.mean((f > 0) == (y > 0))}


def main() -> None:
    config = yaml.safe_load((ROOT / "config/online_config.yaml").read_text(encoding="utf-8"))
    core = list(config["features"]["core_set"])
    jobs = {"core (8)": core}
    jobs.update({f"bo {n}": [m for m in core if m != n] for n in core})
    jobs.update({f"them {n}": core + [n] for n in CANDIDATES})
    with ProcessPoolExecutor(max_workers=4) as pool:
        futures = {k: pool.submit(run_arm, v) for k, v in jobs.items()}
        preds = {k: f.result() for k, f in futures.items()}

    base = preds["core (8)"]
    y = base["y_true"].to_numpy()
    up = y > 0
    full = base["M2"].to_numpy()
    full_hit = (full > 0) == up
    print(f"Log return 1 ngay, {len(y)} phien {base.index[0].date()} -> {base.index[-1].date()}"
          f" | luon tang {100 * up.mean():.2f}%")

    ref = pd.DataFrame([{"bien the": name, **metrics(y, f)} for name, f in
                        (("B1 (loi suat = 0)", base["B1"].to_numpy()), ("B0 (TB lich su = luon tang)",
                                                                       base["B0"].to_numpy()))]).set_index("bien the")
    rows = []
    for name, p in preds.items():
        assert np.allclose(p["y_true"].to_numpy(), y), name
        f = p["M2"].to_numpy()
        row = {"ho": "goc" if name == "core (8)" else name.split()[0], "bien the": name, **metrics(y, f)}
        if name != "core (8)":
            c = compare(y, f, full, 5)
            hit = (f > 0) == up
            w, l = int((hit & ~full_hit).sum()), int((~hit & full_hit).sum())
            row.update({"doi MAE %": -100 * c["mae_gain"], "p MAE": c["p_mae"],
                        "doi MSE %": -100 * c["mse_gain"], "p MSE": c["p_mse"],
                        "doi DA (diem)": row["DA %"] - 100 * full_hit.mean(),
                        "p DA": binomtest(w, w + l, 0.5).pvalue if w + l else np.nan})
        rows.append(row)
    table = pd.DataFrame(rows).set_index("bien the")
    for family in ("bo", "them"):
        part = table["ho"] == family
        for col in ("p MAE", "p MSE", "p DA"):
            table.loc[part, f"Holm {col[2:]}"] = holm(table.loc[part, col].to_numpy())

    show_abs = ["MAE %", "MSE %^2", "RMSE %", "DA %"]
    show_diff = ["doi MAE %", "p MAE", "doi MSE %", "p MSE", "doi DA (diem)", "p DA",
                 "Holm MAE", "Holm MSE", "Holm DA"]
    print("\nMoc so sanh:")
    print(ref[show_abs].round(4).to_string())
    print("\nMo hinh day du:")
    print(table.loc[["core (8)"], show_abs].round(4).to_string())
    for family, title in (("bo", "BO tung feature (doi > 0 = bo di thi TE hon, tuc feature co ich; DA: doi < 0 = co ich)"),
                          ("them", "THEM tung feature (doi < 0 = them vao thi TOT hon; DA: doi > 0 = tot hon)")):
        part = table[table["ho"] == family].sort_values("doi MAE %", ascending=(family == "them"))
        print(f"\n{title}:")
        print(part[show_abs + show_diff].round(4).to_string())
    table.to_csv(ROOT / "results" / "ablation_core.csv")
    ref.to_csv(ROOT / "results" / "ablation_core_ref.csv")
    print("\nWrote -> results/ablation_core.csv, results/ablation_core_ref.csv")


if __name__ == "__main__":
    main()

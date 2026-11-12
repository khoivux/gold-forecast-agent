"""Is the return "skill" just the drift? Test every positive result against B0.

Every positive return result this project produced had the same three
features, and until this script nobody had put them together:

* it appeared **only in the second half** of the evaluation period (daily h=5
  M1a: 2009-17 p=0.359; weekly SGD: first half p=0.58, second p=0.003);
* it **always replicated on the S&P 500**, at every frequency tried;
* it **never replicated on silver**, at any frequency.

The second half is when gold rose steadily from about $1,200 to $4,190. 2009-2026
is the longest bull market in the S&P's history. Silver had no steady trend at
all: $11, then $50, then $15, then $56. One explanation covers all three: the
models were not timing anything. They were learning **"this asset goes up"**,
and the zero-return baseline (B1) is too weak to notice, because B1 assumes no
drift at all.

Module-2's synthetic data had already shown this failure mode in its purest
form: a constant equal to the sample drift beat all six of its models.

The fix is the benchmark the asset-pricing literature actually uses. Welch &
Goyal (2008) and Campbell & Thompson (2008) do not test return forecasts
against zero; they test them against the **historical mean**. Here that is B0,
the running mean of labels that have already matured, so it cannot know the
2017-2026 trend before it happens.

    python experiments/drift_baseline.py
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

from data_io.align import load                                     # noqa: E402
from experiments.long_horizon import BASE, MOMENTUM, evaluate, resample  # noqa: E402

ASSETS = (("gold_price", "vang"), ("sp500", "S&P 500"), ("silver", "bac"))


def main() -> None:
    config = yaml.safe_load(
        (ROOT / "config/online_config.yaml").read_text(encoding="utf-8")
    )
    base = load(ROOT / config["data"]["processed_file"])
    eval_start = pd.Timestamp(config["split"]["eval_start"])

    designs = (
        ("D", 1, config["features"]["core_set"], 20, "ngay h=1 core"),
        ("D", 5, config["features"]["core_set"], 20, "ngay h=5 core"),
        ("W-FRI", 1, BASE + MOMENTUM["W-FRI"], 20, "tuan h=1 momentum"),
        ("ME", 1, ["ret_lag_1", "ret_lag_2", "vol_3", "dist_ma_6"]
         + MOMENTUM["ME"], 12, "thang h=1 momentum"),
    )

    rows = []
    for column, asset in ASSETS:
        for freq, horizon, names, vol_window, label in designs:
            frame = base.copy()
            frame["gold_price"] = base[column]
            frame = resample(frame, freq)
            table, _ = evaluate(frame, names, horizon, eval_start, config,
                                vol_window)
            b1 = table.loc["B1", "MAE (%)"]
            b0 = table.loc["B0", "MAE (%)"]
            for model in ("M1a", "SGD"):
                mae = table.loc[model, "MAE (%)"]
                rows.append({
                    "asset": asset, "design": label, "model": model,
                    "mae_B1": b1, "mae_B0": b0, "mae": mae,
                    "gain_vs_B1": b1 - mae,
                    "gain_vs_B0": b0 - mae,
                    # How much of the apparent improvement over zero is the
                    # drift. Defined only when there is an improvement to split.
                    "share_drift": ((b1 - b0) / (b1 - mae)
                                    if (b1 - mae) > 1e-9 else np.nan),
                    "p_vs_B1": table.loc[model, "p vs B1"],
                    "p_vs_B0": table.loc[model, "p vs B0"],
                })
            print(f"  {asset:<8} {label:<20} B1 {b1:.4f}  B0 {b0:.4f}  "
                  f"M1a {table.loc['M1a', 'MAE (%)']:.4f}  "
                  f"SGD {table.loc['SGD', 'MAE (%)']:.4f}")

    out = pd.DataFrame(rows)
    print(f"\n{'=' * 100}")
    print("  MODEL SO VOI B1 (du bao 0)  va  SO VOI B0 (trung binh qua khu, nhan qua)")
    print("=" * 100)
    print(out[["asset", "design", "model", "gain_vs_B1", "p_vs_B1",
               "gain_vs_B0", "p_vs_B0", "share_drift"]]
          .round(4).to_string(index=False))

    sig_b1 = out[(out["gain_vs_B1"] > 0) & (out["p_vs_B1"] < 0.05)]
    sig_b0 = out[(out["gain_vs_B0"] > 0) & (out["p_vs_B0"] < 0.05)]
    print(f"\n  Thang B1 co y nghia (p<0.05): {len(sig_b1)} / {len(out)}")
    print(f"  Thang B0 co y nghia (p<0.05): {len(sig_b0)} / {len(out)}")
    if not sig_b0.empty:
        print(sig_b0[["asset", "design", "model", "gain_vs_B0", "p_vs_B0"]]
              .round(4).to_string(index=False))

    path = ROOT / "results" / "drift_baseline.csv"
    out.to_csv(path, index=False)
    print(f"\nWrote -> {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()

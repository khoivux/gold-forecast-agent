"""Does the h = 5 effect replicate on another metal?

The five-session result on gold is suggestive but fragile: it comes almost
entirely from the second half of the evaluation period, its confidence interval
touches 1.0 once the bootstrap blocks are long enough to respect the
autocorrelation, and only five of the eight market regimes are below 1.

The usual remedy — more data — is not available: gold's history already runs
from 2003 and the horizon search has used it. What *is* available is a
different series. Silver is driven by overlapping but not identical forces, so
if the same mean-reversion at five sessions shows up there with the same
configuration and no re-tuning, that is independent support. If it does not,
the gold result is most likely a feature of that one series.

Nothing is tuned here. The exact configuration chosen on gold's pretrain window
is applied unchanged, which is what makes this a test rather than another
search.

    python experiments/replicate_other_metals.py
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

from core.prequential import run_prequential                        # noqa: E402
from data_io.align import load                                      # noqa: E402
from features.online_features import OnlineFeatureBuilder           # noqa: E402
from learners.base import ZeroForecast                              # noqa: E402
from learners.online import build_schema, make_learner              # noqa: E402
from metrics import accuracy, inference                             # noqa: E402

TARGETS = {
    "gold (goc)": "gold_price",
    "silver": "silver",
    "oil": "oil",
    "sp500": "sp500",
}
HORIZONS = (1, 5, 10)


def main() -> None:
    config = yaml.safe_load((ROOT / "config/online_config.yaml").read_text(encoding="utf-8"))
    task_cfg = config["tasks"]["return_h5"]
    names = config["features"]["core_set"]

    # Lock the configuration chosen on gold's pretrain window.
    config["learner"] = dict(config["learner"])
    config["learner"]["params"] = dict(config["learner"]["params"])
    config["learner"]["params"]["passive_aggressive"] = dict(task_cfg["params"])

    base_frame = load(ROOT / config["data"]["processed_file"])
    schema = build_schema(names)
    eval_start = pd.Timestamp(config["split"]["eval_start"])

    print("Cau hinh khoa cung tu pretrain cua VANG, khong tune lai gi:")
    print(f"  PassiveAggressive {task_cfg['params']}, {len(names)} feature\n")

    rows = []
    for label, column in TARGETS.items():
        # Swap which column plays the role of the predicted series. Everything
        # else - features, exogenous inputs, splits - is unchanged.
        frame = base_frame.copy()
        frame["gold_price"] = base_frame[column]

        # WTI settled at -37.63 on 2020-04-20, so a log-return is undefined for
        # oil. That is a real property of the series, not a data error; the
        # whole log-return framing simply does not apply to it.
        if (frame["gold_price"] <= 0).any():
            print(f"  {label:12} BO QUA -- chuoi co gia tri <= 0 "
                  f"({(frame['gold_price'] <= 0).sum()} phien), log-return khong dinh nghia duoc")
            continue

        # Autocorrelation of the series itself, computed before any model runs.
        log_price = np.log(frame["gold_price"])

        for horizon in HORIZONS:
            future = (log_price.shift(-horizon) - log_price).dropna()
            future = future[future.index >= eval_start]
            autocorr = future.autocorr(horizon)
            threshold = 1.96 / np.sqrt(len(future))

            result = run_prequential(
                frame=frame,
                learners={"B1": ZeroForecast("B1"),
                          "M1a": make_learner("passive_aggressive", schema, config, "M1a")},
                feature_names=names, horizon=horizon, eval_start=eval_start,
                vol_window=config["target"]["vol_window"],
                clip_sigma=config["features"]["winsorize_sigma"],
                learn_from={"B1": frame.index[0], "M1a": frame.index[0]},
                scale_target=True,
                builder=OnlineFeatureBuilder(
                    names, vol_window=config["target"]["vol_window"]),
            )
            errors = result.errors("M1a")
            base_errors = result.errors("B1")
            rel = accuracy.rel_mae(errors, base_errors)
            low, high = inference.moving_block_bootstrap_ci(errors, base_errors, 20, 2000)
            dm = inference.diebold_mariano(errors, base_errors, 5)

            rows.append({
                "chuoi": label, "h": horizon,
                "tu_tuong_quan": autocorr,
                "vuot_nguong": abs(autocorr) > threshold,
                "rel_mae": rel, "ci_low": low, "ci_high": high,
                "dm_p": dm["p_value"],
                "direction_pct": accuracy.direction_accuracy(
                    result.predictions["y_true"], result.predictions["M1a"]),
            })
            flag = "  <- KTC duoi 1.0" if high < 1.0 else ""
            print(f"  {label:12} h={horizon:>2}  ac={autocorr:+.4f}  "
                  f"RelMAE {rel:.4f} [{low:.4f}, {high:.4f}]  p={dm['p_value']:.4f}{flag}")

    table = pd.DataFrame(rows)
    print("\n" + "=" * 92)
    print(table.round(4).to_string(index=False))

    gold5 = table[(table["chuoi"] == "gold (goc)") & (table["h"] == 5)].iloc[0]
    others = table[(table["chuoi"] != "gold (goc)") & (table["h"] == 5)]
    replicated = int((others["ci_high"] < 1.0).sum())
    print(f"\n  Vang o h=5: RelMAE {gold5['rel_mae']:.4f}, p={gold5['dm_p']:.4f}")
    print(f"  Lap lai tren {replicated}/{len(others)} chuoi khac o h=5")
    if replicated == 0:
        print("  => KHONG lap lai. Ket qua cua vang nhieu kha nang la dac thu chuoi do.")

    out = ROOT / "results" / "replicate_other_metals.csv"
    table.to_csv(out, index=False)
    print(f"\nWrote -> {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()

"""Round 2: can anything beat the historical mean?

Round 1 (``drift_baseline.py``) found that every return result that beat the
zero forecast B1 did so by learning the drift: 12 of 24 configurations beat B1
significantly, 0 of 24 beat B0, the causal historical mean. So the benchmark
that matters is B0, and this script tests the methods that have actually beaten
it in the literature, plus one aimed at a weakness found in this project.

``COMB``    Rapach, Strauss & Zhou (2010, RFS). Mean of one univariate
            regression per predictor. The canonical positive result against the
            historical mean: individual predictors fail, the average does not,
            because averaging shrinks every slope toward the drift.
``R-PA``    Drift handed over explicitly, Passive-Aggressive on the residual.
``R-SGD``   Same with SGD. Tests the suspicion that PA's epsilon band (0.5
            sigma) is far wider than the drift (~0.03 sigma per session), so PA
            never learns the drift and wastes the gain it could have had.

Tests against B0, both reported, neither replacing the other:
    Diebold-Mariano on absolute errors  (this project's pre-registered test)
    Clark-West on squared errors        (the literature's test for this exact
                                         benchmark; see its docstring)
plus Romano-Wolf over all candidates, both halves, and silver and S&P 500.

Pre-registered success criterion for this round, written before running:

    beats B0 with p_fwer < 0.05 (Romano-Wolf vs B0)
    AND holds in both halves (DM p < 0.10 in each)
    AND replicates on at least one other asset (vs that asset's own B0)

    python experiments/beat_the_mean.py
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

from core.prequential import run_prequential                       # noqa: E402
from data_io.align import load                                     # noqa: E402
from experiments.long_horizon import BASE, MOMENTUM, resample      # noqa: E402
from features.online_features import OnlineFeatureBuilder          # noqa: E402
from learners.base import (CausalMeanForecast, CombinationForecast,  # noqa: E402
                           ResidualOnDrift, ZeroForecast)
from learners.online import build_schema, make_learner             # noqa: E402
from metrics import inference                                      # noqa: E402

ASSETS = (("gold_price", "vang"), ("silver", "bac"), ("sp500", "S&P 500"))
CANDIDATES = ("M1a", "SGD", "COMB", "R-PA", "R-SGD")


def designs(config):
    core = config["features"]["core_set"]
    monthly = ["ret_lag_1", "ret_lag_2", "vol_3", "dist_ma_6"] + MOMENTUM["ME"]
    return (
        ("D", 1, core, 20, "ngay h=1"),
        ("D", 5, core, 20, "ngay h=5"),
        ("W-FRI", 1, BASE + MOMENTUM["W-FRI"], 20, "tuan h=1"),
        # Rapach et al. work at monthly frequency; their result lives here.
        ("ME", 1, monthly, 12, "thang h=1"),
    )


def build(names, config):
    schema = build_schema(names)
    kind = config["tasks"]["return"]["learner"]
    return {
        "B1": ZeroForecast("B1"),
        "B0": CausalMeanForecast("B0"),
        "M1a": make_learner(kind, schema, config, "M1a"),
        "SGD": make_learner("sgd", schema, config, "SGD"),
        "COMB": CombinationForecast(len(names), name="COMB"),
        "R-PA": ResidualOnDrift(make_learner(kind, schema, config, "R-PA:in"),
                                name="R-PA"),
        "R-SGD": ResidualOnDrift(make_learner("sgd", schema, config, "R-SGD:in"),
                                 name="R-SGD"),
    }


def run(frame, names, horizon, vol_window, eval_start, config):
    learners = build(names, config)
    result = run_prequential(
        frame=frame, learners=learners, feature_names=names, horizon=horizon,
        eval_start=eval_start, vol_window=vol_window,
        clip_sigma=config["features"]["winsorize_sigma"],
        learn_from={n: frame.index[0] for n in learners},
        scale_target=True,
        builder=OnlineFeatureBuilder(names, vol_window=vol_window),
    )
    return result.predictions


def score(predictions, lag):
    y = predictions["y_true"].to_numpy(dtype=float)
    f0 = predictions["B0"].to_numpy(dtype=float)
    rows = {}
    for name in ("B1", "B0") + CANDIDATES:
        f = predictions[name].to_numpy(dtype=float)
        row = {"MAE (%)": 100.0 * float(np.mean(np.abs(y - f))),
               "RMSE (%)": 100.0 * float(np.sqrt(np.mean((y - f) ** 2)))}
        if name in CANDIDATES:
            dm = inference.diebold_mariano(
                pd.Series(y - f), pd.Series(y - f0), lag)
            cw = inference.clark_west(y, f0, f, lag)
            row.update({
                "R2oos vs B0 (%)": 100.0 * inference.r2_oos_vs(y, f0, f),
                "DM p": dm["p_value"],
                "DM thang": bool(dm["mean_diff"] < 0),
                "CW p": cw["p_value"],
            })
        rows[name] = row
    return pd.DataFrame(rows).T


def halves(predictions, name, lag):
    out = []
    mid = len(predictions) // 2
    for lo, hi in ((0, mid), (mid, len(predictions))):
        w = predictions.iloc[lo:hi]
        out.append(inference.diebold_mariano(
            w["y_true"] - w[name], w["y_true"] - w["B0"], lag)["p_value"])
    return out


def main() -> None:
    config = yaml.safe_load(
        (ROOT / "config/online_config.yaml").read_text(encoding="utf-8"))
    base = load(ROOT / config["data"]["processed_file"])
    eval_start = pd.Timestamp(config["split"]["eval_start"])
    lag = config["metrics"]["diebold_mariano"]["newey_west_lag"]

    records = []
    for freq, horizon, names, vol_window, label in designs(config):
        print(f"\n{'#' * 96}\n#  {label}   ({freq}, horizon {horizon}, "
              f"{len(names)} feature)\n{'#' * 96}")
        results = {}
        for column, asset in ASSETS:
            frame = base.copy()
            frame["gold_price"] = base[column]
            frame = resample(frame, freq)
            predictions = run(frame, names, horizon, vol_window, eval_start, config)
            table = score(predictions, max(lag, horizon))
            results[asset] = (predictions, table)

            print(f"\n  --- {asset}  ({len(predictions)} quan sat) ---")
            print(table.round(4).to_string())

        # Family-wise control and stability on gold, replication on the others.
        gold_pred, gold_table = results["vang"]
        rw = inference.romano_wolf_stepdown(
            gold_pred, list(CANDIDATES), baseline="B0",
            block_length=min(20, max(2, len(gold_pred) // 20)),
            n_resamples=config["metrics"]["bootstrap"]["n_resamples"],
            seed=config["output"]["random_seed"],
        )
        for name in CANDIDATES:
            h1, h2 = halves(gold_pred, name, max(lag, horizon))
            replicated = [
                asset for asset in ("bac", "S&P 500")
                if bool(results[asset][1].loc[name, "DM thang"])
                and results[asset][1].loc[name, "DM p"] < 0.05
            ]
            records.append({
                "design": label, "model": name,
                "mae": gold_table.loc[name, "MAE (%)"],
                "mae_B0": gold_table.loc["B0", "MAE (%)"],
                "r2oos_vs_B0": gold_table.loc[name, "R2oos vs B0 (%)"],
                "dm_p": gold_table.loc[name, "DM p"],
                "cw_p": gold_table.loc[name, "CW p"],
                "p_fwer": (rw.loc[name, "p_fwer"]
                           if not rw.empty and name in rw.index else np.nan),
                "beats": bool(gold_table.loc[name, "DM thang"]),
                "p_half1": h1, "p_half2": h2,
                "replicates": ", ".join(replicated) if replicated else "khong",
            })

    out = pd.DataFrame(records)
    print(f"\n\n{'=' * 110}")
    print("  TONG HOP -- VANG, moi model so voi B0 (trung binh lich su, nhan qua)")
    print("=" * 110)
    print(out.round(4).to_string(index=False))

    passed = out[out["beats"] & (out["p_fwer"] < 0.05)
                 & (out["p_half1"] < 0.10) & (out["p_half2"] < 0.10)
                 & (out["replicates"] != "khong")]
    any_cw = out[out["beats"] & (out["cw_p"] < 0.05)]
    print(f"\n  Thang B0 theo Clark-West (p<0.05, chua hieu chinh): "
          f"{len(any_cw)} / {len(out)}")
    if not any_cw.empty:
        print(any_cw[["design", "model", "r2oos_vs_B0", "cw_p", "dm_p",
                      "p_fwer", "replicates"]].round(4).to_string(index=False))
    print(f"\n  Dat TIEU CHI DANG KY: {len(passed)} / {len(out)}")
    if passed.empty:
        print("  -> KET QUA AM cho vong 2.")
    else:
        print(passed.round(4).to_string(index=False))

    path = ROOT / "results" / "beat_the_mean.csv"
    out.to_csv(path, index=False)
    print(f"\nWrote -> {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()

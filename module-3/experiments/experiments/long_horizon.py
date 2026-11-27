"""Long horizons with non-overlapping labels — the last untried direction.

Two problems are fixed at once here, because they are the same problem.

**The horizon was too short.** Moskowitz, Ooi & Pedersen (2012, JFE) find
time-series momentum on 58 futures contracts, gold among them, at lookbacks and
horizons of **1 to 12 months**. This project ran h = 1, 5, 10, 20 sessions, so
h=20 only just reaches the short edge of that range, and its longest momentum
feature was ``mom_20`` — one month. Neither end of the signal MOP describes was
actually tested. This project's own S&P 500 replication points the same way:
the improvement grew with horizon (h=5 0.9813, h=10 0.9648).

**The labels overlapped.** A five-session label measured every session shares
four of its five sessions with its neighbour; at h=63 it would share 62. That
inflates the variance of every statistic, which is why the whole project needs
Newey-West and block bootstrap — and that correction eats most of the power.
It is also what made Christoffersen's independence test return p = 0.0000 for
every configuration including the baseline.

Resampling to the horizon's own frequency and forecasting one period ahead
fixes it exactly: weekly data with h=1 is a one-week forecast whose labels
never overlap. Monthly with h=1 is MOP's own setup — predict next month from
the past 1 to 12 months.

The cost is observations: 4,473 daily sessions become 886 weeks or 214 months.
Fewer, but independent, so no correction is needed and none of the power is
spent. Which trade is better is an empirical question, and both are run.

Pre-registered success criterion, written before the first run:

    beat B1 with p_fwer < 0.05 (Romano-Wolf, family-wise over configurations),
    AND replicate on at least one other asset,
    AND hold in both halves of the evaluation period.

Anything short of all three is reported as a negative result.

    python experiments/long_horizon.py
    python experiments/long_horizon.py --freq M
"""

from __future__ import annotations

import argparse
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
from features.online_features import OnlineFeatureBuilder          # noqa: E402
from learners.base import CausalMeanForecast, ZeroForecast        # noqa: E402
from learners.online import build_schema, make_learner             # noqa: E402
from metrics import inference                                      # noqa: E402

# MOP's lookbacks, expressed at each sampling frequency. Weekly 4/13/26/52 and
# monthly 1/3/6/12 are the same spans in calendar time: one, three, six and
# twelve months.
MOMENTUM = {
    "W-FRI": ["mom_4", "mom_13", "mom_26", "mom_52"],
    "ME": ["mom_1", "mom_3", "mom_6", "mom_12"],
    "D": ["mom_21", "mom_63", "mom_126", "mom_252"],
}
# Short-lookback features that carry over at any frequency.
BASE = ["ret_lag_1", "ret_lag_2", "vol_4", "dist_ma_12"]
BASE_MONTHLY = ["ret_lag_1", "ret_lag_2", "vol_3", "dist_ma_6"]

LABEL = {"W-FRI": "tuan", "ME": "thang", "D": "phien"}


def resample(frame: pd.DataFrame, freq: str) -> pd.DataFrame:
    """Period-end observation of every column.

    ``last`` is the only correct choice: these are prices and index levels, so
    the value that matters at the end of a week is the one that closed it. A
    mean would blend information from inside the period into a single row and
    make the label partly knowable in advance.
    """
    if freq == "D":
        return frame
    out = frame.resample(freq).last().dropna(how="all")
    return out.dropna(subset=["gold_price"])


def evaluate(frame: pd.DataFrame, names: list[str], horizon: int,
             eval_start: pd.Timestamp, config: dict,
             vol_window: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """One prequential pass; returns the absolute metric table and predictions."""
    schema = build_schema(names)
    kind = config["tasks"]["return"]["learner"]
    learners = {
        "B1": ZeroForecast("B1"),
        # The drift baseline. Every positive return result so far appeared only
        # in the trending second half, so beating B1 alone could be nothing
        # more than learning "gold goes up". See CausalMeanForecast.
        "B0": CausalMeanForecast("B0"),
        "M1a": make_learner(kind, schema, config, "M1a"),
        "SGD": make_learner("sgd", schema, config, "SGD"),
    }
    result = run_prequential(
        frame=frame, learners=learners, feature_names=names, horizon=horizon,
        eval_start=eval_start, vol_window=vol_window,
        clip_sigma=config["features"]["winsorize_sigma"],
        learn_from={n: frame.index[0] for n in learners},
        scale_target=True,
        builder=OnlineFeatureBuilder(names, vol_window=vol_window),
    )
    predictions = result.predictions
    y = predictions["y_true"]

    rows = []
    for name in result.config_names:
        err = y - predictions[name]
        dm = inference.diebold_mariano(err, y - predictions["B1"])
        dm0 = inference.diebold_mariano(err, y - predictions["B0"])
        rows.append({
            "model": name,
            "MAE (%)": 100.0 * float(err.abs().mean()),
            "RMSE (%)": 100.0 * float(np.sqrt((err ** 2).mean())),
            "R2": 1.0 - float((err ** 2).sum()) / float(((y - y.mean()) ** 2).sum()),
            "p vs B1": np.nan if name == "B1" else dm["p_value"],
            # Signed: negative mean difference means this model beats the drift.
            "beats B0": (np.nan if name in ("B0", "B1")
                         else float(dm0["mean_diff"] < 0)),
            "p vs B0": np.nan if name in ("B0", "B1") else dm0["p_value"],
        })
    return pd.DataFrame(rows).set_index("model"), predictions


def halves(predictions: pd.DataFrame, name: str) -> tuple[float, float]:
    """Diebold-Mariano p-value in each half — the stability check."""
    y = predictions["y_true"]
    mid = len(predictions) // 2
    out = []
    for lo, hi in ((0, mid), (mid, len(predictions))):
        window = predictions.iloc[lo:hi]
        out.append(inference.diebold_mariano(
            window["y_true"] - window[name],
            window["y_true"] - window["B1"],
        )["p_value"])
    return out[0], out[1]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--freq", default="all",
                        choices=["all", "W-FRI", "ME", "D"])
    args = parser.parse_args()

    config = yaml.safe_load(
        (ROOT / "config/online_config.yaml").read_text(encoding="utf-8")
    )
    base = load(ROOT / config["data"]["processed_file"])
    eval_start = pd.Timestamp(config["split"]["eval_start"])
    frequencies = (["W-FRI", "ME", "D"] if args.freq == "all" else [args.freq])

    summary = []
    for freq in frequencies:
        frame = resample(base, freq)
        names = (BASE_MONTHLY if freq == "ME" else BASE) + MOMENTUM[freq]
        # vol_window scales with the frequency: 20 sessions, 20 weeks and 12
        # months are all "about a year or less of recent history", and the
        # target is divided by it, so getting this wrong rescales every label.
        vol_window = {"W-FRI": 20, "ME": 12, "D": 20}[freq]
        horizon = 1 if freq != "D" else 21

        unit = LABEL[freq]
        print(f"\n{'=' * 92}")
        print(f"  TAN SUAT {freq}  ({len(frame)} quan sat)   horizon = {horizon} "
              f"{unit}   {len(names)} feature")
        if freq == "D":
            print(f"  NHAN GOI NHAU {horizon - 1}/{horizon} {unit} "
                  "-- de so sanh, khong phai thiet ke chinh")
        else:
            print(f"  NHAN KHONG GOI NHAU (horizon = 1 {unit})")
        print("=" * 92)
        print("  feature:", ", ".join(names))

        table, predictions = evaluate(frame, names, horizon, eval_start,
                                      config, vol_window)
        n_eval = len(predictions)
        print(f"\n  {n_eval} quan sat danh gia  "
              f"{predictions.index[0].date()} -> {predictions.index[-1].date()}")
        print(table.round(4).to_string())

        rw = inference.romano_wolf_stepdown(
            predictions, [c for c in table.index if c not in ("B1", "B0")],
            baseline="B1",
            block_length=min(20, max(2, n_eval // 20)),
            n_resamples=config["metrics"]["bootstrap"]["n_resamples"],
            seed=config["output"]["random_seed"],
        )
        if not rw.empty:
            print("\n  Romano-Wolf (p_fwer la so phai doc):")
            print(rw[["dm_stat", "p_single", "p_fwer", "significant_fwer"]]
                  .round(4).to_string())

        # Check EVERY configuration, not the one with the lowest MAE. The first
        # run of this script picked the MAE winner and so tested the wrong
        # model: at weekly frequency M1a had the lower MAE while SGD was the
        # one that survived Romano-Wolf, because Diebold-Mariano weighs
        # consistency as well as size, and a smaller but steadier gain can be
        # the significant one.
        candidates = [c for c in table.index if c not in ("B1", "B0")]
        print()
        for name in candidates:
            p1, p2 = halves(predictions, name)
            p_fwer = (rw.loc[name, "p_fwer"]
                      if not rw.empty and name in rw.index else np.nan)
            print(f"  {name:<5} p_fwer={p_fwer:.4f}   "
                  f"nua dau p={p1:.4f}   nua sau p={p2:.4f}")
            summary.append({
                "freq": freq, "unit": unit, "horizon": horizon,
                "n_eval": n_eval, "model": name,
                "mae": table.loc[name, "MAE (%)"],
                "mae_B1": table.loc["B1", "MAE (%)"],
                "rmse": table.loc[name, "RMSE (%)"],
                "p_single": table.loc[name, "p vs B1"],
                "p_fwer": p_fwer, "p_half1": p1, "p_half2": p2,
                "mae_B0": table.loc["B0", "MAE (%)"],
                "p_vs_B0": table.loc[name, "p vs B0"],
                "replicates": "khong",
            })

        # --- replication on other assets, same frequency and horizon --------
        print("\n  Kiem chung tren tai san khac (cung tan suat, cung horizon):")
        for column, asset in (("silver", "bac"), ("sp500", "S&P 500")):
            if column not in base.columns:
                continue
            swapped = base.copy()
            swapped["gold_price"] = base[column]
            swapped = resample(swapped, freq)
            if (swapped["gold_price"] <= 0).any():
                print(f"    {asset:<9} bo qua (co gia <= 0)")
                continue
            other, _ = evaluate(swapped, names, horizon, eval_start,
                                config, vol_window)
            for name in candidates:
                row = other.loc[name]
                ok = (row["MAE (%)"] < other.loc["B1", "MAE (%)"]
                      and row["p vs B1"] < 0.05)
                print(f"    {asset:<9} {name:<5} MAE {row['MAE (%)']:.4f} "
                      f"vs B1 {other.loc['B1', 'MAE (%)']:.4f}  "
                      f"p={row['p vs B1']:.4f}  -> "
                      f"{'replicate' if ok else 'khong'}")
                if not ok:
                    continue
                for entry in summary:
                    if entry["freq"] == freq and entry["model"] == name:
                        hits = [] if entry["replicates"] == "khong" else \
                            entry["replicates"].split(", ")
                        entry["replicates"] = ", ".join(hits + [asset])

    # ---------------------------------------------------------------- verdict
    frame_out = pd.DataFrame(summary)
    print(f"\n\n{'=' * 92}")
    print("  TONG HOP -- doi chieu voi tieu chi dang ky TRUOC khi chay")
    print("=" * 92)
    print(frame_out.round(4).to_string(index=False))
    print("\n  Tieu chi: p_fwer < 0.05  VA  replicate tren >=1 tai san khac"
          "  VA  dung o ca hai nua")
    passed = frame_out[(frame_out["p_fwer"] < 0.05)
                       & (frame_out["p_half1"] < 0.05)
                       & (frame_out["p_half2"] < 0.05)
                       & (frame_out["replicates"] != "khong")]
    print(f"  Dat ca ba dieu kien: {len(passed)} / {len(frame_out)} cau hinh")
    if not passed.empty:
        print(passed.round(4).to_string(index=False))
    if passed.empty:
        print("  -> KET QUA AM. Khong cau hinh nao dat tieu chi.")

    # One file per frequency: a single summary file was overwritten by every
    # run, so running --freq ME after --freq W-FRI silently erased the weekly
    # result. Every experiment's output has to survive the next one.
    tag = "all" if args.freq == "all" else args.freq.replace("-", "")
    out = ROOT / "results" / f"long_horizon_{tag}.csv"
    frame_out.to_csv(out, index=False)
    print(f"\nWrote -> {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()

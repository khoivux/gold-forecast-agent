"""Round 3: if there is any skill against the historical mean, where is it?

Round 2 ended on a pattern that needed explaining. On squared error, against
the historical mean B0, five of twenty configurations had Clark-West p < 0.05
(one in twenty expected by chance), with R^2_oos up to +0.63% — the range
Campbell & Thompson (2008) call economically meaningful. But four of those
five LOST on absolute error. A forecast that wins on squared loss and loses on
absolute loss is right about a few large moves and slightly wrong about many
small ones.

That suggests a mechanism, and it is testable. The target is divided by
current volatility before learning and multiplied back after, so the model's
forecasts are largest exactly when volatility is high. If it has any genuine
information, it should show up there.

Pre-registered hypothesis, written before running:

    H3  The loss differential (model minus B0) is more negative — the model
        better — in the top tercile of volatility measured at forecast time
        than in the bottom tercile.

If H3 holds, the natural forecaster follows from it: use the model when
volatility is high and the historical mean otherwise. The tercile cut-offs are
estimated from PAST volatility only (an expanding quantile up to t-1), so the
gate cannot see the future.

Success criterion for the gated forecaster is the same as round 2: beat B0 with
p_fwer < 0.05, hold in both halves, replicate on another asset.

    python experiments/where_is_the_signal.py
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
from experiments.beat_the_mean import ASSETS, designs, run         # noqa: E402
from experiments.long_horizon import resample                      # noqa: E402
from metrics import inference                                      # noqa: E402

MODELS = ("M1a", "SGD")
MIN_HISTORY = 250       # sessions of volatility before a quantile is trusted


def causal_vol(daily_prices: pd.Series, index: pd.DatetimeIndex) -> pd.Series:
    """20-session realised volatility known at each forecast date.

    Computed on DAILY prices whatever the forecast frequency, then read off at
    each forecast timestamp with an as-of lookup, so a weekly or monthly
    forecast is gated on the volatility that was observable when it was made.
    """
    rets = np.log(daily_prices).diff()
    rv = rets.rolling(20).std()
    return rv.reindex(index, method="ffill")


def causal_tercile(vol: pd.Series, daily_rv: pd.Series) -> pd.Series:
    """0 / 1 / 2 by the tercile of PAST daily volatility. -1 if history is short.

    Each cut-off is the quantile of every daily volatility observed strictly
    before the forecast date. Using the full-sample terciles would tell the
    gate in 2009 where the 2020 spike sits, which is exactly the look-ahead the
    rest of this project is built to avoid.

    The first version took the quantile over past FORECAST dates only. Those
    start in 2009, so the first 250 evaluation sessions had no tercile at all,
    and the monthly design — 213 forecasts in total — never got one. The daily
    history runs from 2003, so with it the gate is defined from the first
    evaluation session at every frequency.
    """
    hist = daily_rv.dropna()
    hist_idx = hist.index.to_numpy()
    hist_val = hist.to_numpy(dtype=float)
    values = vol.to_numpy(dtype=float)
    out = np.full(len(values), -1, dtype=int)
    for t, ts in enumerate(vol.index):
        past = hist_val[hist_idx < np.datetime64(ts)]
        if past.size < MIN_HISTORY or not np.isfinite(values[t]):
            continue
        lo, hi = np.quantile(past, [1 / 3, 2 / 3])
        out[t] = 0 if values[t] <= lo else (2 if values[t] > hi else 1)
    return pd.Series(out, index=vol.index, name="tercile")


def daily_rv(prices: pd.Series) -> pd.Series:
    return np.log(prices).diff().rolling(20).std()


def by_tercile(pred: pd.DataFrame, terciles: pd.Series, name: str,
               lag: int) -> list[dict]:
    rows = []
    y = pred["y_true"]
    for t, label in ((0, "thap"), (1, "giua"), (2, "cao")):
        mask = (terciles == t).to_numpy()
        if mask.sum() < 20:
            continue
        w = pred.loc[mask]
        e_m, e_0 = w["y_true"] - w[name], w["y_true"] - w["B0"]
        dm_abs = inference.diebold_mariano(e_m, e_0, lag)
        rows.append({
            "tercile": label, "n": int(mask.sum()),
            "d_abs": float((e_m.abs() - e_0.abs()).mean()) * 1e4,
            "d_sq": float((e_m ** 2 - e_0 ** 2).mean()) * 1e6,
            "r2oos_vs_B0": 100.0 * inference.r2_oos_vs(
                w["y_true"].to_numpy(), w["B0"].to_numpy(), w[name].to_numpy()),
            "dm_abs_p": dm_abs["p_value"],
            "cw_p": inference.clark_west(
                w["y_true"].to_numpy(), w["B0"].to_numpy(),
                w[name].to_numpy(), lag)["p_value"],
        })
    return rows


def trimmed_r2(pred: pd.DataFrame, terciles: pd.Series, name: str,
               drop_share: float) -> float:
    """R^2_oos vs B0 in the high tercile after removing the largest |y|.

    R^2_oos on returns is notoriously driven by a handful of extreme sessions,
    and the high-volatility tercile is exactly where they live. If the effect
    disappears when the top 1-2% of moves are removed, it is a statement about
    a few crisis days, not a forecasting skill.
    """
    w = pred.loc[(terciles == 2).to_numpy()]
    if len(w) < 50:
        return float("nan")
    cut = w["y_true"].abs().quantile(1.0 - drop_share)
    w = w[w["y_true"].abs() <= cut]
    return 100.0 * inference.r2_oos_vs(
        w["y_true"].to_numpy(), w["B0"].to_numpy(), w[name].to_numpy())


def gated(pred: pd.DataFrame, terciles: pd.Series, name: str) -> pd.Series:
    """Model forecast in the top volatility tercile, historical mean otherwise."""
    use_model = (terciles == 2).to_numpy()
    return pd.Series(np.where(use_model, pred[name], pred["B0"]),
                     index=pred.index, name=f"G-{name}")


def main() -> None:
    config = yaml.safe_load(
        (ROOT / "config/online_config.yaml").read_text(encoding="utf-8"))
    base = load(ROOT / config["data"]["processed_file"])
    eval_start = pd.Timestamp(config["split"]["eval_start"])
    lag0 = config["metrics"]["diebold_mariano"]["newey_west_lag"]

    tercile_rows, gate_rows = [], []
    for freq, horizon, names, vol_window, label in designs(config):
        if label == "tuan h=1":
            continue    # round 2 showed nothing on squared loss there
        lag = max(lag0, horizon)
        print(f"\n{'#' * 96}\n#  {label}\n{'#' * 96}")

        per_asset = {}
        for column, asset in ASSETS:
            frame = base.copy()
            frame["gold_price"] = base[column]
            frame = resample(frame, freq)
            pred = run(frame, names, horizon, vol_window, eval_start, config)
            vol = causal_vol(base[column], pred.index)
            terc = causal_tercile(vol, daily_rv(base[column]))
            per_asset[asset] = (pred, terc)

            # Save the predictions: round 2 did not, and every follow-up
            # question about it would have needed a full rerun.
            tag = f"{label.replace(' ', '_').replace('=', '')}_{column}"
            pred.assign(vol=vol, tercile=terc).to_csv(
                ROOT / "results" / f"signal_pred_{tag}.csv")

            if asset != "vang":
                continue
            for name in MODELS:
                rows = by_tercile(pred, terc, name, lag)
                print(f"\n  {asset} {name} -- theo tercile bien dong "
                      "(d < 0 nghia la model TOT HON B0)")
                print(f"  {'tercile':<6} {'n':>5} {'d_abs(bp)':>10} "
                      f"{'d_sq(1e-6)':>11} {'R2oos%':>8} {'DM p':>7} {'CW p':>7}")
                for r in rows:
                    print(f"  {r['tercile']:<6} {r['n']:>5} {r['d_abs']:>10.3f} "
                          f"{r['d_sq']:>11.3f} {r['r2oos_vs_B0']:>8.3f} "
                          f"{r['dm_abs_p']:>7.4f} {r['cw_p']:>7.4f}")
                    tercile_rows.append({"design": label, "model": name, **r})
                full = next((r["r2oos_vs_B0"] for r in rows
                             if r["tercile"] == "cao"), float("nan"))
                t1 = trimmed_r2(pred, terc, name, 0.01)
                t2 = trimmed_r2(pred, terc, name, 0.02)
                print(f"  tercile cao R2oos: day du {full:+.3f}%   bo 1% "
                      f"|y| lon nhat {t1:+.3f}%   bo 2% {t2:+.3f}%")
                for r in tercile_rows[-len(rows):]:
                    if r["tercile"] == "cao":
                        r["r2_trim1"], r["r2_trim2"] = t1, t2

        # ---- the gated forecaster, on all three assets ----------------------
        print(f"\n  Bo du bao CO CONG: model khi bien dong cao, B0 khi khong")
        for name in MODELS:
            for asset, (pred, terc) in per_asset.items():
                g = gated(pred, terc, name)
                valid = (terc >= 0).to_numpy()
                y = pred["y_true"].to_numpy()[valid]
                f0 = pred["B0"].to_numpy()[valid]
                fg = g.to_numpy()[valid]
                dm = inference.diebold_mariano(pd.Series(y - fg),
                                               pd.Series(y - f0), lag)
                cw = inference.clark_west(y, f0, fg, lag)
                mid = len(y) // 2
                halves = [inference.diebold_mariano(
                    pd.Series(y[a:b] - fg[a:b]), pd.Series(y[a:b] - f0[a:b]),
                    lag)["p_value"] for a, b in ((0, mid), (mid, len(y)))]
                row = {
                    "design": label, "model": f"G-{name}", "asset": asset,
                    "n": int(valid.sum()),
                    "mae": 100 * float(np.mean(np.abs(y - fg))),
                    "mae_B0": 100 * float(np.mean(np.abs(y - f0))),
                    "r2oos_vs_B0": 100 * inference.r2_oos_vs(y, f0, fg),
                    "dm_p": dm["p_value"], "dm_wins": bool(dm["mean_diff"] < 0),
                    "cw_p": cw["p_value"],
                    "p_half1": halves[0], "p_half2": halves[1],
                }
                gate_rows.append(row)
                print(f"    {asset:<8} G-{name:<4} MAE {row['mae']:.4f} vs B0 "
                      f"{row['mae_B0']:.4f}  R2oos {row['r2oos_vs_B0']:+.3f}%  "
                      f"DM p {row['dm_p']:.4f}{' thang' if row['dm_wins'] else ' thua '}"
                      f"  CW p {row['cw_p']:.4f}")

        # Family-wise control on squared loss, gold, this design's gates.
        gold_pred, gold_terc = per_asset["vang"]
        valid = (gold_terc >= 0).to_numpy()
        fam = gold_pred.loc[valid, ["y_true", "B0"]].copy()
        for name in MODELS:
            fam[f"G-{name}"] = gated(gold_pred, gold_terc, name)[valid]
        rw = inference.romano_wolf_stepdown(
            fam, [f"G-{m}" for m in MODELS], baseline="B0",
            block_length=min(20, max(2, len(fam) // 20)),
            n_resamples=config["metrics"]["bootstrap"]["n_resamples"],
            seed=config["output"]["random_seed"], loss="sq",
        )
        print("\n  Romano-Wolf tren LOSS BINH PHUONG, vang, bo co cong:")
        print(rw.round(4).to_string() if not rw.empty else "  (none)")
        for row in gate_rows:
            if (row["design"] == label and row["asset"] == "vang"
                    and not rw.empty and row["model"] in rw.index):
                row["p_fwer_sq"] = rw.loc[row["model"], "p_fwer"]

    terc = pd.DataFrame(tercile_rows)
    gate = pd.DataFrame(gate_rows)
    terc.to_csv(ROOT / "results" / "signal_by_tercile.csv", index=False)
    gate.to_csv(ROOT / "results" / "signal_gated.csv", index=False)

    # ---- verdict on H3 -------------------------------------------------------
    print(f"\n\n{'=' * 96}\n  KET LUAN H3\n{'=' * 96}")
    for (design, model), grp in terc.groupby(["design", "model"]):
        g = grp.set_index("tercile")
        if not {"thap", "cao"} <= set(g.index):
            continue
        holds = g.loc["cao", "d_sq"] < g.loc["thap", "d_sq"]
        print(f"  {design:<10} {model:<4} d_sq thap {g.loc['thap', 'd_sq']:+8.3f}  "
              f"cao {g.loc['cao', 'd_sq']:+8.3f}  -> "
              f"{'H3 DUNG' if holds else 'H3 SAI'}")

    gold = gate[gate["asset"] == "vang"]
    passed = []
    for _, row in gold.iterrows():
        others = gate[(gate["design"] == row["design"])
                      & (gate["model"] == row["model"])
                      & (gate["asset"] != "vang")]
        replicated = others[others["dm_wins"] & (others["dm_p"] < 0.05)]
        ok = (row["dm_wins"] and row["dm_p"] < 0.05
              and row["p_half1"] < 0.10 and row["p_half2"] < 0.10
              and not replicated.empty)
        if ok:
            passed.append(row)
    print(f"\n  Bo du bao co cong dat tieu chi: {len(passed)} / {len(gold)}")
    print("  (tieu chi: thang B0 tren MAE p<0.05, hai nua p<0.10, replicate)")
    print("\nWrote -> results/signal_by_tercile.csv, results/signal_gated.csv, "
          "results/signal_pred_*.csv")


if __name__ == "__main__":
    main()

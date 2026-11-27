"""Round 27: does option-implied gold volatility (CBOE GVZ) improve the volatility task?

The literature's strongest volatility predictors beyond HAR come from options
(Vidal & Kristjanpoller 2020; Nguyen et al. 2019's variance risk premium).
GVZ is CBOE's model-free 30-day implied volatility of gold, free from 2009-09.
Range-based estimators were the other candidate, but Yahoo's GC=F high/low
fail a cross-check against Risk Lab until 2021 (flat bars, impossible bars,
Garman-Klass at 30-75% of 5-minute RV), so they were excluded before any model
was fitted (results/preregistration.log, round 27).

Two dimensionless inputs, set to 0 before GVZ exists and lagged one day:

    gvzr = ln(GVZ / 100 / sqrt(252)) - ln sd20   implied vs trailing realized
    gvzd = ln GVZ_t - ln GVZ_{t-5}                 5-session change

The project's own volatility label is unchanged. M2-31 is the current M2 with
the two inputs added; its GVZ weights start at the pretrain fit (zero, since
the inputs are zero then) and are learned online. HAR-log and HAR-log + GVZ are
OLS on an expanding window, the latter on rows where GVZ exists. Evaluation
starts 2011 so HAR + GVZ has at least a year of data.

    python experiments/gvz_volatility.py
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
from continual.drift import build_controller                       # noqa: E402
from core.prequential import run_prequential                       # noqa: E402
from core.pretrain import build_pretrain_matrix, fit_batch_linear  # noqa: E402
from data_io.align import load                                     # noqa: E402
from experiments.compare_har import H, expanding_ols, har_rows, qlike  # noqa: E402
from experiments.regime_library import task_setup                  # noqa: E402
from features.online_features import OnlineFeatureBuilder          # noqa: E402
from learners.base import CausalMeanForecast, ZeroForecast         # noqa: E402
from learners.calibration import ShrinkageCalibrator                # noqa: E402
from learners.online import build_schema, make_learner, seed_linear_weights  # noqa: E402

GVZ_SERIES = ("gvzr", "gvzd")
GVZ_FEATURES = [f"{s}_level" for s in GVZ_SERIES]
EVAL_FROM = pd.Timestamp("2011-01-01")


def add_gvz(frame: pd.DataFrame) -> pd.DataFrame:
    gvz = pd.read_csv(ROOT / "data" / "raw" / "gvz.csv", index_col=0, parse_dates=True).iloc[:, 0]
    gvz = gvz.sort_index()
    prev = gvz.asof(frame.index - pd.Timedelta(days=1))      # known by the previous calendar day
    prev.index = frame.index
    r = np.log(frame["gold_price"]).diff()
    sd20 = r.rolling(20).std(ddof=1)
    lg = np.log(prev)
    out = frame.copy()
    out["gvz_raw"] = prev
    out["gvzr"] = (lg - np.log(100 * np.sqrt(252)) - np.log(sd20)).fillna(0.0)
    out["gvzd"] = (lg - lg.shift(5)).fillna(0.0)
    return out


def builder_for(names, vw):
    base = OnlineFeatureBuilder._infer_series([n for n in names if n not in GVZ_FEATURES])
    extra = tuple(s for s in GVZ_SERIES if f"{s}_level" in names)
    return OnlineFeatureBuilder(names, vol_window=vw, series=base + extra)


def m2_pass(frame, names, cfg, config, target_fn, base=False):
    vw, clip = cfg["target"]["vol_window"], cfg["features"]["winsorize_sigma"]
    pre_end, eval_start = pd.Timestamp(cfg["split"]["pretrain_end"]), pd.Timestamp(cfg["split"]["eval_start"])
    x, y = build_pretrain_matrix(frame, names, pre_end, horizon=H, vol_window=vw, clip_sigma=clip,
                                 builder=builder_for(names, vw), scale_target=False, target_fn=target_fn)
    inner = make_learner("sgd", build_schema(names), cfg, "M2")
    coef, intercept = fit_batch_linear(x, y, cfg["learner"]["huber_delta"])
    seed_linear_weights(inner, coef, intercept)
    m2 = ShrinkageCalibrator(inner, alpha=float(cfg["tasks"]["volatility"]["calibration_alpha"]), name="M2")
    learners, learn_from = {"M2": m2}, {"M2": eval_start}
    if base:
        learners.update({"B1": ZeroForecast("B1"), "B0": CausalMeanForecast("B0")})
        learn_from.update({"B1": frame.index[0], "B0": frame.index[0]})
    pre = frame[frame.index <= pre_end]
    raw = np.array([target_fn(pre, j, j + H) for j in range(len(pre) - H)])
    controllers = ({"M2": build_controller(config, len(names), float(3 * np.std(raw)))}
                   if config.get("drift", {}).get("enabled") else {})
    res = run_prequential(frame=frame, learners=learners, feature_names=names, horizon=H,
                          eval_start=eval_start, vol_window=vw, clip_sigma=clip, learn_from=learn_from,
                          scale_target=False, target_fn=target_fn, builder=builder_for(names, vw),
                          drift_controllers=controllers)
    return res.predictions


def har_gvz(frame, positions):
    """HAR-log (round 20) and HAR-log + GVZ, OLS on an expanding window, same label."""
    rows = har_rows(frame["gold_price"].to_numpy(dtype=float))
    base = expanding_ols(rows, positions)["HAR-log"]
    lg = np.log(frame["gvz_raw"].to_numpy())
    gd = frame["gvzd"].to_numpy()
    k = 6
    xtx, xty, cnt = np.zeros((k, k)), np.zeros(k), 0
    out = {}
    targets = set(positions)
    for i in sorted(rows):
        j = i - H
        if j in rows and "y" in rows[j] and np.isfinite(lg[j]):
            x = np.r_[rows[j]["x_log"], lg[j] - np.log(100 * np.sqrt(252)), gd[j]]
            xtx += np.outer(x, x)
            xty += x * rows[j]["y_log"]
            cnt += 1
        if i in targets and cnt >= 250 and np.isfinite(lg[i]):
            x = np.r_[rows[i]["x_log"], lg[i] - np.log(100 * np.sqrt(252)), gd[i]]
            beta = np.linalg.solve(xtx + 1e-10 * np.eye(k), xty)
            out[i] = float(x @ beta) - np.log(rows[i]["sd20"])
    return base, out, rows


def main() -> None:
    config = yaml.safe_load((ROOT / "config/online_config.yaml").read_text(encoding="utf-8"))
    cfg, names29, _, target_fn, _, _ = task_setup("volatility", config)
    frame = add_gvz(load(ROOT / config["data"]["processed_file"]))
    first_gvz = frame.index[frame["gvz_raw"].notna()][0].date()
    print(f"Khung: {len(frame)} phien; GVZ co tu {first_gvz}")

    p29 = m2_pass(frame, names29, cfg, config, target_fn, base=True)
    p31 = m2_pass(frame, names29 + GVZ_FEATURES, cfg, config, target_fn)
    pred = p29[["y_true", "B1", "B0", "M2"]].rename(columns={"M2": "M2-29"}).join(
        p31[["M2"]].rename(columns={"M2": "M2-31"}))
    pos = frame.index.get_indexer(pred.index)
    har, hgvz, rows = har_gvz(frame, pos)
    pred["HAR-log"] = [har.get(p, np.nan) for p in pos]
    pred["HAR+GVZ"] = [hgvz.get(p, np.nan) for p in pos]
    pred = pred[pred.index >= EVAL_FROM].dropna()
    y = pred["y_true"].to_numpy()
    sd20 = np.array([rows[p]["sd20"] for p in frame.index.get_indexer(pred.index)])
    rv = (sd20 * np.exp(y)) ** 2
    lag = 5
    print(f"Danh gia {pred.index[0].date()} -> {pred.index[-1].date()}, {len(y)} phien\n")
    losses, out = {}, []
    b1_mae = np.mean(np.abs(y - pred["B1"].to_numpy()))
    print(f"  {'':<9} {'MAE':>7} {'/B1':>6} {'RMSE':>7} {'QLIKE hc':>9}")
    for arm in ("B1", "B0", "HAR-log", "HAR+GVZ", "M2-29", "M2-31"):
        f = pred[arm].to_numpy()
        e = y - f
        fv = (sd20 * np.exp(f)) ** 2
        c = pd.Series(rv / fv).expanding().mean().shift(H).fillna(1.0).to_numpy()
        losses[arm] = {"abs": np.abs(e), "sq": e ** 2, "qlike": qlike(rv, fv * c)}
        row = {"model": arm, "mae": float(np.mean(np.abs(e))), "rmse": float(np.sqrt(np.mean(e ** 2))),
               "qlike_c": float(np.mean(losses[arm]["qlike"])), "mae_vs_b1": float(np.mean(np.abs(e)) / b1_mae)}
        out.append(row)
        print(f"  {arm:<9} {row['mae']:7.4f} {row['mae_vs_b1']:6.3f} {row['rmse']:7.4f} {row['qlike_c']:9.4f}")
    tests = []
    for a, b in (("M2-31", "M2-29"), ("HAR+GVZ", "HAR-log"), ("M2-31", "HAR+GVZ"), ("M2-29", "HAR-log")):
        t = {"a": a, "b": b}
        for loss in ("abs", "sq", "qlike"):
            t[f"gain_{loss}"] = 1 - losses[a][loss].mean() / losses[b][loss].mean()
            t[f"p_{loss}"] = L.hac_dm(losses[a][loss], losses[b][loss], lag)
        tests.append(t)
        print(f"  {a:>8} vs {b:<8} MAE {100 * t['gain_abs']:+6.2f}% (p={t['p_abs']:.4f})  "
              f"MSE {100 * t['gain_sq']:+6.2f}% (p={t['p_sq']:.4f})  QLIKE {100 * t['gain_qlike']:+6.2f}% "
              f"(p={t['p_qlike']:.4f})")
    t = tests[0]
    ok = t["gain_abs"] > 0 and t["p_abs"] < 0.05 and not (t["gain_sq"] < 0 and t["p_sq"] < 0.05)
    print(f"\n  => CHINH (M2-31 vs M2-29): {'GVZ GIUP M2 -- dat tieu chi' if ok else 'KHONG dat tieu chi'}")
    pd.DataFrame(out).to_csv(ROOT / "results" / "gvz_volatility.csv", index=False)
    pd.DataFrame(tests).to_csv(ROOT / "results" / "gvz_volatility_dm.csv", index=False)
    print("Wrote -> results/gvz_volatility.csv, results/gvz_volatility_dm.csv")


if __name__ == "__main__":
    main()

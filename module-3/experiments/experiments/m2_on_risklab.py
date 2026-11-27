"""Round 24: the full M2 architecture on the literature's data (Risk Lab 5-minute RV).

Round 21 ran only the M2 *recipe* on three HAR inputs. This runs M2 as the
project configures it — 29 features, SGD (eta 0.001), Polyak 0.98, online
shrinkage calibration 0.99, Huber seed on 2003-2008, drift detection — inside
the project's own prequential loop, on a label built from Risk Lab realized
variance in M2's dimensionless form:

    y_h = ln(mean v over t+1..t+h) - ln(mean v over t-21..t)

The second term is known at t, so errors equal those on round 21's label and
the two rounds' tables are directly comparable. Arms:

    B1 (= 0, the 22-day average persists), RW_h, B0, HAR (OLS, as round 21),
    M2-29   the current M2 with its own 29 features (built from daily returns),
    M2-32   the same plus three Risk Lab inputs (ln v_t/v22, ln v5/v22, ln v22),
    RLS-32  recursive least squares on the 32 inputs, scaling frozen from 2009.

h = 5 is primary, h = 1 and 22 are reported. Criteria were logged first.

    python experiments/m2_on_risklab.py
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
from experiments.regime_library import task_setup                  # noqa: E402
from features.online_features import OnlineFeatureBuilder          # noqa: E402
from learners.base import CausalMeanForecast, ZeroForecast         # noqa: E402
from learners.calibration import ShrinkageCalibrator                # noqa: E402
from learners.online import (RLSLearner, build_schema, make_learner,  # noqa: E402
                             seed_linear_weights)

RV_SERIES = ("rlvd", "rlvw", "rlvm")
RV_FEATURES = [f"{s}_level" for s in RV_SERIES]
EVAL_START, FREEZE = pd.Timestamp("2009-01-01"), pd.Timestamp("2009-01-01")


def joined_frame(config, column: str = "rv5") -> tuple[pd.DataFrame, int]:
    frame = load(ROOT / config["data"]["processed_file"])
    L.load_table()                                   # makes sure the Risk Lab file exists
    rl = pd.read_csv(ROOT / "data" / "raw" / "risklab_gc.csv", index_col=0, parse_dates=True)
    rl = rl[rl[column] > 0]
    frame = frame[frame.index <= rl.index[-1]]
    keep = frame.index.isin(rl.index)
    dropped = int((~keep).sum())
    frame = frame[keep].copy()
    v = (rl[column] ** 2 / 252.0).reindex(frame.index)
    frame["rl_v"] = v
    frame["rlvm"] = np.log(v.rolling(22).mean())
    frame["rlvd"] = np.log(v) - frame["rlvm"]
    frame["rlvw"] = np.log(v.rolling(5).mean()) - frame["rlvm"]
    frame = frame.dropna(subset=list(RV_SERIES))
    return frame, dropped


def make_target(h):
    def target(frame, emit, _mature):
        v = frame["rl_v"].to_numpy(dtype=float)
        if emit < 21 or emit + h >= len(v):
            return 0.0
        return float(np.log(v[emit + 1:emit + 1 + h].mean()) - np.log(v[emit - 21:emit + 1].mean()))
    return target


def builder_for(names, vol_window):
    base = OnlineFeatureBuilder._infer_series([n for n in names if n not in RV_FEATURES])
    extra = tuple(s for s in RV_SERIES if f"{s}_level" in names)
    return OnlineFeatureBuilder(names, vol_window=vol_window, series=base + extra)


def one_pass(frame, names, h, cfg, config, arms, freeze=None):
    """One prequential pass; ``arms`` picks which learners to build on ``names``."""
    target_fn = make_target(h)
    vw, clip = cfg["target"]["vol_window"], cfg["features"]["winsorize_sigma"]
    pre_end = pd.Timestamp(cfg["split"]["pretrain_end"])
    x, y = build_pretrain_matrix(frame, names, pre_end, horizon=h, vol_window=vw, clip_sigma=clip,
                                 builder=builder_for(names, vw), scale_target=False,
                                 target_fn=target_fn)
    learners, learn_from, controllers = {}, {}, {}
    if "base" in arms:
        learners.update({"B1": ZeroForecast("B1"), "B0": CausalMeanForecast("B0")})
        learn_from.update({"B1": frame.index[0], "B0": frame.index[0]})
    if "M2" in arms:
        inner = make_learner("sgd", build_schema(names), cfg, arms["M2"])
        coef, intercept = fit_batch_linear(x, y, cfg["learner"]["huber_delta"])
        seed_linear_weights(inner, coef, intercept)
        learners[arms["M2"]] = ShrinkageCalibrator(
            inner, alpha=float(cfg["tasks"]["volatility"]["calibration_alpha"]), name=arms["M2"])
        learn_from[arms["M2"]] = EVAL_START
        pre = frame[frame.index <= pre_end]
        raw = np.array([target_fn(pre, j, j + h) for j in range(len(pre) - h)])
        if config.get("drift", {}).get("enabled"):
            controllers[arms["M2"]] = build_controller(config, len(names), float(3 * np.std(raw)))
    if "RLS" in arms:
        rls = RLSLearner(arms["RLS"], len(names))
        rls.seed_batch(x, y)
        learners[arms["RLS"]], learn_from[arms["RLS"]] = rls, EVAL_START
    result = run_prequential(
        frame=frame, learners=learners, feature_names=names, horizon=h, eval_start=EVAL_START,
        vol_window=vw, clip_sigma=clip, learn_from=learn_from, scale_target=False,
        target_fn=target_fn, builder=builder_for(names, vw), drift_controllers=controllers,
        freeze_scaling_after=freeze)
    return result.predictions


def main() -> None:
    config = yaml.safe_load((ROOT / "config/online_config.yaml").read_text(encoding="utf-8"))
    cfg, names29, _, _, _, _ = task_setup("volatility", config)
    names32 = names29 + RV_FEATURES
    frame, dropped = joined_frame(config)
    print(f"Khung ghep: {len(frame)} phien {frame.index[0].date()} -> {frame.index[-1].date()} "
          f"(bo {dropped} ngay khong co Risk Lab)")

    rows, tests = [], []
    for h in (5, 1, 22):
        p29 = one_pass(frame, names29, h, cfg, config, {"base": 1, "M2": "M2-29"})
        p32 = one_pass(frame, names32, h, cfg, config, {"M2": "M2-32"})
        r32 = one_pass(frame, names32, h, cfg, config, {"RLS": "RLS-32"}, freeze=FREEZE)
        pred = p29[["y_true", "B1", "B0", "M2-29"]].join(p32[["M2-32"]]).join(r32[["RLS-32"]])

        # HAR and RW_h on the same sessions, from the Risk Lab columns of the frame.
        lv22 = frame["rlvm"].to_numpy()
        lv = {1: frame["rlvd"].to_numpy() + lv22, 5: frame["rlvw"].to_numpy() + lv22, 22: lv22}
        y_abs = np.full(len(frame), np.nan)
        v = frame["rl_v"].to_numpy()
        for i in range(len(frame) - h):
            y_abs[i] = np.log(v[i + 1:i + 1 + h].mean())
        mask = (frame.index >= EVAL_START) & np.isfinite(y_abs)
        x_har = np.column_stack([np.ones(len(frame)), lv[1], lv[5], lv22])
        har = L.ols_expanding(x_har, y_abs, h, mask) - lv22
        extra = pd.DataFrame({"HAR": har, f"RW_{h}": lv[h] - lv22}, index=frame.index)
        pred = pred.join(extra, how="inner").dropna()

        y = pred["y_true"].to_numpy()
        rv = np.exp(y + frame["rlvm"].reindex(pred.index).to_numpy())
        lag = max(5, h)
        losses = {}
        for arm in ["B1", f"RW_{h}", "B0", "HAR", "M2-29", "M2-32", "RLS-32"]:
            f = pred[arm].to_numpy()
            e = y - f
            fv = np.exp(f + frame["rlvm"].reindex(pred.index).to_numpy())
            c = pd.Series(rv / fv).expanding().mean().shift(h).fillna(1.0).to_numpy()
            q = rv / (fv * c)
            losses[arm] = {"sq": e ** 2, "abs": np.abs(e), "qlike": q - np.log(q) - 1}
            rows.append({"h": h, "model": arm, "n": len(y), "mse": float(np.mean(e ** 2)),
                         "mae": float(np.mean(np.abs(e))), "qlike": float(np.mean(losses[arm]["qlike"]))})
        for a, b in (("M2-32", "HAR"), ("M2-29", "HAR"), ("RLS-32", "HAR"), ("M2-32", "M2-29"),
                     ("RLS-32", "M2-32")):
            line = {"h": h, "a": a, "b": b}
            for loss in ("sq", "qlike", "abs"):
                line[f"gain_{loss}"] = 1 - losses[a][loss].mean() / losses[b][loss].mean()
                line[f"p_{loss}"] = L.hac_dm(losses[a][loss], losses[b][loss], lag)
            both = line["p_sq"] < 0.05 and line["p_qlike"] < 0.05
            line["verdict"] = ("thang" if both and line["gain_sq"] > 0 and line["gain_qlike"] > 0 else
                               "thua" if both and line["gain_sq"] < 0 and line["gain_qlike"] < 0 else
                               "ngang")
            tests.append(line)

        res = pd.DataFrame([r for r in rows if r["h"] == h]).set_index("model")
        print(f"\nh = {h}  ({len(y)} phien danh gia {pred.index[0].date()} -> {pred.index[-1].date()})")
        print(f"  {'':<8} {'MSE':>7} {'MAE':>7} {'QLIKE':>7} {'MSE/B1':>7}")
        for m, x in res.iterrows():
            print(f"  {m:<8} {x.mse:7.4f} {x.mae:7.4f} {x.qlike:7.4f} {x.mse / res.loc['B1', 'mse']:7.3f}")
        for t in [t for t in tests if t["h"] == h]:
            print(f"  {t['a']:>6} vs {t['b']:<6} MSE {100 * t['gain_sq']:+6.2f}% (p={t['p_sq']:.4f})  "
                  f"QLIKE {100 * t['gain_qlike']:+6.2f}% (p={t['p_qlike']:.4f})  "
                  f"MAE {100 * t['gain_abs']:+6.2f}% (p={t['p_abs']:.4f}) -> {t['verdict']}")
        if h == 5:
            cand = res.loc[["HAR", "M2-29", "M2-32", "RLS-32"], "mse"].sort_values()
            first, second = cand.index[0], cand.index[1]
            p = L.hac_dm(losses[first]["sq"], losses[second]["sq"], lag)
            print(f"  Tot nhat theo MSE: {first} (hang nhi {second}, p={p:.4f}) -> "
                  f"{first if p < 0.05 else 'nhom ngang nhau: ' + first + ', ' + second}")
            tests.append({"h": 5, "a": first, "b": second, "best_p": p})

    pd.DataFrame(rows).to_csv(ROOT / "results" / "m2_on_risklab.csv", index=False)
    pd.DataFrame(tests).to_csv(ROOT / "results" / "m2_on_risklab_dm.csv", index=False)
    print("\nWrote -> results/m2_on_risklab.csv, results/m2_on_risklab_dm.csv")


if __name__ == "__main__":
    main()

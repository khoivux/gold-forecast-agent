"""Round 8: replicate round 6b on assets the volatility task has never seen.

The strongest continual-learning result so far is round 6b: recalling an
archived regime model beat the identical learner without the library, on gold
(p = 0.0115) and silver (p = 0.0273), and an inert control ruled out the
competing explanation. Its weakness is plain: one recall per asset, and on the
two fresh assets of round 7 (platinum, palladium) it never triggered, so it has
never been replicated anywhere.

The cleanest next step is not a new design. It is the SAME design, unchanged,
run on enough new assets that it has a chance to engage. Volatility regimes
are a property of every traded market, so if recalling a past regime's model
is genuinely useful it should transfer.

Seven assets that have never been through the volatility task:

    copper  HG=F     S&P 500        natural gas  NG=F     corn  ZC=F
    wheat   ZW=F     soybeans ZS=F  coffee  KC=F

Arms, identical learner, features, calibration and detector:

    NR      no reaction to drift                        (control)
    LIB     EXACTLY round 6: consult on drift only, 60-session window,
            recall if better by 2%
    LIB-S   consult every 63 sessions and on drift, 250-session window,
            recall only if a one-sided Diebold-Mariano test gives p < 0.05.
            This targets round 7's failure, where a fixed 2% margin sat far
            inside the noise of a 60-session MAE and the library swung
            between two models almost every quarter.

=============================================================================
PRE-REGISTRATION — committed before the first run.
=============================================================================
Volatility task, h=5, evaluation 2009 onward.

PRIMARY — replication of round 6b with LIB unchanged:
    Let E be the set of assets on which LIB recalls at least once.
    If |E| < 3: "not engaged — replication not possible", reported as such.
    Otherwise SUCCESS iff
        LIB has lower MAE than NR on at least ceil(2/3 * |E|) assets in E,
        AND at least 2 assets in E have LIB beating NR with DM p < 0.05.

SECONDARY — LIB-S:
    SUCCESS iff LIB-S beats NR with DM p < 0.05 on at least 3 of 7 assets,
    AND LIB-S has MAE no higher than NR on at least 5 of 7 (it must not do
    the damage that round 7's scheduled library did).
=============================================================================

    python experiments/regime_library_replicate.py
"""

from __future__ import annotations

import math
import sys
import warnings
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")

from continual.drift import build_controller                       # noqa: E402
from core.prequential import run_prequential                       # noqa: E402
from data_io.align import load                                     # noqa: E402
from experiments.holdout_assets import holdout_series              # noqa: E402
from experiments.regime_library import HORIZON, task_setup         # noqa: E402
from experiments.regime_library_control import error_scale         # noqa: E402
from experiments.run_experiment import build_learners              # noqa: E402
from features.online_features import OnlineFeatureBuilder          # noqa: E402
from learners.base import IgnoreDrift                              # noqa: E402
from learners.calibration import ShrinkageCalibrator               # noqa: E402
from learners.online import build_schema, make_learner, seed_linear_weights  # noqa: E402
from learners.regime_pool import RegimeLibraryLearner              # noqa: E402
from metrics import inference                                      # noqa: E402

FRESH = (("HG=F", "copper", "dong"),
         (None, "sp500", "S&P 500"),
         ("NG=F", "natgas", "khi tu nhien"),
         ("ZC=F", "corn", "ngo"),
         ("ZW=F", "wheat", "lua mi"),
         ("ZS=F", "soybean", "dau tuong"),
         ("KC=F", "coffee", "ca phe"))


def run_arms(frame, config, eval_start):
    cfg, names, kind, target_fn, scale, calibrate = task_setup("volatility", config)
    args = SimpleNamespace(learner=kind, task="volatility", features="")
    learners, learn_from, _ = build_learners(
        cfg, frame, names, args, target_fn, scale, HORIZON)
    learners = {"B1": learners["B1"]}
    learn_from = {"B1": learn_from["B1"]}

    schema = build_schema(names)
    alpha = cfg["metrics"]["fading_alpha"]
    lib = RegimeLibraryLearner(make_learner(kind, schema, cfg, "LIB:in"),
                               seed_linear_weights, name="LIB")
    libs = RegimeLibraryLearner(make_learner(kind, schema, cfg, "LIBS:in"),
                                seed_linear_weights, name="LIB-S",
                                window=250, check_every=63, switch_test="dm")
    nr = IgnoreDrift(make_learner(kind, schema, cfg, "NR:in"), name="NR")
    wrap = (lambda inner, nm: ShrinkageCalibrator(inner, alpha=alpha, name=nm)
            if calibrate else inner)
    learners.update({"NR": wrap(nr, "NR"), "LIB": wrap(lib, "LIB"),
                     "LIB-S": wrap(libs, "LIB-S")})

    scale_err = error_scale(frame, cfg, target_fn)
    controllers = {}
    for name in ("NR", "LIB", "LIB-S"):
        learn_from[name] = frame.index[0]
        controllers[name] = build_controller(cfg, len(names), scale_err)

    result = run_prequential(
        frame=frame, learners=learners, feature_names=names, horizon=HORIZON,
        eval_start=eval_start, vol_window=cfg["target"]["vol_window"],
        clip_sigma=cfg["features"]["winsorize_sigma"], learn_from=learn_from,
        scale_target=scale, target_fn=target_fn,
        builder=OnlineFeatureBuilder(names, vol_window=cfg["target"]["vol_window"]),
        drift_controllers=controllers,
    )
    return result, lib, libs


def main() -> None:
    config = yaml.safe_load(
        (ROOT / "config/online_config.yaml").read_text(encoding="utf-8"))
    base = load(ROOT / config["data"]["processed_file"])
    eval_start = pd.Timestamp(config["split"]["eval_start"])
    lag = max(config["metrics"]["diebold_mariano"]["newey_west_lag"], HORIZON)

    rows = []
    for ticker, name, label in FRESH:
        series = (base[name] if ticker is None else
                  holdout_series(ticker, name, config["data"]["start"], base.index))
        if series.isna().all() or (series.dropna() <= 0).any():
            print(f"  {label}: bo qua (thieu du lieu hoac gia <= 0)")
            continue
        frame = base.copy()
        frame["gold_price"] = series
        frame = frame.dropna(subset=["gold_price"])
        result, lib, libs = run_arms(frame, config, eval_start)
        pred = result.predictions
        y = pred["y_true"]
        mae = {n: float((y - pred[n]).abs().mean()) for n in ("B1", "NR", "LIB", "LIB-S")}

        def vs_nr(n):
            dm = inference.diebold_mariano(y - pred[n], y - pred["NR"], lag)
            return dm["p_value"], bool(dm["mean_diff"] < 0)

        p_lib, w_lib = vs_nr("LIB")
        p_libs, w_libs = vs_nr("LIB-S")
        r_lib, r_libs = lib.report(), libs.report()
        idx = frame.index
        recall_dates = [f"{idx[min(e.step, len(idx) - 1)].date()}" for e in lib.events
                        if e.chosen != "active"]
        rows.append({
            "asset": label, "n": len(pred),
            "rel_NR": mae["NR"] / mae["B1"], "rel_LIB": mae["LIB"] / mae["B1"],
            "rel_LIBS": mae["LIB-S"] / mae["B1"],
            "LIB_recalls": r_lib["recalls"], "LIB_drifts": r_lib["drifts"],
            "LIB_lower": mae["LIB"] < mae["NR"], "p_LIB": p_lib, "LIB_wins": w_lib,
            "LIBS_recalls": r_libs["recalls"],
            "LIBS_not_worse": mae["LIB-S"] <= mae["NR"],
            "p_LIBS": p_libs, "LIBS_wins": w_libs,
            "LIB_recall_dates": "; ".join(recall_dates),
        })
        print(f"\n  {label:<13} RelMAE NR {mae['NR'] / mae['B1']:.4f} | "
              f"LIB {mae['LIB'] / mae['B1']:.4f} | LIB-S {mae['LIB-S'] / mae['B1']:.4f}")
        print(f"    LIB  : {r_lib['recalls']} goi lai / {r_lib['drifts']} drift   "
              f"vs NR p={p_lib:.4f} {'thang' if w_lib else 'thua'}"
              + (f"   goi lai: {', '.join(recall_dates)}" if recall_dates else ""))
        print(f"    LIB-S: {r_libs['recalls']} goi lai / {r_libs['checks']} kiem tra   "
              f"vs NR p={p_libs:.4f} {'thang' if w_libs else 'thua'}")

    out = pd.DataFrame(rows)
    out.to_csv(ROOT / "results" / "regime_library_replicate.csv", index=False)

    print(f"\n{'=' * 90}\n  PHAN QUYET THEO TIEU CHI DA DANG KY\n{'=' * 90}")
    engaged = out[out["LIB_recalls"] >= 1]
    k = len(engaged)
    print(f"  PRIMARY (LIB y het vong 6): kich hoat tren {k}/{len(out)} tai san"
          + (f" ({', '.join(engaged['asset'])})" if k else ""))
    if k < 3:
        print("  -> KHONG KICH HOAT -- khong the nhan rong.")
    else:
        need = math.ceil(2 * k / 3)
        lower = int(engaged["LIB_lower"].sum())
        sig = int(((engaged["p_LIB"] < 0.05) & engaged["LIB_wins"]).sum())
        print(f"    MAE thap hon NR: {lower}/{k} (can >= {need});  "
              f"thang p<0.05: {sig} (can >= 2)")
        print(f"  -> {'DAT' if lower >= need and sig >= 2 else 'THAT BAI'}")

    sig_s = int(((out["p_LIBS"] < 0.05) & out["LIBS_wins"]).sum())
    nw_s = int(out["LIBS_not_worse"].sum())
    print(f"\n  SECONDARY (LIB-S): thang NR p<0.05 {sig_s}/{len(out)} (can >= 3);  "
          f"khong te hon NR {nw_s}/{len(out)} (can >= 5)")
    print(f"  -> {'DAT' if sig_s >= 3 and nw_s >= 5 else 'THAT BAI'}")
    print("\nWrote -> results/regime_library_replicate.csv")


if __name__ == "__main__":
    main()

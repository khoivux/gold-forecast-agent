"""Round 7: more recall opportunities, and two assets the volatility task never saw.

Round 6b established, under a pre-registered rule, that recalling an archived
regime model has an effect of its own: the library beat the identical learner
without it (gold p = 0.0115, silver p = 0.0273), and the Polyak reset it was
suspected of hiding behind turned out to do nothing. The recalls were vivid —
gold recalled its April 2011 model in January 2026, silver its May 2013 model
in April 2024 — but there was ONE recall per asset. That is evidence about two
decisions, not about whether the library chooses well in general.

Two changes address that, each on its own axis:

* **More decisions.** ``LIB-P`` consults the library every 63 sessions (a
  quarter) as well as on drift. Archiving still happens only on drift, so the
  library still holds one model per regime; it is simply asked more often.
* **Fresh assets.** Platinum and palladium have never been run through the
  volatility task. Gold and silver have now been looked at twice.

Arms, identical learner, features, calibration and detector:

    NR      no reaction to drift                         (control)
    LIB     round-6 design: consult on drift only
    LIB-P   consult on drift AND every 63 sessions

=============================================================================
PRE-REGISTRATION — committed before the first run.
=============================================================================
Volatility task, h=5, evaluation 2009 onward.
Assets: gold, silver, platinum, palladium.

PRIMARY SUCCESS (LIB-P), both required:
    (1) LIB-P beats NR with Diebold-Mariano p < 0.05 on AT LEAST 3 of 4 assets
    (2) LIB-P makes AT LEAST 5 recalls on at least 3 of 4 assets
Otherwise: failure.

SECONDARY (LIB, pure out-of-sample replication of round 6b on the two fresh
assets): reported per asset. Where LIB makes no recall, the asset is reported
as "not engaged" for LIB, since LIB and NR are then identical by construction.
=============================================================================

    python experiments/regime_library_periodic.py
"""

from __future__ import annotations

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

CHECK_EVERY = 63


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
    libp = RegimeLibraryLearner(make_learner(kind, schema, cfg, "LIBP:in"),
                                seed_linear_weights, name="LIB-P",
                                check_every=CHECK_EVERY)
    nr = IgnoreDrift(make_learner(kind, schema, cfg, "NR:in"), name="NR")
    wrap = (lambda inner, nm: ShrinkageCalibrator(inner, alpha=alpha, name=nm)
            if calibrate else inner)
    learners.update({"NR": wrap(nr, "NR"), "LIB": wrap(lib, "LIB"),
                     "LIB-P": wrap(libp, "LIB-P")})

    scale_err = error_scale(frame, cfg, target_fn)
    controllers = {}
    for name in ("NR", "LIB", "LIB-P"):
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
    return result, lib, libp


def main() -> None:
    config = yaml.safe_load(
        (ROOT / "config/online_config.yaml").read_text(encoding="utf-8"))
    base = load(ROOT / config["data"]["processed_file"])
    eval_start = pd.Timestamp(config["split"]["eval_start"])
    lag = max(config["metrics"]["diebold_mariano"]["newey_west_lag"], HORIZON)

    prices = {"vang": base["gold_price"], "bac": base["silver"]}
    for ticker, name, label in (("PL=F", "platinum", "bach kim"),
                                ("PA=F", "palladium", "palladium")):
        prices[label] = holdout_series(ticker, name, config["data"]["start"],
                                       base.index)

    rows = []
    for asset, series in prices.items():
        frame = base.copy()
        frame["gold_price"] = series
        frame = frame.dropna(subset=["gold_price"])
        result, lib, libp = run_arms(frame, config, eval_start)
        pred = result.predictions
        y = pred["y_true"]
        b1 = float((y - pred["B1"]).abs().mean())

        def vs_nr(name):
            dm = inference.diebold_mariano(y - pred[name], y - pred["NR"], lag)
            return dm["p_value"], bool(dm["mean_diff"] < 0)

        p_libp, w_libp = vs_nr("LIB-P")
        p_lib, w_lib = vs_nr("LIB")
        rep_p, rep = libp.report(), lib.report()
        row = {
            "asset": asset,
            "rel_NR": float((y - pred["NR"]).abs().mean()) / b1,
            "rel_LIB": float((y - pred["LIB"]).abs().mean()) / b1,
            "rel_LIBP": float((y - pred["LIB-P"]).abs().mean()) / b1,
            "LIBP_recalls": rep_p["recalls"], "LIBP_checks": rep_p["checks"],
            "LIBP_drifts": rep_p["drifts"],
            "p_LIBP_vs_NR": p_libp, "LIBP_wins": w_libp,
            "LIB_recalls": rep["recalls"],
            "p_LIB_vs_NR": p_lib, "LIB_wins": w_lib,
        }
        rows.append(row)
        print(f"\n  {asset:<10} RelMAE NR {row['rel_NR']:.4f} | LIB {row['rel_LIB']:.4f} "
              f"| LIB-P {row['rel_LIBP']:.4f}")
        print(f"    LIB-P: {rep_p['recalls']} lan goi lai / {rep_p['checks']} lan kiem "
              f"tra + {rep_p['drifts']} drift   vs NR p={p_libp:.4f} "
              f"{'thang' if w_libp else 'thua'}")
        print(f"    LIB  : {rep['recalls']} lan goi lai   vs NR p={p_lib:.4f} "
              f"{'thang' if w_lib else 'thua'}"
              + ("   [khong kich hoat]" if rep["recalls"] == 0 else ""))
        events = [e for e in libp.events if e.chosen != "active"]
        if events:
            idx = frame.index
            print("    LIB-P goi lai: " + ", ".join(
                f"{idx[min(e.step, len(idx) - 1)].date()}->{e.chosen}" for e in events))

    out = pd.DataFrame(rows)
    out.to_csv(ROOT / "results" / "regime_library_periodic.csv", index=False)

    print(f"\n{'=' * 84}\n  PHAN QUYET THEO TIEU CHI DA DANG KY\n{'=' * 84}")
    c1 = int(((out["p_LIBP_vs_NR"] < 0.05) & out["LIBP_wins"]).sum())
    c2 = int((out["LIBP_recalls"] >= 5).sum())
    print(f"  (1) LIB-P thang NR p<0.05:     {c1} / 4 tai san  (can >= 3)")
    print(f"  (2) LIB-P goi lai >= 5 lan:    {c2} / 4 tai san  (can >= 3)")
    print(f"  -> {'DAT' if c1 >= 3 and c2 >= 3 else 'THAT BAI'}")
    print("\n  Phu (LIB, nhan rong vong 6b tren tai san MOI):")
    for _, r in out[out["asset"].isin(["bach kim", "palladium"])].iterrows():
        if r["LIB_recalls"] == 0:
            print(f"    {r['asset']:<10} khong kich hoat (0 lan goi lai)")
        else:
            print(f"    {r['asset']:<10} {int(r['LIB_recalls'])} lan goi lai, "
                  f"p={r['p_LIB_vs_NR']:.4f} {'thang' if r['LIB_wins'] else 'thua'}")
    print("\nWrote -> results/regime_library_periodic.csv")


if __name__ == "__main__":
    main()

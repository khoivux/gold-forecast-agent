"""Which input representation actually works? Measure, do not argue.

Five designs, same learner, same window, same protocol:

* **core** — the eight columns the project has been running on
* **full** — the 21 columns the Member 3 spec lists, from four series
* **extended** — every feature derivable from all nine series, including the
  five from data-pipeline the spec left out (oil, S&P 500, silver, nominal 10Y,
  breakeven inflation)
* **flat-10 / flat-20** — the raw window laid end to end: every series' daily
  change for the last 10 or 20 sessions, one input per series per day

The last two are the "take 20 days of everything" idea stated precisely. The
spec's own model table rejects candidates on samples-per-parameter, so that
column is printed here too: a linear model over 180 inputs has 181 parameters,
and the pretrain window holds about 1,500 usable samples.

Everything runs on the pretrain window only, scored from 2005. Choosing a
representation by its evaluation-period score would be rule L10 leakage.

    python experiments/compare_features.py
    python experiments/compare_features.py volatility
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
from features.online_features import (                              # noqa: E402
    M1_FEATURES, FlattenedWindowBuilder, OnlineFeatureBuilder, available_features,
)
from learners.base import ZeroForecast                              # noqa: E402
from learners.online import build_schema, make_learner              # noqa: E402
from metrics import accuracy                                        # noqa: E402

SCORE_FROM = "2005-01-01"
FLAT_SERIES = ["gold", "dxy", "vix", "real_yield", "oil", "sp500",
               "silver", "nominal_10y", "breakeven"]


def designs(config, columns):
    yield "core", OnlineFeatureBuilder(config["features"]["core_set"])
    yield "full", OnlineFeatureBuilder(config["features"]["full_set"])
    # The feature classes data-pipeline and module-2 carry and this project did not.
    # "m1-only" isolates them so a gain cannot be credited to the core features
    # it would otherwise be bundled with.
    yield "core+m1", OnlineFeatureBuilder(
        config["features"]["core_set"] + list(M1_FEATURES))
    yield "m1-only", OnlineFeatureBuilder(list(M1_FEATURES))
    # Rui ro dia chinh tri ve mat ly thuyet tac dong len BIEN DONG manh hon
    # len huong: mot cu soc lam gia dao manh hon, nhung khong noi dao chieu nao.
    from features.online_features import VOLATILITY_FEATURES
    yield "vol+m1", OnlineFeatureBuilder(
        config["features"]["full_set"] + list(VOLATILITY_FEATURES) + list(M1_FEATURES))
    yield "vol+gpr", OnlineFeatureBuilder(
        config["features"]["full_set"] + list(VOLATILITY_FEATURES)
        + ["gpr_ratio_30", "gpr_diff_1", "gpr_diff_5", "gpr_threat_minus_act"])
    yield "vol-base", OnlineFeatureBuilder(
        config["features"]["full_set"] + list(VOLATILITY_FEATURES))
    yield "core+gpr", OnlineFeatureBuilder(
        config["features"]["core_set"]
        + ["gpr_ratio_30", "gpr_diff_1", "gpr_diff_5", "gpr_threat_minus_act"])
    yield "extended", OnlineFeatureBuilder(available_features(columns))
    for lookback in (10, 20):
        yield f"flat-{lookback}", FlattenedWindowBuilder(FLAT_SERIES, lookback=lookback)


def main() -> None:
    task = sys.argv[1] if len(sys.argv) > 1 else "return"
    config = yaml.safe_load((ROOT / "config/online_config.yaml").read_text(encoding="utf-8"))

    task_cfg = config.get("tasks", {}).get(task, {})
    kind = sys.argv[2] if len(sys.argv) > 2 else task_cfg.get("learner", config["learner"]["default"])
    config["learner"] = dict(config["learner"])
    config["learner"]["params"] = dict(config["learner"]["params"])
    if task_cfg.get("params") and len(sys.argv) <= 2:
        config["learner"]["params"][kind] = dict(task_cfg["params"])

    frame = load(ROOT / config["data"]["processed_file"])
    frame = frame.loc[frame.index <= pd.Timestamp(config["split"]["pretrain_end"])]

    target_fn, horizon, scale_target = None, config["target"]["horizon"], True
    if task == "volatility":
        from experiments.run_experiment import volatility_target
        target_fn = volatility_target(config["target"]["aux_task"]["window"])
        horizon = config["target"]["aux_task"]["window"]
        scale_target = False

    print(f"Task {task}, learner {kind}")
    print(f"Window {frame.index[0].date()} -> {frame.index[-1].date()} "
          f"({len(frame)} sessions), scored from {SCORE_FROM}\n")

    rows = []
    for label, builder in designs(config, frame.columns):
        n_features = len(builder.names)
        learners = {
            "B1": ZeroForecast("B1"),
            "cand": make_learner(kind, build_schema(builder.names), config, "cand"),
        }
        result = run_prequential(
            frame=frame,
            learners=learners,
            feature_names=builder.names,
            horizon=horizon,
            eval_start=pd.Timestamp(SCORE_FROM),
            vol_window=config["target"]["vol_window"],
            clip_sigma=config["features"]["winsorize_sigma"],
            scale_target=scale_target,
            target_fn=target_fn,
            builder=builder,
        )
        n_scored = len(result.predictions)
        rel = accuracy.rel_mae(result.errors("cand"), result.errors("B1"))
        direction = accuracy.direction_accuracy(
            result.predictions["y_true"], result.predictions["cand"]
        )
        rows.append({
            "design": label,
            "n_features": n_features,
            "n_params": n_features + 1,
            "samples_per_param": round(n_scored / (n_features + 1), 1),
            "rel_mae": rel,
            "direction_pct": direction,
            "pred_scale": float(
                result.predictions["cand"].std() / result.predictions["y_true"].std()
            ),
        })
        print(f"  {label:10} {n_features:>3} feature  "
              f"{rows[-1]['samples_per_param']:>6.1f} mau/tham so  "
              f"RelMAE {rel:.4f}  huong {direction:.1f}%")

    table = pd.DataFrame(rows).sort_values("rel_mae")
    print("\n" + "=" * 92)
    print(table.round(4).to_string(index=False))

    out = ROOT / "results" / f"compare_features_{task}_{kind}.csv"
    table.to_csv(out, index=False)
    print(f"\nWrote -> {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()

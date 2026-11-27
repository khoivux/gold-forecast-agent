"""Predict the price level instead of the log-return. What actually changes?

The intuition behind the question is reasonable: an average error of about
fifteen dollars an ounce sounds large, so perhaps targeting the price directly
would shrink it. This runs the identical pipeline with the identical features
against both targets and reports what each one is worth.

Four metrics are printed for each, including two the spec deliberately dropped
(R-squared and MAPE). They are included here precisely because this is where
they mislead: on a price level both look spectacular, and both are measuring
the fact that today's price is a good guess for tomorrow's rather than
anything the model contributed.

A tree learner is run alongside the linear one. Tree models cannot extrapolate
beyond the range they were trained on, and gold spent this sample going from
$350 to $5,300 — so the price-level target should break it outright. That is a
prediction, and the run either confirms it or does not.

    python experiments/compare_target.py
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

from capymoa.regressor import FIMTDD                                # noqa: E402
from core.prequential import run_prequential                        # noqa: E402
from data_io.align import load                                      # noqa: E402
from features.online_features import OnlineFeatureBuilder           # noqa: E402
from learners.base import LastValueForecast, ZeroForecast           # noqa: E402
from learners.online import CapyMOALearner, build_schema, make_learner  # noqa: E402


def metrics(y_true, y_pred, baseline, price=None, as_price=False) -> dict:
    """Everything, including the two metrics that lie on a price target."""
    error = y_true - y_pred
    base_error = y_true - baseline

    if as_price:
        mae_usd = float(np.abs(error).mean())
        realised = y_true
    else:
        # log-return space: convert both to an implied price to compare in USD
        mae_usd = float((price * np.abs(np.exp(y_pred) - np.exp(y_true))).mean())
        realised = price * np.exp(y_true)

    ss_res = float((error ** 2).sum())
    ss_tot = float(((y_true - y_true.mean()) ** 2).sum())
    mape = float((np.abs(error) / np.abs(y_true)).mean() * 100) if as_price else float("nan")

    return {
        "MAE (USD)": mae_usd,
        "RelMAE": float(np.abs(error).mean() / np.abs(base_error).mean()),
        "R2": 1.0 - ss_res / ss_tot,
        "MAPE (%)": mape,
        "scale": float(np.std(y_pred) / np.std(y_true)),
    }


def main() -> None:
    config = yaml.safe_load((ROOT / "config/online_config.yaml").read_text(encoding="utf-8"))
    names = config["features"]["core_set"]
    frame = load(ROOT / config["data"]["processed_file"])
    eval_start = pd.Timestamp(config["split"]["eval_start"])
    schema = build_schema(names)
    prices = frame["gold_price"].to_numpy(dtype=float)

    def run(learners, target_fn, scale_target):
        return run_prequential(
            frame=frame, learners=learners, feature_names=names, horizon=1,
            eval_start=eval_start, vol_window=config["target"]["vol_window"],
            clip_sigma=config["features"]["winsorize_sigma"],
            learn_from={k: frame.index[0] for k in learners},
            scale_target=scale_target, target_fn=target_fn,
            builder=OnlineFeatureBuilder(names, vol_window=config["target"]["vol_window"]),
        )

    rows = {}

    # ---- A. the project's target: log-return, scaled by volatility ---------
    result = run({"B1": ZeroForecast("B1"),
                  "model": make_learner("passive_aggressive", schema, config, "model")},
                 None, True)
    p = result.predictions
    rows["log-return | tuyen tinh"] = metrics(
        p["y_true"], p["model"], p["B1"], price=p["price"], as_price=False)
    rows["log-return | BASELINE"] = metrics(
        p["y_true"], p["B1"], p["B1"], price=p["price"], as_price=False)

    # ---- B. the price level ------------------------------------------------
    # LastValueForecast predicts the previously observed label, which for h = 1
    # is exactly P[t] - the persistence baseline on a price target.
    def price_target(_frame, _emit_step, mature_step):
        return float(prices[mature_step])

    result = run({"B1": LastValueForecast("B1"),
                  "model": make_learner("passive_aggressive", schema, config, "model"),
                  "tree": CapyMOALearner("tree", FIMTDD(schema=schema), schema)},
                 price_target, False)
    q = result.predictions
    rows["muc gia | tuyen tinh"] = metrics(q["y_true"], q["model"], q["B1"], as_price=True)
    rows["muc gia | cay FIMTDD"] = metrics(q["y_true"], q["tree"], q["B1"], as_price=True)
    rows["muc gia | BASELINE"] = metrics(q["y_true"], q["B1"], q["B1"], as_price=True)

    table = pd.DataFrame(rows).T
    order = ["log-return | BASELINE", "log-return | tuyen tinh",
             "muc gia | BASELINE", "muc gia | tuyen tinh", "muc gia | cay FIMTDD"]
    table = table.loc[order]

    print("=" * 88)
    print("  CUNG pipeline, CUNG feature, CUNG learner -- chi doi bien muc tieu")
    print(f"  Doan danh gia {eval_start.date()} -> {frame.index[-1].date()}")
    print("=" * 88)
    print(table.round(4).to_string())

    print("\n" + "-" * 88)
    r2_gap = table.loc["muc gia | tuyen tinh", "R2"] - table.loc["muc gia | BASELINE", "R2"]
    print(f"  Chenh lech R2 giua model va baseline tren muc gia: {r2_gap:.2e}")
    print(f"  Sai so USD: log-return {table.loc['log-return | tuyen tinh','MAE (USD)']:.2f}"
          f"  vs  muc gia {table.loc['muc gia | tuyen tinh','MAE (USD)']:.2f}"
          f"  vs  baseline {table.loc['muc gia | BASELINE','MAE (USD)']:.2f}")
    print(f"  Bien do du bao cua cay tren muc gia: "
          f"{table.loc['muc gia | cay FIMTDD','scale']:.3f}x thuc te")

    out = ROOT / "results" / "compare_target.csv"
    table.to_csv(out)
    print(f"\nWrote -> {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()

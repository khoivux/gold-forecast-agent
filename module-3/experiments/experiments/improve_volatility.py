"""Two ideas for the volatility task, tested on the pretrain window only.

**Idea 1 - the loss.** Huber was chosen project-wide because gold returns have
fat tails and squared error would be dominated by a handful of shock days. For
the volatility target that reasoning inverts: the target is right-skewed and
the peaks are the part the model keeps missing, so a loss that down-weights
them is working against the goal.

**Idea 2 - the features.** Add the HAR-RV decomposition in log space (Corsi,
2009) and two semivolatilities. Log space because realised volatility is close
to log-normal, so a linear fit in levels is misspecified in precisely the way
that produces shrinkage toward the mean. Semivolatilities because a fall raises
future volatility more than a rise does, and no symmetric measure can see that.

Reported alongside RelMAE: the **shrinkage slope**, from regressing the actual
value on the prediction. A well-calibrated forecaster gives 1.0; above 1 means
the predictions are systematically too small in magnitude, which is exactly the
flattened scatter seen earlier.

    python experiments/improve_volatility.py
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
from features.online_features import (                             # noqa: E402
    VOLATILITY_FEATURES, OnlineFeatureBuilder,
)
from learners.base import ZeroForecast                             # noqa: E402
from learners.online import build_schema, make_learner             # noqa: E402
from metrics import accuracy                                       # noqa: E402

SCORE_FROM = "2005-01-01"
HAR_ONLY = list(VOLATILITY_FEATURES) + ["vix_level", "vix_diff_5"]


def shrinkage_slope(actual: np.ndarray, predicted: np.ndarray) -> float:
    """Slope of actual ~ predicted. 1.0 is calibrated, >1 means too timid."""
    variance = float(np.var(predicted))
    if variance < 1e-14:
        return float("nan")
    return float(np.cov(actual, predicted)[0, 1] / variance)


def main() -> None:
    config = yaml.safe_load((ROOT / "config/online_config.yaml").read_text(encoding="utf-8"))
    frame = load(ROOT / config["data"]["processed_file"])
    frame = frame.loc[frame.index <= pd.Timestamp(config["split"]["pretrain_end"])]

    from experiments.run_experiment import volatility_target
    window = config["target"]["aux_task"]["window"]
    target_fn = volatility_target(window)

    feature_sets = {
        "full (21, hien tai)": config["features"]["full_set"],
        "full + HAR/asym (29)": config["features"]["full_set"] + list(VOLATILITY_FEATURES),
        "HAR/asym only (10)": HAR_ONLY,
    }
    losses = ["huber", "squared_error"]

    print(f"Window {frame.index[0].date()} -> {frame.index[-1].date()}, "
          f"scored from {SCORE_FROM}, horizon {window}\n")

    rows = []
    for fs_label, names in feature_sets.items():
        for loss in losses:
            trial = dict(config)
            trial["learner"] = dict(config["learner"])
            trial["learner"]["params"] = {"sgd": {
                "loss": loss, "eta0": 1e-3, "learning_rate": "constant", "alpha": 1e-2,
            }}
            builder = OnlineFeatureBuilder(names)
            learners = {
                "B1": ZeroForecast("B1"),
                "cand": make_learner("sgd", build_schema(names), trial, "cand"),
            }
            result = run_prequential(
                frame=frame, learners=learners, feature_names=names,
                horizon=window, eval_start=pd.Timestamp(SCORE_FROM),
                vol_window=config["target"]["vol_window"],
                clip_sigma=config["features"]["winsorize_sigma"],
                scale_target=False, target_fn=target_fn, builder=builder,
            )
            predictions = result.predictions
            rel = accuracy.rel_mae(result.errors("cand"), result.errors("B1"))
            slope = shrinkage_slope(
                predictions["y_true"].to_numpy(), predictions["cand"].to_numpy()
            )
            rows.append({
                "features": fs_label, "loss": loss, "n": len(names),
                "rel_mae": rel,
                "corr": float(np.corrcoef(predictions["y_true"], predictions["cand"])[0, 1]),
                "shrinkage_slope": slope,
                "pred_scale": float(predictions["cand"].std() / predictions["y_true"].std()),
            })
            print(f"  {fs_label:22} {loss:14} RelMAE {rel:.4f}  "
                  f"corr {rows[-1]['corr']:.3f}  slope {slope:.2f}  "
                  f"scale {rows[-1]['pred_scale']:.2f}x")

    table = pd.DataFrame(rows).sort_values("rel_mae")
    print("\n" + "=" * 96)
    print(table.round(4).to_string(index=False))
    print("\nslope 1.0 = hieu chinh dung | slope > 1 = du bao qua rut re (hut dinh)")

    out = ROOT / "results" / "improve_volatility.csv"
    table.to_csv(out, index=False)
    print(f"\nWrote -> {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()

"""Round 35: every model, every split point of module-2's protocol, on module-2's data.

Round 34 pooled the five TimeSeriesSplit test folds and ran only M2's recipe on
data-pipeline's features. Here each fold is a split point on its own (train on every
day before fold k, test on fold k), and every configuration of ocl-xai runs on
the same 22 data-pipeline features through the project's own prequential loop - the
feature builder simply reads the precomputed columns:

    module-2   LinearRegression, RandomForest, GradientBoosting, AdaBoost,
               XGBoost, LightGBM - refitted on fold k's training days
    ocl-xai   B2 (periodic retrain), M1a (online from 2018), M1b@k (cold
               start at split k), M2@k (Huber seed on fold k's training days,
               online from split k - "pretrain up to the split"), M3
               (continual), POOL (zero / PassiveAggressive / ARF), RF-OL (ARF),
               RF-CL (ARF inside the continual learner)
    baselines  B1 (zero), B0 (causal mean from 2018), "always up"

ocl-xai's label is the project's (log return over vol20); forecasts are
converted to simple returns so every arm is scored on module-2's label. For
reference, three ocl-xai models run on ocl-xai's own data are also scored
(M2 pretrained to 2009, M2 pretrained to 2017, RF-OL). Results go to new files;
nothing earlier is overwritten. Rules: results/preregistration.log, round 35.

    python experiments/module2_folds.py
"""

from __future__ import annotations

import math
import sys
import warnings
from collections import deque
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")

from continual.continual_learner import ContinualLearner           # noqa: E402
from continual.drift import build_controller                       # noqa: E402
from continual.replay import SegmentedReplayBuffer                 # noqa: E402
from core.prequential import run_prequential                       # noqa: E402
from core.pretrain import build_pretrain_matrix, fit_batch_linear  # noqa: E402
from experiments.fix_scaling import compare                        # noqa: E402
from experiments.module2_vs_current import (chosen_m2, module1_features, module2_models,  # noqa: E402
                                            walk_forward)
from experiments.regime_library import task_setup                  # noqa: E402
from learners.base import CausalMeanForecast, ZeroForecast         # noqa: E402
from learners.online import build_schema, make_learner, seed_linear_weights  # noqa: E402
from learners.periodic import PeriodicRetrainLearner               # noqa: E402
from learners.pool import WeightedPool                             # noqa: E402

VOL_WINDOW = 20


class PrecomputedBuilder:
    """The prequential loop's feature-builder interface over precomputed columns.

    data-pipeline's columns are already built from data up to day t, so the builder
    only hands back row t's values; the target volatility (vol20) is kept from
    the gold price exactly as the project's own builder does.
    """

    def __init__(self, names: list[str], vol_window: int = VOL_WINDOW):
        self.names = list(names)
        self.vol_window = vol_window
        self._returns: deque[float] = deque(maxlen=vol_window)
        self._prev: float | None = None
        self._x: np.ndarray | None = None

    def update(self, row) -> None:
        price = float(row["gold_price"])
        if self._prev is not None and self._prev > 0:
            self._returns.append(math.log(price / self._prev))
        self._prev = price
        self._x = np.array([float(row[n]) for n in self.names], dtype=float)

    def ready(self) -> bool:
        return len(self._returns) >= self.vol_window

    def build(self) -> np.ndarray:
        return self._x.copy()

    @property
    def target_volatility(self) -> float:
        return float(np.std(np.asarray(self._returns), ddof=1)) if len(self._returns) > 1 else 0.0


def prequential(frame, names, cfg, learners, learn_from, eval_start, controllers):
    return run_prequential(
        frame=frame, learners=learners, feature_names=names, horizon=1, eval_start=eval_start,
        vol_window=VOL_WINDOW, clip_sigma=cfg["features"]["winsorize_sigma"], learn_from=learn_from,
        scale_target=True, builder=PrecomputedBuilder(names), drift_controllers=controllers,
    ).predictions


def module3_on_module1(frame: pd.DataFrame, names: list[str], fold_starts: list[pd.Timestamp]) -> pd.DataFrame:
    """Every ocl-xai configuration on data-pipeline's features; log-return forecasts."""
    config = yaml.safe_load((ROOT / "config/online_config.yaml").read_text(encoding="utf-8"))
    cfg, _, kind, _, _, _ = task_setup("return", config)
    schema = build_schema(names)
    pre = frame.loc[frame.index < fold_starts[0], "gold_price"].to_numpy()
    error_scale = float(3.0 * np.std(np.diff(np.log(pre))))
    ctrl = lambda: build_controller(cfg, len(names), error_scale)           # noqa: E731
    pa = lambda nm: make_learner(kind, schema, cfg, nm)                     # noqa: E731
    cl = cfg["continual"]

    def continual(name, factory, builder=None):
        return ContinualLearner(
            factory=factory, seed_weights=seed_linear_weights,
            buffer=SegmentedReplayBuffer(**cl.get("replay_buffer", {})), name=name,
            recent_window=cl.get("recent_window", 500), replay_samples=cl.get("replay_samples", 200),
            delta=cl.get("delta", 0.02), epsilon=cl.get("epsilon", 0.05), shadow_bars=cl.get("shadow_bars", 20),
            huber_delta=cfg["learner"]["huber_delta"], candidate_builder=builder)

    def streamed_arf(name, features, labels, _weights):
        model = make_learner("arf_reg", schema, cfg, name)
        for x, y in zip(features, labels):
            model.learn(x, y)
        return model

    # Pass A: configurations that do not depend on the split, once over the data.
    b2 = cfg["configs"]["B2"]
    learners = {
        "B2": PeriodicRetrainLearner("B2", window=b2["window"], retrain_every=b2["retrain_every"],
                                     epochs=b2["epochs"], huber_delta=cfg["learner"]["huber_delta"]),
        "M1a": pa("M1a"),
        "M3": continual("M3", pa),
        "POOL": WeightedPool({"zero": ZeroForecast("zero"), "passive_aggressive": pa("pool_pa"),
                              "arf_reg": make_learner("arf_reg", schema, cfg, "pool_arf")},
                             eta=cfg["pool"].get("eta", 3.0), alpha=cfg["metrics"]["fading_alpha"]),
        "RF-OL": make_learner("arf_reg", schema, cfg, "RF-OL"),
        "RF-CL": continual("RF-CL", lambda nm: make_learner("arf_reg", schema, cfg, nm), streamed_arf),
    }
    start = frame.index[0]
    out = prequential(frame, names, cfg, learners, {k: start for k in learners}, fold_starts[0],
                      {k: ctrl() for k in learners})[list(learners)]

    # Pass B: the split-dependent ones, once per split point.
    pieces = []
    for k, split in enumerate(fold_starts):
        x_pre, y_pre = build_pretrain_matrix(
            frame, names, split - pd.Timedelta(days=1), horizon=1, vol_window=VOL_WINDOW,
            clip_sigma=cfg["features"]["winsorize_sigma"], builder=PrecomputedBuilder(names))
        m2 = pa("M2@k")
        seed_linear_weights(m2, *fit_batch_linear(x_pre, y_pre, cfg["learner"]["huber_delta"]))
        fold_learners = {"M1b@k": pa("M1b@k"), "M2@k": m2}
        p = prequential(frame, names, cfg, fold_learners, {k2: split for k2 in fold_learners}, split,
                        {k2: ctrl() for k2 in fold_learners})[list(fold_learners)]
        end = fold_starts[k + 1] if k + 1 < len(fold_starts) else frame.index[-1] + pd.Timedelta(days=1)
        pieces.append(p[(p.index >= split) & (p.index < end)])
    return out.join(pd.concat(pieces), how="left")


def metrics(y: np.ndarray, f: np.ndarray, price: np.ndarray) -> dict:
    e = y - f
    return {"MAE %": 100 * np.mean(np.abs(e)), "MSE %^2": 1e4 * np.mean(e ** 2),
            "RMSE %": 100 * np.sqrt(np.mean(e ** 2)), "MAE USD": np.mean(np.abs(price * e)),
            "RMSE USD": np.sqrt(np.mean((price * e) ** 2)), "DA %": 100 * np.mean((f > 0) == (y > 0))}


def main() -> None:
    data = module1_features()
    names = [c for c in data.columns if c not in ("target_return", "gold_close")]
    m2_models = module2_models()
    preds = walk_forward(data, names, m2_models)
    folds = preds["fold"].astype(int)
    fold_starts = [preds.index[folds == k][0] for k in range(5)]

    frame = data.drop(columns=["target_return"]).rename(columns={"gold_close": "gold_price"})
    m3 = np.expm1(module3_on_module1(frame, names, fold_starts))        # log -> simple return
    other = pd.read_csv(ROOT / "results" / "pretrain_2017_predictions.csv", index_col=0, parse_dates=True)

    arms = pd.DataFrame(index=preds.index)
    arms["B1"] = 0.0
    arms["B0"] = data["target_return"].expanding().mean().shift(1).reindex(arms.index)
    for name in m2_models:
        arms[f"[M2-module] {name}"] = preds[name]
    for name in m3.columns:
        arms[f"[M3] {name}"] = m3[name].reindex(arms.index)
    arms["[M3, du lieu M3] M2 pretrain 2009"] = chosen_m2().reindex(arms.index)
    arms["[M3, du lieu M3] M2 pretrain 2017"] = np.expm1(other["M2-P17"]).reindex(arms.index)
    arms["[M3, du lieu M3] RF-OL"] = np.expm1(other["RF-P08"]).reindex(arms.index)

    y_all = data.loc[arms.index, "target_return"].to_numpy()
    price_all = data.loc[arms.index, "gold_close"].to_numpy()
    rows = []
    for k in range(5):
        m = (folds == k).to_numpy()
        days = arms.index[m]
        label = f"moc {k + 1}: {days[0].date()} -> {days[-1].date()} ({len(days)} phien)"
        rows.append({"fold": k + 1, "giai doan": label, "arm": "luon tang", "DA %": 100 * np.mean(y_all[m] > 0)})
        for arm in arms.columns:
            f = arms[arm].to_numpy()[m]
            ok = np.isfinite(f)
            rows.append({"fold": k + 1, "giai doan": label, "arm": arm, "n": int(ok.sum()),
                         **metrics(y_all[m][ok], f[ok], price_all[m][ok])})
    table = pd.DataFrame(rows)
    cols = ["MAE %", "MSE %^2", "RMSE %", "MAE USD", "RMSE USD", "DA %"]
    for k in range(5):
        part = table[table["fold"] == k + 1]
        print(f"\n{part['giai doan'].iloc[0]}")
        print(part.set_index("arm")[cols].round(4).to_string())

    # all five split points together
    ok = arms.notna().all(axis=1).to_numpy()
    y, price = y_all[ok], price_all[ok]
    b0 = arms["B0"].to_numpy()[ok]
    ref = arms["[M3, du lieu M3] M2 pretrain 2009"].to_numpy()[ok]
    pooled = []
    for arm in arms.columns:
        f = arms[arm].to_numpy()[ok]
        row = {"arm": arm, **metrics(y, f, price)}
        if arm != "B0":
            row["p MAE vs B0"] = compare(y, f, b0, 5)["p_mae"]
        part = table[table["arm"] == arm].set_index("fold")
        base = table[table["arm"] == "B0"].set_index("fold")
        up = table[table["arm"] == "luon tang"].set_index("fold")
        row["so moc MAE < B0"] = int((part["MAE %"] < base["MAE %"]).sum())
        row["so moc DA > luon tang"] = int((part["DA %"] > up["DA %"]).sum())
        if not arm.endswith("M2 pretrain 2009"):
            row["MAE vs M2 2009 %"] = -100 * compare(y, f, ref, 5)["mae_gain"]
        pooled.append(row)
    pooled = pd.DataFrame(pooled).set_index("arm").sort_values("MAE %")
    print(f"\nGOP 5 MOC ({ok.sum()} phien, luon tang {100 * np.mean(y > 0):.2f}%), xep theo MAE:")
    print(pooled[cols + ["p MAE vs B0", "MAE vs M2 2009 %", "so moc MAE < B0", "so moc DA > luon tang"]]
          .round(4).to_string())

    table.to_csv(ROOT / "results" / "module2_folds.csv", index=False)
    pooled.to_csv(ROOT / "results" / "module2_folds_pooled.csv")
    print("\nWrote -> results/module2_folds.csv, results/module2_folds_pooled.csv (file moi)")


if __name__ == "__main__":
    main()

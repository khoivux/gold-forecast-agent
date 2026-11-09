"""Round 18b: is "share of |attribution| per concept" a trustworthy explanation?

Round 18 explained the volatility model by summing exact attributions
|w_j * x_j| within each concept. It said "Market Momentum" carries 40-55% of
the explanation — the signed-return features, in a model that forecasts the
SIZE of moves. That should not be true, and there is an obvious way for it to
be an artefact: Market Momentum has 10 features, more than any other concept,
and a sum of absolute values of many small, noisy contributions grows with the
number of terms whether or not any of them matters.

If so, the problem is not specific to this module. Module 2 aggregates SHAP
values by concept for the same concept map, and would inherit the same bias.

The check is ablation, which measures something different: set a concept's
features to their baseline (x_j = 0 after causal standardisation, i.e. the past
average) and see how much the forecast error rises. That is "how much the
accuracy depends on this concept", not "how much absolute mass it collects".

Pre-registration: ``results/preregistration.log``, round 18b.

    python experiments/explain_ablation.py
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import yaml
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")

from core.prequential import run_prequential                       # noqa: E402
from core.pretrain import build_pretrain_matrix, fit_batch_linear  # noqa: E402
from data_io.align import load                                     # noqa: E402
from experiments.explain_regimes import Recorder, concept_map      # noqa: E402
from experiments.regime_library import HORIZON, task_setup         # noqa: E402
from experiments.run_experiment import build_learners              # noqa: E402
from features.online_features import OnlineFeatureBuilder          # noqa: E402
from learners.online import build_schema, make_learner, seed_linear_weights  # noqa: E402


class RecorderB(Recorder):
    """Also records the intercept, needed to rebuild the forecast exactly."""

    def __init__(self, inner, name):
        super().__init__(inner, name)
        self.b: list[float] = []

    def predict(self, x):
        state = self.inner.get_state()
        self.b.append(float(state[1]) if state is not None else np.nan)
        return super().predict(x)


def main() -> None:
    config = yaml.safe_load(
        (ROOT / "config/online_config.yaml").read_text(encoding="utf-8"))
    frame = load(ROOT / config["data"]["processed_file"])
    cfg, names, kind, target_fn, scale, _ = task_setup("volatility", config)
    mapping = concept_map(names)

    feats, labels = build_pretrain_matrix(
        frame, names, pd.Timestamp(cfg["split"]["pretrain_end"]), horizon=HORIZON,
        vol_window=cfg["target"]["vol_window"],
        clip_sigma=cfg["features"]["winsorize_sigma"],
        scale_target=scale, target_fn=target_fn)
    coef, intercept = fit_batch_linear(feats, labels, cfg["learner"]["huber_delta"])
    online = make_learner(kind, build_schema(names), cfg, "M2-raw")
    seed_linear_weights(online, coef, intercept)
    rec = RecorderB(online, "M2-raw")

    args = SimpleNamespace(learner=kind, task="volatility", features="")
    learners, learn_from, _ = build_learners(cfg, frame, names, args, target_fn,
                                             scale, HORIZON)
    result = run_prequential(
        frame=frame, learners={"B1": learners["B1"], "M2-raw": rec},
        feature_names=names, horizon=HORIZON,
        eval_start=pd.Timestamp(cfg["split"]["eval_start"]),
        vol_window=cfg["target"]["vol_window"],
        clip_sigma=cfg["features"]["winsorize_sigma"],
        learn_from={"B1": learn_from["B1"], "M2-raw": learn_from["M2"]},
        scale_target=scale, target_fn=target_fn,
        builder=OnlineFeatureBuilder(names, vol_window=cfg["target"]["vol_window"]),
    )
    pred = result.predictions

    dates = frame.index[len(frame) - len(rec.x):]
    X, W, B = np.vstack(rec.x), np.vstack(rec.w), np.asarray(rec.b)
    frame_rec = pd.DataFrame({"i": np.arange(len(dates))}, index=dates)
    idx = frame_rec.loc[pred.index, "i"].to_numpy()       # align to evaluated rows
    X, W, B = X[idx], W[idx], B[idx]
    y = pred["y_true"].to_numpy(dtype=float)
    base_mae = float(np.mean(np.abs(y - pred["B1"].to_numpy())))

    contrib = W * X
    f_full = contrib.sum(axis=1) + B
    # Sanity: the rebuilt forecast must equal what the model actually predicted.
    gap = float(np.max(np.abs(f_full - pred["M2-raw"].to_numpy())))
    print(f"Kiem tra tai dung du bao: sai lech toi da {gap:.2e}")
    mae_full = float(np.mean(np.abs(y - f_full)))

    # Only concepts this model actually uses; the map also covers other modules'
    # feature sets (e.g. Geopolitical Risk), which have no columns here.
    concepts = sorted({mapping[n] for n in names})
    np.savez_compressed(ROOT / "results" / "explain_arrays.npz", X=X, W=W, B=B, y=y,
                        dates=pred.index.to_numpy().astype("datetime64[ns]"),
                        names=np.array(names))
    rows = []
    abs_attr = np.abs(contrib)
    total = abs_attr.sum(axis=1)
    grp_total = np.zeros(len(y))
    for c in {mapping[n] for n in names}:
        cols = [i for i, n in enumerate(names) if mapping[n] == c]
        grp_total += np.abs(contrib[:, cols].sum(axis=1))
    for c in concepts:
        cols = [i for i, n in enumerate(names) if mapping[n] == c]
        share = float(np.mean(abs_attr[:, cols].sum(axis=1) / total))
        f_drop = f_full - contrib[:, cols].sum(axis=1)
        mae_drop = float(np.mean(np.abs(y - f_drop)))
        # POST-HOC, added after the pre-registered verdict: the group's own
        # Shapley value in a linear model is the SIGNED sum of its members'
        # contributions. Taking |.| per feature first destroys the cancellation
        # inside the group and inflates groups with many features.
        grp = np.abs(contrib[:, cols].sum(axis=1))
        rows.append({
            "concept": c, "n_features": len(cols),
            "group_shapley_share_pct": 100 * float(np.mean(grp / grp_total)),
            "attr_share_pct": 100 * share,
            "attr_share_per_feature_pct": 100 * share / len(cols),
            # Rise in RelMAE when the concept is removed: positive = it helped.
            "ablation_rel_mae_rise": (mae_drop - mae_full) / base_mae,
        })
    out = pd.DataFrame(rows)
    out["rank_attr"] = out["attr_share_pct"].rank(ascending=False).astype(int)
    out["rank_ablation"] = out["ablation_rel_mae_rise"].rank(ascending=False).astype(int)
    out = out.sort_values("rank_ablation")

    print(f"\nRelMAE day du {mae_full / base_mae:.4f}\n")
    print(out.round(4).to_string(index=False))
    rho = float(stats.spearmanr(out["attr_share_pct"], out["ablation_rel_mae_rise"])[0])
    out.to_csv(ROOT / "results" / "explain_ablation.csv", index=False)

    top_attr = out.loc[out["rank_attr"] == 1, "concept"].iloc[0]
    top_abl = out.loc[out["rank_ablation"] == 1, "concept"].iloc[0]
    print(f"\n  Spearman giua hai cach xep hang: {rho:.2f}")
    print(f"\n{'=' * 80}\n  PHAN QUYET THEO TIEU CHI DA DANG KY\n{'=' * 80}")
    print(f"  Dung dau theo |attribution|: {top_attr}")
    print(f"  Dung dau theo ablation     : {top_abl}")
    if top_attr != top_abl:
        print("  -> TY PHAN |attribution| GOP THEO CONCEPT GAY HIEU NHAM.")
    else:
        print("  -> ty phan |attribution| dang tin o concept dung dau.")
    print("\nWrote -> results/explain_ablation.csv")


if __name__ == "__main__":
    main()

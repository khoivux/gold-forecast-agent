"""Round 18: explaining the volatility model by concept, regime by regime.

This thesis is about online continual learning AND explainable AI, and until
now module 3 had produced no explanation of anything. The volatility model is
the place to start: it is the only model here with genuine skill, so its
explanations describe something real (explaining the return model would be
explaining noise).

For a linear model the attribution needs no approximation. The prequential
loop standardises every feature causally — running mean subtracted, running
standard deviation divided, transform applied before the statistics are
updated — so the input ``x_j`` is already "distance from the past average" in
comparable units, and

    a_j(t) = w_j(t) * x_j(t)

is the exact Shapley value of feature j against that baseline. Attributions are
summed by concept using ``module-2/config/concepts.yaml`` (the team's concept
map, not a list in this file — AGENTS.md), turned into shares of the total at
each session, and averaged within each of the eight pre-registered regimes.

The question that ties this to continual learning: when the explanation
changes between regimes, is it the DATA moving or the MODEL changing its mind?
Round 17 found the volatility relationship stable — a model frozen in 2008 was
as accurate as the online learner for 17 years. Comparing the explanations of
the online model with those of the frozen one, on the same inputs, answers it.

Pre-registration: ``results/preregistration.log``, round 18.

    python experiments/explain_regimes.py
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

from core.prequential import run_prequential                       # noqa: E402
from core.pretrain import build_pretrain_matrix, fit_batch_linear  # noqa: E402
from data_io.align import load                                     # noqa: E402
from experiments.regime_library import HORIZON, task_setup         # noqa: E402
from experiments.run_experiment import build_learners              # noqa: E402
from features.online_features import OnlineFeatureBuilder          # noqa: E402
from learners.base import BaseLearner                              # noqa: E402
from learners.online import build_schema, make_learner, seed_linear_weights  # noqa: E402

# ROOT = module-3/experiments (code cũ đã gom vào đây ngày 09/11/2026) → lên hai cấp mới tới gốc repo.
CONCEPTS = ROOT.parent.parent / "module-2" / "config" / "concepts.yaml"

SURFACE, INK, INK2, MUTED = "#fcfcfb", "#0b0b0b", "#52514e", "#898781"
# Sequential blue ramp from the dataviz reference palette, 100 -> 700.
RAMP = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]


class Recorder(BaseLearner):
    """Pass-through learner that logs the input and the weights it predicts with."""

    def __init__(self, inner: BaseLearner, name: str):
        super().__init__(name)
        self.inner = inner
        self.x: list[np.ndarray] = []
        self.w: list[np.ndarray] = []

    def predict(self, x: np.ndarray) -> float:
        state = self.inner.get_state()
        self.x.append(np.asarray(x, dtype=float).copy())
        self.w.append(state[0].copy() if state is not None
                      else np.full(len(x), np.nan))
        return self.inner.predict(x)

    def learn(self, x: np.ndarray, y: float) -> None:
        self.inner.learn(x, y)
        self.samples_touched = self.inner.samples_touched

    def get_state(self):
        return self.inner.get_state()


def concept_map(names: list[str]) -> dict[str, str]:
    concepts = yaml.safe_load(CONCEPTS.read_text(encoding="utf-8"))["concepts"]
    mapping = {}
    for concept, body in concepts.items():
        if body.get("owner") != "M3":
            continue
        for feat in body.get("features", []):
            mapping[feat] = concept.replace(" (M3 daily)", "")
    missing = [n for n in names if n not in mapping]
    if missing:
        raise ValueError(f"features without a concept in concepts.yaml: {missing}")
    return mapping


def shares(x: np.ndarray, w: np.ndarray, names: list[str],
           mapping: dict[str, str]) -> pd.DataFrame:
    """Per-session share of the explanation carried by each concept.

    The concept's own Shapley value in a linear model is the SIGNED sum of its
    members' contributions; the magnitude is taken only after summing.

    The first run of this script took |w_j * x_j| per feature and summed those.
    That destroys the cancellation inside a concept and inflates concepts with
    many features: it ranked Market Momentum (10 features) first with 49% of
    the explanation of a VOLATILITY model, while ablation (round 18b) showed
    removing it raises RelMAE by only 0.021 against 0.169 for Volatility
    Persistence. The signed group sum matches the ablation ranking (Spearman
    0.96 against 0.86). Module 2's context_engine.py already aggregates this
    way; this file was the one that was wrong.
    """
    contrib = pd.DataFrame(w * x, columns=names)
    by_concept = contrib.T.groupby(lambda n: mapping[n]).sum().T.abs()
    total = by_concept.sum(axis=1).replace(0, np.nan)
    return by_concept.div(total, axis=0)


def main() -> None:
    config = yaml.safe_load(
        (ROOT / "config/online_config.yaml").read_text(encoding="utf-8"))
    frame = load(ROOT / config["data"]["processed_file"])
    cfg, names, kind, target_fn, scale, _ = task_setup("volatility", config)
    mapping = concept_map(names)
    regimes = cfg["regimes"]

    # Same batch fit seeds both models: one keeps learning, one never does.
    feats, labels = build_pretrain_matrix(
        frame, names, pd.Timestamp(cfg["split"]["pretrain_end"]), horizon=HORIZON,
        vol_window=cfg["target"]["vol_window"],
        clip_sigma=cfg["features"]["winsorize_sigma"],
        scale_target=scale, target_fn=target_fn)
    coef, intercept = fit_batch_linear(feats, labels, cfg["learner"]["huber_delta"])
    schema = build_schema(names)
    online = make_learner(kind, schema, cfg, "M2-raw")
    seed_linear_weights(online, coef, intercept)
    rec = Recorder(online, "M2-raw")

    args = SimpleNamespace(learner=kind, task="volatility", features="")
    learners, learn_from, _ = build_learners(cfg, frame, names, args, target_fn,
                                             scale, HORIZON)
    learners = {"B1": learners["B1"], "M2-raw": rec}
    learn_from = {"B1": learn_from["B1"], "M2-raw": learn_from["M2"]}

    run_prequential(
        frame=frame, learners=learners, feature_names=names, horizon=HORIZON,
        eval_start=pd.Timestamp(cfg["split"]["eval_start"]),
        vol_window=cfg["target"]["vol_window"],
        clip_sigma=cfg["features"]["winsorize_sigma"], learn_from=learn_from,
        scale_target=scale, target_fn=target_fn,
        builder=OnlineFeatureBuilder(names, vol_window=cfg["target"]["vol_window"]),
    )

    # Readiness is monotone, so the k-th recorded call is the k-th ready session
    # counted from the end of the frame.
    dates = frame.index[len(frame) - len(rec.x):]
    X, W = np.vstack(rec.x), np.vstack(rec.w)
    keep = dates >= pd.Timestamp(cfg["split"]["eval_start"])
    X, W, dates = X[keep], W[keep], dates[keep]
    W_static = np.tile(coef, (len(X), 1))

    s_online = shares(X, W, names, mapping).set_index(dates)
    s_static = shares(X, W_static, names, mapping).set_index(dates)

    def by_regime(s: pd.DataFrame) -> pd.DataFrame:
        rows = {}
        for r in regimes:
            lo = pd.Timestamp(r["start"])
            hi = pd.Timestamp(r["end"]) if r["end"] else s.index.max()
            rows[f"R{r['id']}"] = s.loc[(s.index >= lo) & (s.index <= hi)].mean()
        return pd.DataFrame(rows)

    m_on, m_st = by_regime(s_online), by_regime(s_static)
    order = m_on.mean(axis=1).sort_values(ascending=False).index
    m_on, m_st = m_on.loc[order], m_st.loc[order]

    print("Ty phan dong gop theo concept, MO HINH ONLINE (cot = che do):")
    print((100 * m_on).round(1).to_string())
    print("\nTy phan dong gop theo concept, MO HINH DONG BANG 2008:")
    print((100 * m_st).round(1).to_string())
    print("\nConcept troi nhat moi che do (online): " + "  ".join(
        f"{c}:{m_on[c].idxmax()}" for c in m_on.columns))

    corr = float(np.corrcoef(m_on.to_numpy().ravel(), m_st.to_numpy().ravel())[0, 1])
    # How much do the regime profiles themselves move? Spread across regimes,
    # per concept, for each model.
    spread_on = float((m_on.max(axis=1) - m_on.min(axis=1)).mean())
    spread_st = float((m_st.max(axis=1) - m_st.min(axis=1)).mean())
    weight_drift = float(np.mean(np.abs(W[-1] - coef)) / np.mean(np.abs(coef)))

    m_on.to_csv(ROOT / "results" / "explain_regimes_online.csv")
    m_st.to_csv(ROOT / "results" / "explain_regimes_static.csv")
    plot(m_on, m_st, corr, ROOT / "results" / "figures" / "explain_regimes.png")

    print(f"\n  Bien do ty phan giua cac che do (TB moi concept): online "
          f"{100 * spread_on:.1f} diem %, dong bang {100 * spread_st:.1f} diem %")
    print(f"  Trong so online 2026 lech khoi trong so 2008: {100 * weight_drift:.0f}% "
          "(TB |chenh| / TB |w_2008|)")
    print(f"\n{'=' * 80}\n  PHAN QUYET THEO TIEU CHI DA DANG KY\n{'=' * 80}")
    print(f"  Tuong quan hai ma tran ty phan concept x che do: {corr:.3f}")
    print("  -> " + ("thay doi giai thich do DU LIEU (>= 0.90)" if corr >= 0.90
                     else "mo hinh doi y DONG GOP DANG KE (< 0.90)"))
    print("\nWrote -> results/explain_regimes_*.csv, results/figures/explain_regimes.png")


def plot(m_on: pd.DataFrame, m_st: pd.DataFrame, corr: float, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    cmap = LinearSegmentedColormap.from_list("seq_blue", RAMP)
    vmax = float(max(m_on.max().max(), m_st.max().max()))
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6), dpi=150, sharey=True)
    fig.patch.set_facecolor(SURFACE)
    for ax, m, title in ((axes[0], m_on, "Mô hình học online (trọng số thay đổi)"),
                         (axes[1], m_st, "Mô hình đóng băng từ 2008")):
        ax.set_facecolor(SURFACE)
        ax.imshow(m.to_numpy(), cmap=cmap, vmin=0, vmax=vmax, aspect="auto")
        ax.set_xticks(range(m.shape[1]))
        ax.set_xticklabels(m.columns, color=INK2, fontsize=8.5)
        ax.set_yticks(range(m.shape[0]))
        ax.set_yticklabels(m.index, color=INK2, fontsize=8.5)
        ax.set_title(title, color=INK, fontsize=10, loc="left")
        for i in range(m.shape[0]):
            for j in range(m.shape[1]):
                v = m.iat[i, j]
                # Ink flips to the surface colour on the dark end of the ramp.
                ax.text(j, i, f"{100 * v:.0f}", ha="center", va="center", fontsize=7.5,
                        color=SURFACE if v > 0.55 * vmax else INK)
        for side in ax.spines.values():
            side.set_visible(False)
        ax.tick_params(length=0)
    fig.suptitle("Tỷ phần đóng góp (%) theo concept, mô hình biến động, 8 chế độ thị trường "
                 f"— tương quan hai bản đồ {corr:.2f}",
                 color=INK, fontsize=11, x=0.01, ha="left")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)


if __name__ == "__main__":
    main()

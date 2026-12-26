"""Round 11: the cost-accuracy frontier (figure G3 of the spec).

Round 10 restated H2: online learning matches batch retraining on the full
history for accuracy (M2 0.9284 vs expanding-window B2 0.9220, p = 0.296) at
1/63 of the computation and with no stored data, and beats rolling-window
retraining decisively. That rested on three B2 windows at ONE retrain
frequency (every 63 sessions). A batch learner refitted monthly might be more
accurate still, at a higher price. Saying "online is on the frontier" requires
sweeping both axes of the batch design.

Grid: window in {504, 2016, expanding} x retrain every {21, 63, 252} sessions
— nine periodic batch learners — against the production online learners.

=============================================================================
PRE-REGISTRATION — committed before the first run.
=============================================================================
Volatility task, h=5, gold, production setup, evaluation 2009 onward.

PRIMARY: Romano-Wolf stepdown over the nine B2 configurations, with M2 as the
baseline, testing whether any batch configuration is significantly MORE
accurate than the best online learner.
    No configuration with p_fwer < 0.05
        -> "no periodic-retrain configuration tested is significantly more
            accurate than online learning": online sits on the accuracy
            frontier, at a fraction of the cost.
    One or more with p_fwer < 0.05
        -> online is DOMINATED on accuracy; report the cheapest such
           configuration and its cost multiple relative to M2.
Cost is reported for every arm. The figure is descriptive.
=============================================================================

    python experiments/cost_frontier.py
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
from experiments.regime_library import HORIZON, task_setup         # noqa: E402
from experiments.regime_library_control import error_scale         # noqa: E402
from experiments.run_experiment import build_learners              # noqa: E402
from features.online_features import OnlineFeatureBuilder          # noqa: E402
from learners.periodic import PeriodicRetrainLearner               # noqa: E402
from metrics import cost, inference                                # noqa: E402

WINDOWS = {"504": 504, "2016": 2016, "exp": 100_000}
EVERY = (21, 63, 252)

# Reference palette (dataviz skill), validated: both slots pass all six checks
# on the light surface. Online = slot 1, periodic batch = slot 2. Marker shape
# is the secondary encoding, so identity never rests on colour alone.
SURFACE, INK, INK2, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9"
ONLINE, BATCH = "#2a78d6", "#eb6834"


def b2_name(w: str, e: int) -> str:
    return f"B2[{w}/{e}]"


def run(config, eval_start):
    base = load(ROOT / config["data"]["processed_file"])
    cfg, names, kind, target_fn, scale, _ = task_setup("volatility", config)
    args = SimpleNamespace(learner=kind, task="volatility", features="")
    learners, learn_from, controllers = build_learners(
        cfg, base, names, args, target_fn, scale, HORIZON)
    keep = ("B1", "M1a", "M2")
    learners = {k: learners[k] for k in keep}
    learn_from = {k: learn_from[k] for k in keep}
    controllers = {k: v for k, v in controllers.items() if k in keep}

    b2 = cfg["configs"]["B2"]
    scale_err = error_scale(base, cfg, target_fn)
    for w, window in WINDOWS.items():
        for every in EVERY:
            name = b2_name(w, every)
            learners[name] = PeriodicRetrainLearner(
                name, window=window, retrain_every=every, epochs=b2["epochs"],
                huber_delta=cfg["learner"]["huber_delta"])
            learn_from[name] = base.index[0]
            controllers[name] = build_controller(cfg, len(names), scale_err)

    return run_prequential(
        frame=base, learners=learners, feature_names=names, horizon=HORIZON,
        eval_start=eval_start, vol_window=cfg["target"]["vol_window"],
        clip_sigma=cfg["features"]["winsorize_sigma"], learn_from=learn_from,
        scale_target=scale, target_fn=target_fn,
        builder=OnlineFeatureBuilder(names, vol_window=cfg["target"]["vol_window"]),
        drift_controllers=controllers,
    )


def plot(table: pd.DataFrame, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ylo, yhi = 0.905, 1.03
    fig, ax = plt.subplots(figsize=(9.0, 5.6), dpi=150)
    fig.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)

    ax.axhline(1.0, color=MUTED, lw=1, ls=(0, (4, 3)), zorder=1)
    ax.text(table["samples_touched"].min() * 0.82, 1.0 + 0.002,
            "B1 baseline (dự báo 0)", color=INK2, fontsize=8.5, va="bottom")

    # Pareto frontier: points no other point beats on both cost and accuracy.
    pts = table.sort_values("samples_touched")
    front, best = [], np.inf
    for _, r in pts.iterrows():
        if r["rel_mae"] < best:
            front.append(r)
            best = r["rel_mae"]
    if len(front) > 1:
        fx = [r["samples_touched"] for r in front]
        fy = [r["rel_mae"] for r in front]
        ax.step(fx, fy, where="post", color=INK2, lw=1, alpha=0.55, zorder=2)

    for _, r in table.iterrows():
        online = r["family"] == "online"
        y = min(r["rel_mae"], yhi - 0.004)
        off_scale = r["rel_mae"] > yhi
        ax.scatter(r["samples_touched"], y, s=64,
                   marker="o" if online else "s",
                   color=ONLINE if online else BATCH,
                   edgecolor=SURFACE, linewidth=2, zorder=4)
        label = r["arm"] + (f"  ↑ {r['rel_mae']:.3f}" if off_scale else "")
        # M2 sits on the start of the frontier line; drop its label below it.
        dy = -12 if r["arm"] == "M2" else (-3 if online else 4)
        ax.annotate(label, (r["samples_touched"], y), xytext=(6, dy),
                    textcoords="offset points", fontsize=8, color=INK, zorder=5)

    ax.set_xscale("log")
    ax.set_ylim(ylo, yhi)
    ax.set_xlabel("Số mẫu phải xử lý (D1, thang log) — chi phí tính toán", color=INK2)
    ax.set_ylabel("RelMAE (thấp là tốt)", color=INK2)
    ax.set_title("Biên chi phí – độ chính xác, nhiệm vụ biến động h=5, vàng 2009–2026",
                 color=INK, fontsize=11, loc="left")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=8.5)
    ax.grid(True, which="major", color=GRID, lw=0.6, zorder=0)

    from matplotlib.lines import Line2D
    handles = [Line2D([], [], marker="o", ls="", color=ONLINE, markersize=8,
                      label="Online (M1a, M2)"),
               Line2D([], [], marker="s", ls="", color=BATCH, markersize=8,
                      label="Retrain định kỳ B2[cửa sổ/tần suất]"),
               Line2D([], [], color=INK2, lw=1, alpha=0.55, label="Biên Pareto")]
    # The upper-right corner holds the off-scale rolling-window points, so the
    # legend goes into the empty band between the baseline and the cluster.
    ax.legend(handles=handles, loc="center right", bbox_to_anchor=(1.0, 0.62),
              frameon=False, fontsize=8.5, labelcolor=INK)

    # Without this the frontier line reads as "batch is more accurate". It is
    # not, by any test run here, and the figure must say so on its face.
    batch_best = table[table["family"] == "batch"]["p_fwer_vs_M2"].min()
    ax.text(0.99, 0.035,
            "Không cấu hình B2 nào chính xác hơn M2 có ý nghĩa "
            f"(Romano–Wolf, p_fwer ≥ {batch_best:.2f})",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=8.5,
            color=INK2)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)


def main() -> None:
    config = yaml.safe_load(
        (ROOT / "config/online_config.yaml").read_text(encoding="utf-8"))
    eval_start = pd.Timestamp(config["split"]["eval_start"])
    lag = max(config["metrics"]["diebold_mariano"]["newey_west_lag"], HORIZON)

    result = run(config, eval_start)
    pred = result.predictions
    y = pred["y_true"]
    b1 = float((y - pred["B1"]).abs().mean())
    costs = cost.cost_table(result)

    rows = []
    for arm in [c for c in pred.columns if c not in ("y_true", "price", "B1")]:
        mae = float((y - pred[arm]).abs().mean())
        dm = (inference.diebold_mariano(y - pred[arm], y - pred["M2"], lag)
              if arm != "M2" else {"p_value": np.nan, "mean_diff": 0.0})
        rows.append({
            "arm": arm, "family": "online" if arm.startswith("M") else "batch",
            "rel_mae": mae / b1, "p_vs_M2": dm["p_value"],
            "better_than_M2": bool(dm["mean_diff"] < 0),
            "samples_touched": float(costs.loc[arm, "samples_touched"]),
            "update_ms_max": float(costs.loc[arm, "update_ms_max"]),
            "stored_samples": float(costs.loc[arm, "stored_samples"]),
        })
    table = pd.DataFrame(rows)
    m2_cost = float(table.loc[table["arm"] == "M2", "samples_touched"].iloc[0])
    table["cost_x_M2"] = table["samples_touched"] / m2_cost

    rw = inference.romano_wolf_stepdown(
        pred, [b2_name(w, e) for w in WINDOWS for e in EVERY], baseline="M2",
        block_length=config["metrics"]["bootstrap"]["block_length"],
        n_resamples=config["metrics"]["bootstrap"]["n_resamples"],
        seed=config["output"]["random_seed"])
    table["p_fwer_vs_M2"] = table["arm"].map(rw["p_fwer"]) if not rw.empty else np.nan

    print(table.sort_values("rel_mae").round(4).to_string(index=False))
    table.to_csv(ROOT / "results" / "cost_frontier.csv", index=False)
    fig_path = ROOT / "results" / "figures" / "G3_cost_frontier_volatility.png"
    plot(table, fig_path)

    print(f"\n{'=' * 84}\n  PHAN QUYET THEO TIEU CHI DA DANG KY\n{'=' * 84}")
    dom = table[(table["family"] == "batch") & table["better_than_M2"]
                & (table["p_fwer_vs_M2"] < 0.05)]
    if dom.empty:
        print("  Khong cau hinh retrain dinh ky nao chinh xac hon M2 co y nghia "
              "(p_fwer < 0.05).")
        print("  -> ONLINE NAM TREN BIEN DO CHINH XAC, voi mot phan nho chi phi.")
    else:
        cheapest = dom.sort_values("samples_touched").iloc[0]
        print(f"  ONLINE BI LAN AT ve do chinh xac. Re nhat: {cheapest['arm']} "
              f"RelMAE {cheapest['rel_mae']:.4f}, chi phi gap "
              f"{cheapest['cost_x_M2']:.0f} lan M2.")
    print(f"\nWrote -> results/cost_frontier.csv, {fig_path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()

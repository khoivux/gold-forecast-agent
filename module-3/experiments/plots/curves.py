"""The three figures of the report.

G1  Fading error over time, all configurations, with the seven regime
    transitions marked. The most important picture in the thesis: it is where
    a reader sees a model decay and recover.
G2  Q_t against the baseline. Below zero means currently winning.
G3  The cost-accuracy frontier. If an online configuration sits below and to
    the left of the B2 curve, online learning dominates and no amount of
    retraining frequency fixes it.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd              # noqa: E402

COLOURS = {
    "B1": "#8c8c8c",
    "B2": "#d1495b",
    "M1a": "#2e86ab",
    "M1b": "#7fb8d3",
    "M2": "#1b7f5c",
}
STYLES = {"B1": "--", "B2": "-.", "M1a": "-", "M1b": "-", "M2": "-"}


def _style(name: str) -> dict:
    return {
        "color": COLOURS.get(name, "#444444"),
        "linestyle": STYLES.get(name, "-"),
        "linewidth": 1.4 if name.startswith("M") else 1.1,
        "label": name,
    }


def g1_fading_error(
    curves: dict[str, pd.Series], transitions: list[pd.Timestamp], out: Path, title: str
) -> None:
    fig, ax = plt.subplots(figsize=(12, 5.5))
    for name, series in curves.items():
        ax.plot(series.index, 100.0 * series, **_style(name))

    for i, transition in enumerate(transitions, start=1):
        ax.axvline(transition, color="#bbbbbb", linewidth=0.8, zorder=0)
        ax.text(transition, ax.get_ylim()[1], f"T{i}", fontsize=7,
                color="#777777", ha="center", va="bottom")

    ax.set_title(f"G1 — fading error (alpha = 0.995), {title}")
    ax.set_ylabel("fading MAE (%)")
    ax.set_xlabel("")
    ax.legend(ncol=5, fontsize=9, frameon=False)
    ax.grid(alpha=0.25, linewidth=0.5)
    fig.tight_layout()
    fig.savefig(out, dpi=140)
    plt.close(fig)


def g2_q_statistic(
    curves: dict[str, pd.Series], transitions: list[pd.Timestamp], out: Path, title: str
) -> None:
    fig, ax = plt.subplots(figsize=(12, 5.0))
    for name, series in curves.items():
        if name == "B1":
            continue
        ax.plot(series.index, series, **_style(name))

    ax.axhline(0.0, color="#8c8c8c", linestyle="--", linewidth=1.0)
    for transition in transitions:
        ax.axvline(transition, color="#bbbbbb", linewidth=0.8, zorder=0)

    ax.set_title(f"G2 — Q_t against B1 (below zero = beating the baseline), {title}")
    ax.set_ylabel("Q_t")
    ax.legend(ncol=4, fontsize=9, frameon=False)
    ax.grid(alpha=0.25, linewidth=0.5)
    fig.tight_layout()
    fig.savefig(out, dpi=140)
    plt.close(fig)


def g3_cost_frontier(table: pd.DataFrame, out: Path, title: str) -> None:
    """X: sample touches (log). Y: RelMAE. B2 is a point here, not yet a curve.

    Re-running B2 at several retrain frequencies turns it into the frontier the
    spec asks for; with a single frequency the plot still shows whether the
    online configurations sit below and to the left of it.
    """
    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    for name, row in table.iterrows():
        if row["samples_touched"] <= 0:
            continue
        ax.scatter(row["samples_touched"], row["rel_mae"], s=90,
                   color=COLOURS.get(name, "#444444"), zorder=3)
        ax.annotate(name, (row["samples_touched"], row["rel_mae"]),
                    textcoords="offset points", xytext=(8, 4), fontsize=10)

    ax.axhline(1.0, color="#8c8c8c", linestyle="--", linewidth=1.0)
    ax.text(ax.get_xlim()[0], 1.0, " baseline B1", fontsize=8,
            color="#8c8c8c", va="bottom")
    ax.set_xscale("log")
    ax.set_xlabel("sample touches (log scale)  —  lower is cheaper")
    ax.set_ylabel("RelMAE  —  lower is more accurate")
    ax.set_title(f"G3 — cost vs accuracy, {title}")
    ax.grid(alpha=0.25, linewidth=0.5)
    fig.tight_layout()
    fig.savefig(out, dpi=140)
    plt.close(fig)


def b2_ageing(curve: pd.DataFrame, out: Path, rate: float) -> None:
    """MAE by model age. A rising line is the case for online learning."""
    if curve.empty:
        return
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ax.plot(curve.index, 100.0 * curve["mae"], marker="o",
            color=COLOURS["B2"], linewidth=1.4)
    ax.set_xlabel("sessions since B2 was last retrained")
    ax.set_ylabel("MAE (%)")
    ax.set_title(f"B2 ageing — rate {rate:+.2f}% (second half of cycle vs first)")
    ax.grid(alpha=0.25, linewidth=0.5)
    fig.tight_layout()
    fig.savefig(out, dpi=140)
    plt.close(fig)

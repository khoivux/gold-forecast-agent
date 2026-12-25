"""Vẽ đường cong prequential của P1 / P2 / P3 (thiết kế A, 4 model, gộp 5 seed) từ dự báo đã lưu.

Bổ sung sau kết quả (quy tắc L10), chỉ để đối chiếu; chỉ đọc ``final/results/A``, không chạy lại gì.

Hai cách nhìn, mỗi model một hàng:

- **Trái, MAE prequential có hệ số quên** (Gama và cộng sự, 2013): ``S_i = α·S_{i−1} + |e_i|``,
  ``N_i = α·N_{i−1} + 1``, đường cong = ``S_i / N_i``. α = 0,995, nhớ hiệu dụng khoảng 200 phiên. Cho thấy mức sai số
  từng giai đoạn. Ba pipeline gần như chồng lên nhau vì sai số do biến động thị trường quyết định.
- **Phải, chênh lệch tích luỹ so với P2:** ``Σ (|e_X| − |e_P2|)``. Đi lên là X đang thua P2, đi xuống là đang thắng.
  Độ dốc cho biết thắng/thua ở giai đoạn nào; giá trị cuối chia số phiên chính là chênh MAE toàn kỳ.

Đường dọc mảnh: các lần P3 xác nhận drift (seed 1 của model đó).

Chạy từ ``module-3/``::

    python -m experiments.p3_trials.prequential_curve
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from final.experiment.config import RESULTS_DIR

OUT = Path(__file__).resolve().parent / "results" / "prequential_curve"
DESIGN = "A"
MODELS = {"sgd": "M-SGD", "pa": "M-PA", "arf": "M-ARF", "sgbr": "M-SGBR"}
SEEDS = (1, 2, 3, 4, 5)
ALPHA = 0.995
SKIP = 20          # số phiên đầu không vẽ ở panel trái
# bảng màu tham chiếu (dataviz/references/palette.md), slot cố định theo pipeline
COLORS = {"p1": "#257de0", "p2": "#f47230", "p3": "#00b894"}
NAMES = {"p1": "P1 (đóng băng)", "p2": "P2 (online)", "p3": "P3 (online + continual)", "zero": "Dự báo 0"}
INK, INK_2, GRID = "#191919", "#666666", "#e6e6e6"


def fading(errors: np.ndarray, alpha: float) -> np.ndarray:
    """MAE prequential có hệ số quên α."""
    s = n = 0.0
    out = np.empty_like(errors)
    for i, e in enumerate(errors):
        s = alpha * s + e
        n = alpha * n + 1.0
        out[i] = s / n
    return out


def load(model: str) -> tuple[pd.DatetimeIndex, dict[str, np.ndarray], list[pd.Timestamp]]:
    """|sai số| mỗi phiên (×100, trung bình 5 seed) của P1, P2, P3 và dự báo 0; các lần drift seed 1."""
    runs = [pd.read_csv(RESULTS_DIR / DESIGN / model / f"seed{s}" / "predictions.csv", index_col=0,
                        parse_dates=True) for s in SEEDS]
    y = runs[0]["y"].to_numpy()
    errors = {p: np.mean([np.abs(y - r[p].to_numpy()) for r in runs], axis=0) * 100 for p in ("p1", "p2", "p3")}
    errors["zero"] = np.abs(y) * 100
    events = pd.read_csv(RESULTS_DIR / DESIGN / model / "seed1" / "drift_events.csv", parse_dates=["timestamp"])
    return runs[0].index, errors, list(events["timestamp"])


def style(ax: plt.Axes) -> None:
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#c8c8c8")
    ax.tick_params(colors=INK_2, labelsize=8.5)
    ax.xaxis.set_major_locator(mdates.YearLocator(3))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK})
    fig, axes = plt.subplots(len(MODELS), 2, figsize=(13, 12.5), sharex=True,
                             gridspec_kw={"width_ratios": [1, 1], "hspace": 0.38, "wspace": 0.16})
    rows = []
    for r, (model, label) in enumerate(MODELS.items()):
        dates, errors, events = load(model)
        left, right = axes[r]
        for ax in (left, right):
            style(ax)
            for e in events:
                ax.axvline(e, color="#9c9c9c", linewidth=0.8, linestyle=(0, (2, 2)), zorder=1)

        show = slice(SKIP, None)   # bỏ vài phiên đầu khi trung bình có hệ số quên chưa ổn định (chỉ khi vẽ)
        left.plot(dates[show], fading(errors["zero"], ALPHA)[show], color="#9c9c9c", linewidth=1.2,
                  linestyle="--", label=NAMES["zero"], zorder=2)
        for p in ("p1", "p2", "p3"):
            left.plot(dates[show], fading(errors[p], ALPHA)[show], color=COLORS[p], linewidth=1.6, label=NAMES[p],
                      zorder=3)
        left.set_title(f"{label} · MAE prequential (α = {ALPHA})", loc="left", fontsize=10.5, color=INK)
        left.set_ylabel("MAE, % lợi suất", color=INK_2, fontsize=9)

        right.axhline(0, color=COLORS["p2"], linewidth=1.4, zorder=2)   # P2 là mốc 0
        ends = {}
        for p in ("p1", "p3"):
            cum = np.cumsum(errors[p] - errors["p2"])
            right.plot(dates, cum, color=COLORS[p], linewidth=1.8, zorder=3)
            ends[p] = cum[-1]
            rows.append({"model": model, "pipeline": p, "cum_vs_p2": cum[-1],
                         "mae_diff_pct": (errors[p].mean() / errors["p2"].mean() - 1) * 100})
        gap = 0.06 * np.ptp(right.get_ylim())   # nhãn cuối: tách ra nếu hai đường kết thúc sát nhau
        hi, lo = max(ends, key=ends.get), min(ends, key=ends.get)
        place = {hi: ends[hi], lo: ends[lo]}
        if ends[hi] - ends[lo] < gap:
            mid = (ends[hi] + ends[lo]) / 2
            place = {hi: mid + gap / 2, lo: mid - gap / 2}
        for p, value in ends.items():
            right.annotate(f"{value:+.1f}", (dates[-1], place[p]), xytext=(4, 0), textcoords="offset points",
                           va="center", fontsize=8.5, color=INK, annotation_clip=False)
        right.set_title(f"{label} · Σ(|e| − |e P2|), mốc 0 = P2, lên = thua P2", loc="left", fontsize=10.5, color=INK)
        right.set_ylabel("điểm %, tích luỹ", color=INK_2, fontsize=9)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False, fontsize=9.5,
               bbox_to_anchor=(0.5, 0.935))
    fig.subplots_adjust(top=0.89)
    fig.text(0.5, 0.005, "Đường dọc đứt: các lần P3 xác nhận drift (seed 1). Trung bình 5 seed, thiết kế A, "
             "test 2009 – 2026. Bổ sung sau kết quả, chỉ để đối chiếu.", ha="center", fontsize=8.5, color=INK_2)
    fig.savefig(OUT / "prequential_curve.png", dpi=150, bbox_inches="tight", facecolor="white")
    pd.DataFrame(rows).to_csv(OUT / "summary.csv", index=False, float_format="%.4f")
    print(pd.DataFrame(rows).round(3).to_string(index=False))
    print("đã vẽ", OUT / "prequential_curve.png")


if __name__ == "__main__":
    main()

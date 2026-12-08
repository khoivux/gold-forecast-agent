"""Hình cho chương kết quả của luận văn, vẽ CHỈ từ các file kết quả đã lưu.

Không chạy lại thí nghiệm, không ghi vào file kết quả nào: chỉ đọc ``final/results/`` (dự báo, mốc drift, trọng số,
ma trận quên của từng lượt chạy; ``<thiết kế>/summary/drift_hits.csv``; ``metrics_all_pipelines.csv``), cấu hình trong
``final/config/`` và snapshot dữ liệu (giá vàng, ``vol_20``). Ghi PNG 200 dpi vào ``final/results/figures/``:

1. ``fig1_cum_abs_error_A_sgd.png``: chênh |sai số| cộng dồn P2 − P1 và P3 − P2 theo thời gian (thiết kế A, SGD,
   seed 1), nền 8 chế độ D8. Giá trị cuối ÷ số phiên = chênh MAE trong ``metrics_all_pipelines.md``.
2. ``fig2_drift_volatility_A_sgd.png``: các lần P3 tự báo drift (SGD, A, seed 1) trên giá vàng và độ biến động 20
   phiên, kèm mốc sự kiện D9 và cửa sổ trúng 60 phiên sau mỗi sự kiện.
3. ``fig3_weights_by_concept_A_sgd.png``: đường đi trọng số SGD của P2 và P3, cộng theo 10 concept trong
   ``concepts.yaml`` (đọc từ YAML).
4. ``fig4_mae_vs_hist_mean.png``: MAE so với trung bình lịch sử (%) của 4 model × 5 pipeline × 5 thiết kế, seed 1.
5. ``fig5_forgetting_A_sgd.png``: ma trận quên 8 × 8 (D5) của SGD, P2 và P3, theo % so với lúc vừa học xong chế độ.
6. ``fig6_A_vs_hist_mean.png``: thiết kế A, 4 model × (P1, P2, P3, P3 không replay) so với trung bình lịch sử theo
   MAE, MSE, RMSE (%) và DA (điểm %), seed 1.

Quy tắc L10: các hình đều vẽ sau khi đã có kết quả. Phần không thuộc protocol (đường cộng dồn, đường biến động, trọng
số, so với trung bình lịch sử, hai biến thể P3) được ghi "bổ sung sau kết quả, chỉ để đối chiếu" ngay trên hình.

Chạy từ ``module-3/``::

    python -m final.experiment.figures                 # cả 5 hình
    python -m final.experiment.figures --only 2 4      # một vài hình
    python -m final.experiment.figures --bare          # bỏ tiêu đề, dòng hướng dẫn và ghi chú (để chèn vào luận văn)
"""

from __future__ import annotations

import argparse
import json
import textwrap
from collections.abc import Callable
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.axes import Axes
from matplotlib.colors import LinearSegmentedColormap, Normalize, to_rgb
from matplotlib.dates import DateFormatter, YearLocator
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from matplotlib.ticker import FixedLocator, FuncFormatter, MultipleLocator, NullLocator

from final.snapshot import load_snapshot
from final.experiment.config import RESULTS_DIR, load_experiment
from final.experiment.report import MODEL
from final.experiment.run import MODELS, run_dir
from final.experiment.tables import BEST, DEMO, DESIGNS, PIPELINES
from final.experiment.variants import NAMES, VARIANTS
from final.features.schema import load_concepts

OUT_DIR = RESULTS_DIR / "figures"
DPI = 200
WIDTH = 6.8                                  # inch, vừa khổ chữ A4 của luận văn
DESIGN, MODEL_KEY, SEED = "A", BEST[0], 1    # thiết kế chính, SGD (model tốt nhất, cũng là model demo), seed chính
SCALE = 1.0                                  # hình 4: thang màu cắt ở ±1% (các ô SGBR vượt thang, đọc số trong ô)

# Bảng màu tham chiếu (skill dataviz, chế độ sáng): ô màu 1–2 cho chuỗi, xám cho khung; cặp phân kỳ xanh ↔ đỏ.
INK, INK2, MUTED = "#0b0b0b", "#52514e", "#898781"
GRID, AXIS, NEUTRAL, SURFACE = "#e1e0d9", "#c3c2b7", "#f0efec", "#ffffff"
BLUE, ORANGE, RED = "#2a78d6", "#eb6834", "#e34948"
COLOR = {"p2": BLUE, "p3": ORANGE}
LABEL = {"p2": "P2 (online)", "p3": "P3 (online + continual)"}
KIND = {"relation": "quan hệ", "volatility": "biến động", "mean": "trung bình lợi suất"}
MINUS = "\u2212"
POST_HOC = "Bổ sung sau kết quả, chỉ để đối chiếu"


# ------------------------------------------------------------------------------------------------- định dạng

def vn(x: float, digits: int = 2, sign: bool = False) -> str:
    """Số kiểu Việt Nam: dấu phẩy thập phân, dấu trừ U+2212; ``sign`` thêm dấu + cho số dương (số 0 không dấu)."""
    if round(x, digits) == 0:
        x = 0.0
    text = f"{x:+.{digits}f}" if sign and x != 0 else f"{x:.{digits}f}"
    return text.replace("-", MINUS).replace(".", ",")


def count(n: int) -> str:
    """Số nguyên kiểu Việt Nam (dấu chấm phân nghìn)."""
    return f"{n:,}".replace(",", ".")


def day(date: pd.Timestamp) -> str:
    """Ngày dạng dd/mm/yyyy."""
    return f"{date:%d/%m/%Y}"


def _fonts() -> list[str]:
    """Font sans có dấu tiếng Việt: Segoe UI / Arial nếu máy có, luôn kèm DejaVu Sans (đi cùng matplotlib)."""
    installed = {f.name for f in font_manager.fontManager.ttflist}
    return [name for name in ("Segoe UI", "Arial") if name in installed] + ["DejaVu Sans"]


def style() -> dict:
    """rcParams chung: chữ sans, nét mảnh, lưới và trục nhạt, không viền trên / phải."""
    return {
        "font.family": "sans-serif", "font.sans-serif": _fonts(), "font.size": 8.5,
        "axes.edgecolor": AXIS, "axes.linewidth": 0.8, "axes.labelcolor": INK2, "axes.labelsize": 8.5,
        "axes.titlesize": 9, "axes.titlecolor": INK, "axes.titlelocation": "left",
        "axes.spines.top": False, "axes.spines.right": False, "axes.unicode_minus": True,
        "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.6,
        "xtick.color": AXIS, "ytick.color": AXIS, "xtick.labelcolor": INK2, "ytick.labelcolor": INK2,
        "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.frameon": False, "legend.fontsize": 8,
        "lines.solid_capstyle": "round", "lines.solid_joinstyle": "round",
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    }


def titles(fig: Figure, title: str, subtitle: str, note: str, bare: bool, legend: list | None = None) -> None:
    """Tiêu đề, dòng hướng dẫn đọc và (nếu có) chú giải chung ở trên, ghi chú nguồn ở dưới; chừa chỗ cho chúng trong
    bố cục constrained. ``bare``: chỉ giữ chú giải."""
    width, height = fig.get_size_inches()
    sub = textwrap.wrap(subtitle, int(width * 17.5)) if subtitle and not bare else []
    foot = ([line for part in note.split("\n") for line in textwrap.wrap(part, int(width * 23))]
            if note and not bare else [])
    head = 0.0 if bare else 0.32 + 0.16 * len(sub)                          # inch
    top = (head + (0.28 if legend else 0.0)) / height
    bottom = (0.10 + 0.125 * len(foot)) / height if foot else 0.0
    if top or bottom:
        fig.get_layout_engine().set(rect=(0, bottom, 1, 1 - top - bottom))   # (trái, dưới, rộng, cao)
    if not bare:
        fig.text(0, 1 - 0.04 / height, title, fontsize=11, fontweight="bold", color=INK, va="top")
    if sub:
        fig.text(0, 1 - 0.29 / height, "\n".join(sub), fontsize=8.5, color=INK2, va="top", linespacing=1.35)
    if foot:
        fig.text(0, 0.01 / height, "\n".join(foot), fontsize=7, color=MUTED, va="bottom", linespacing=1.35)
    if legend:
        fig.legend(handles=legend, loc="upper left", bbox_to_anchor=(0, 1 - (head + 0.02) / height),
                   ncols=len(legend), borderaxespad=0, handlelength=1.8)


def year_axis(ax: Axes, step: int = 2) -> None:
    """Trục thời gian: nhãn mỗi ``step`` năm, vạch phụ mỗi năm."""
    ax.xaxis.set_major_locator(YearLocator(step))
    ax.xaxis.set_minor_locator(YearLocator(1))
    ax.xaxis.set_major_formatter(DateFormatter("%Y"))


def signed_ticks(digits: int) -> FuncFormatter:
    """Nhãn vạch có dấu (+0,5 / −0,5), riêng số 0 in là "0" (cho thang màu phân kỳ)."""
    return FuncFormatter(lambda v, _: "0" if abs(v) < 1e-12 else vn(v, digits, sign=True))


def decimal_axis(ax: Axes, digits: int) -> None:
    """Nhãn vạch trục tung dùng dấu phẩy thập phân."""
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: vn(v, digits)))


def diverging(name: str = "blue_red") -> LinearSegmentedColormap:
    """Thang phân kỳ: xanh (âm, tốt hơn) ↔ xám trung tính ↔ đỏ (dương, kém hơn); hai nhánh dựng theo cùng một cách."""
    def arm(pole: str) -> list[tuple[float, float, float]]:
        p, n, k = np.array(to_rgb(pole)), np.array(to_rgb(NEUTRAL)), np.array(to_rgb(INK))
        return [tuple(0.55 * n + 0.45 * p), tuple(p), tuple(0.65 * p + 0.35 * k)]
    blue, red = arm(BLUE), arm(RED)
    return LinearSegmentedColormap.from_list(name, blue[::-1] + [to_rgb(NEUTRAL)] + red)


def ink_on(rgb: tuple[float, ...]) -> str:
    """Màu chữ đọc được trên một ô màu: trắng trên ô đậm, đen trên ô nhạt (theo độ sáng tương đối)."""
    def linear(c: float) -> float:
        return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4
    r, g, b = (linear(c) for c in rgb[:3])
    return "white" if 0.2126 * r + 0.7152 * g + 0.0722 * b < 0.30 else INK


def source(*paths: Path) -> str:
    """'Nguồn: a, b' với đường dẫn tính từ ``final/``."""
    final = RESULTS_DIR.parent
    return "Nguồn: " + ", ".join(p.relative_to(final).as_posix() for p in paths) + "."


# --------------------------------------------------------------------------------------------------- dữ liệu

def predictions(design: str = DESIGN, model: str = MODEL_KEY, seed: int = SEED) -> pd.DataFrame:
    """Dự báo của một lượt chạy (cột y, p1, p2, p3, exam, regime, roll)."""
    return pd.read_csv(run_dir(design, model, seed) / "predictions.csv", index_col="timestamp", parse_dates=True)


def drift_events(design: str = DESIGN, model: str = MODEL_KEY, seed: int = SEED) -> pd.DataFrame:
    """Các lần P3 xác nhận drift (timestamp, kinds, scored)."""
    return pd.read_csv(run_dir(design, model, seed) / "drift_events.csv", parse_dates=["timestamp"])


def cumulative_gap(frame: pd.DataFrame, later: str, earlier: str) -> pd.Series:
    """Σ(|e_later| − |e_earlier|) cộng dồn theo phiên, đơn vị điểm % (âm = ``later`` tốt hơn).

    Giá trị cuối ÷ số phiên = MAE(later) − MAE(earlier)."""
    y = frame["y"]
    return 100 * ((y - frame[later]).abs() - (y - frame[earlier]).abs()).cumsum()


def regime_spans(frame: pd.DataFrame) -> list[tuple[int, pd.Timestamp, pd.Timestamp]]:
    """(chế độ, phiên đầu, phiên đầu của chế độ kế tiếp hoặc phiên cuối) theo cột ``regime``, bỏ chế độ 0."""
    starts = [(int(r), part.index[0]) for r, part in frame.groupby("regime", sort=True) if r]
    ends = [start for _, start in starts[1:]] + [frame.index[-1]]
    return [(r, start, end) for (r, start), end in zip(starts, ends)]


def concept_weights(weights: pd.DataFrame, concepts: dict) -> pd.DataFrame:
    """Tổng trọng số các feature của mỗi concept, theo thứ tự trong ``concepts.yaml``.

    Feature đã chuẩn hoá z-score nên tổng này = dự báo (đơn vị nhãn = lợi suất ÷ σ20) đổi bao nhiêu khi mọi feature
    của concept cùng tăng 1 độ lệch chuẩn."""
    missing = [f for c in concepts.values() for f in c["features"] if f not in weights.columns]
    if missing:
        raise KeyError(f"file trọng số thiếu feature của concepts.yaml: {missing}")
    return pd.DataFrame({name: weights[c["features"]].sum(axis=1) for name, c in concepts.items()})


def expected_sign(concept: dict) -> int:
    """Chiều kỳ vọng của concept từ ``expected_sign`` của các feature: +1 hoặc −1 nếu mọi feature có kỳ vọng cùng
    chiều, 0 nếu không feature nào có kỳ vọng hoặc lẫn chiều."""
    signs = {t["expected_sign"] for t in concept["evidence_templates"].values() if t.get("expected_sign")}
    return signs.pop() if len(signs) == 1 else 0


def relative_to_history(metrics: pd.DataFrame, seed: str = "1") -> pd.DataFrame:
    """(MAE ÷ MAE của trung bình lịch sử cùng thiết kế − 1) × 100: hàng = model × pipeline (rồi mốc dự báo 0),
    cột = thiết kế, thêm cột ``mean`` = trung bình qua các thiết kế (cột "So với trung bình lịch sử" của bảng xếp
    hạng gộp)."""
    part = metrics[metrics["seed"].astype(str) == seed]
    mae = part.pivot_table(index=["model", "pipeline"], columns="design", values="MAE")
    table = 100 * (mae.div(mae.loc[("benchmark", "hist")], axis=1) - 1)
    order = [(m, p) for m in MODELS for p in PIPELINES] + [("benchmark", "zero")]
    table = table.reindex(index=pd.MultiIndex.from_tuples(order, names=["model", "pipeline"]), columns=list(DESIGNS))
    return table.assign(mean=table.mean(axis=1))


def relative_forgetting(matrix: np.ndarray) -> np.ndarray:
    """R[i, j] ÷ R[j, j] − 1 (%): ảnh chụp cuối chế độ i làm đề thi của chế độ j kém (+) hay tốt (−) hơn lúc vừa học
    xong chế độ j. Hàng cuối, trừ ô chéo, là quên D5 chia cho R[j, j]."""
    return 100 * (matrix / np.diag(matrix)[None, :] - 1)


# ------------------------------------------------------------------------------------------------------ hình

def shade_regimes(ax: Axes, frame: pd.DataFrame) -> None:
    """Nền xen kẽ cho 8 chế độ D8, số chế độ ghi ngay trên khung hình."""
    for regime, start, end in regime_spans(frame):
        if regime % 2:
            ax.axvspan(start, end, color=NEUTRAL, lw=0, zorder=0)
        middle = start + (end - start) / 2
        ax.text(middle, 1.01, str(regime), transform=ax.get_xaxis_transform(), ha="center", va="bottom",
                fontsize=7.5, color=INK2)


def regime_key(config: dict) -> str:
    """'Chế độ D8: 1 nhãn · 2 nhãn · …' từ ``experiment.yaml``."""
    return "Chế độ D8: " + " · ".join(f"{r['id']} {r['label']}" for r in config["regimes"]) + "."


def figure_cumulative_error(bare: bool = False) -> Figure:
    """Hình 1: chênh |sai số| cộng dồn P2 − P1 và P3 − P2, nền 8 chế độ."""
    config, pred, events = load_experiment(), predictions(), drift_events()
    n = len(pred)
    fig = Figure(figsize=(WIDTH, 3.7), layout="constrained")
    ax = fig.subplots()
    shade_regimes(ax, pred)
    ax.axhline(0, color=INK2, lw=0.8, zorder=1)
    lines, mae = [], {p: 100 * (pred["y"] - pred[p]).abs().mean() for p in ("p1", "p2", "p3")}
    for later, earlier, color, meaning in (("p2", "p1", BLUE, "online so với offline"),
                                           ("p3", "p2", ORANGE, "continual so với online")):
        gap = cumulative_gap(pred, later, earlier)
        name = f"{later.upper()} {MINUS} {earlier.upper()}"
        ax.plot(gap.index, gap.to_numpy(), color=color, lw=1.4, zorder=3, label=f"{name} ({meaning})")
        ax.plot(gap.index[-1], gap.iloc[-1], "o", color=color, ms=5, mec=SURFACE, mew=1.2, zorder=4)
        ax.annotate(vn(gap.iloc[-1], 2, sign=True), (gap.index[-1], gap.iloc[-1]), xytext=(6, 0),
                    textcoords="offset points", va="center", fontsize=8, color=INK)
        lines.append(f"{name} = {vn(gap.iloc[-1] / n, 4, sign=True)} điểm % "
                     f"(MAE {vn(mae[later], 4)} so với {vn(mae[earlier], 4)})")
    ax.plot(events["timestamp"], np.full(len(events), 0.965), "v", ms=5, color=ORANGE, mec=SURFACE, mew=0.8,
            transform=ax.get_xaxis_transform(), zorder=5, label="P3 báo drift")
    ax.set_xlim(pred.index[0], pred.index[-1] + pd.Timedelta(days=420))
    year_axis(ax)
    decimal_axis(ax, 0)
    ax.set_ylabel("Chênh |sai số| cộng dồn (điểm %)")
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, 0.93), handlelength=1.8)
    note = (f"{regime_key(config)}\n{source(run_dir(DESIGN, MODEL_KEY, SEED) / 'predictions.csv')} "
            f"{POST_HOC}: đường cộng dồn chỉ vẽ lại chênh MAE theo thời gian, không thêm kiểm định.")
    titles(fig, f"Chênh |sai số| cộng dồn theo thời gian — thiết kế A, {MODEL[MODEL_KEY]}, seed {SEED}",
           f"Mỗi đường cộng dồn |sai số| của pipeline sau trừ pipeline trước, từ {day(pred.index[0])}; dưới 0 là "
           f"pipeline sau tốt hơn. Giá trị cuối ÷ {count(n)} phiên = chênh MAE: " + "; ".join(lines) + ".",
           note, bare)
    return fig


def figure_drift_volatility(bare: bool = False) -> Figure:
    """Hình 2: mốc drift P3 tự phát hiện trên giá vàng và độ biến động 20 phiên, kèm mốc sự kiện D9."""
    config, events = load_experiment(), drift_events()
    dates = predictions().index
    gold, features, _ = load_snapshot(config["data"]["snapshot"])
    price = gold["gold_price"].loc[dates[0]:dates[-1]]
    vol = 100 * features["vol_20"].loc[dates[0]:dates[-1]]
    median = vol.median()
    hits_path = RESULTS_DIR / DESIGN / "summary" / "drift_hits.csv"
    hits = pd.read_csv(hits_path, parse_dates=["event"])
    hits = hits[hits["model"] == MODEL_KEY].reset_index(drop=True)
    window = int(config["event_hit_window"])

    fig = Figure(figsize=(WIDTH, 4.9), layout="constrained")
    top, bottom = fig.subplots(2, 1, sharex=True, height_ratios=[1.15, 1])
    for ax in (top, bottom):
        for event in hits["event"]:
            at = int(dates.searchsorted(event))
            ax.axvspan(event, dates[min(at + window, len(dates) - 1)], color=NEUTRAL, lw=0, zorder=0)
            ax.axvline(event, color=MUTED, lw=0.9, zorder=1)
        for date in events["timestamp"]:
            ax.axvline(date, color=ORANGE, lw=1.1, zorder=2, ymax=0.86 if ax is top else 1)
    top.plot(price.index, price.to_numpy(), color=INK2, lw=1.1, zorder=3)
    top.set_yscale("log")
    top.set_ylim(price.min() * 0.92, price.max() * 1.45)                 # chừa chỗ cho số thứ tự báo động
    ticks = [t for t in (1000, 1500, 2000, 3000, 4000, 5000) if price.min() <= t <= price.max() * 1.05]
    top.yaxis.set_major_locator(FixedLocator(ticks))
    top.yaxis.set_minor_locator(NullLocator())
    top.yaxis.set_major_formatter(FuncFormatter(lambda v, _: count(int(round(v)))))
    top.set_ylabel("Giá vàng\n(USD/oz, thang log)")
    for i, date in enumerate(events["timestamp"], start=1):
        top.plot(date, 0.93, "o", ms=11, color=ORANGE, mec=SURFACE, mew=1.0, transform=top.get_xaxis_transform(),
                 zorder=5, clip_on=False)
        top.text(date, 0.93, str(i), transform=top.get_xaxis_transform(), ha="center", va="center", fontsize=7,
                 fontweight="bold", color="white", zorder=6)

    bottom.plot(vol.index, vol.to_numpy(), color=BLUE, lw=1.0, zorder=3)
    bottom.axhline(median, color=INK, lw=0.9, zorder=4)
    ratios = []
    for date in events["timestamp"]:
        level = vol.loc[:date].iloc[-1]
        ratios.append(level / median)
        bottom.plot(date, level, "o", ms=5.5, color=ORANGE, mec=SURFACE, mew=1.0, zorder=5)
        bottom.annotate(f"×{vn(level / median, 1)}", (date, level), xytext=(5, 2), textcoords="offset points",
                        fontsize=7.5, color=INK, zorder=6,
                        bbox={"boxstyle": "round,pad=0.12", "fc": SURFACE, "ec": "none", "alpha": 0.85})
    bottom.set_ylabel("Biến động 20 phiên\n(%/ngày)")
    bottom.set_ylim(0, vol.max() * 1.08)
    decimal_axis(bottom, 1)
    year_axis(bottom)
    bottom.set_xlim(dates[0], dates[-1])
    top.legend(handles=[Line2D([], [], color=ORANGE, lw=1.1, label="P3 báo drift (số = thứ tự)"),
                        Line2D([], [], color=MUTED, lw=0.9, label="Mốc sự kiện D9"),
                        Patch(color=NEUTRAL, label=f"{window} phiên sau sự kiện (cửa sổ tính trúng)"),
                        Line2D([], [], color=INK, lw=0.9,
                               label=f"Trung vị biến động {dates[0].year}–{dates[-1].year}: {vn(median, 2)}%/ngày")],
               loc="lower left", bbox_to_anchor=(0, 1.02), ncols=2, handlelength=1.6, borderaxespad=0)

    nbsp = "\u00a0"                                                   # giữ số thứ tự, ngày và loại trên cùng một dòng
    alarms = " · ".join(f"{i}{nbsp}{day(d)}{nbsp}({' + '.join(KIND.get(k, k) for k in kinds.split('+'))})"
                        for i, (d, kinds) in enumerate(zip(events["timestamp"], events["kinds"]), start=1))
    status = " · ".join(f"{day(r.event)}{nbsp}" + (f"trúng, trễ {int(r.delay_sessions)} phiên" if r.hit else "bỏ sót")
                        for r in hits.itertuples())
    note = (f"P3 báo drift: {alarms}. Sự kiện D9: {status}; báo động lạc: {int(hits['false_alarms'].iloc[0])}.\n"
            f"{source(run_dir(DESIGN, MODEL_KEY, SEED) / 'drift_events.csv', hits_path)} Giá vàng và vol_20: snapshot "
            f"{config['data']['snapshot']}; sự kiện: experiment.yaml. Mốc drift và sự kiện là D9 theo protocol; đường "
            f"biến động và tỉ số so với trung vị: {POST_HOC.lower()}.")
    titles(fig, f"Mốc drift P3 tự phát hiện, giá vàng và độ biến động — thiết kế A, {MODEL[MODEL_KEY]}, seed {SEED}",
           f"Cả {len(events)} lần P3 báo drift đều rơi vào lúc độ biến động 20 phiên đang cao, gấp "
           f"{vn(min(ratios), 1)}–{vn(max(ratios), 1)} lần trung vị {dates[0].year}–{dates[-1].year} (số ghi cạnh "
           "chấm cam): bộ phát hiện thực chất bắt các đợt biến động tăng (nhật ký mục 7.2).", note, bare)
    return fig


def figure_weights(bare: bool = False) -> Figure:
    """Hình 3: đường đi trọng số SGD (P2, P3) cộng theo 10 concept của ``concepts.yaml``."""
    concepts, events = load_concepts(), drift_events()
    folder = run_dir(DESIGN, MODEL_KEY, SEED)
    paths = {p: folder / f"weights_{p}.csv" for p in ("p2", "p3")}
    grouped = {p: concept_weights(pd.read_csv(path, index_col="timestamp", parse_dates=True), concepts)
               for p, path in paths.items()}
    calls = json.loads((folder / "run_info.json").read_text(encoding="utf-8"))["cost"]
    moved = {p: (g.iloc[-1] - g.iloc[0]).abs().sum() for p, g in grouped.items()}

    rows = (len(concepts) + 1) // 2
    fig = Figure(figsize=(WIDTH, 1.42 * rows + 0.6), layout="constrained")
    axes = fig.subplots(rows, 2, sharex=True, sharey=True)
    low = min(g.min().min() for g in grouped.values())
    high = max(g.max().max() for g in grouped.values())
    pad = 0.08 * (high - low)
    for ax, (name, concept) in zip(axes.flat, concepts.items()):
        ax.axhline(0, color=AXIS, lw=0.8, zorder=1)
        for date in events["timestamp"]:
            ax.axvline(date, color=ORANGE, lw=0.7, alpha=0.45, zorder=1)
        for p, g in grouped.items():
            ax.plot(g.index, g[name].to_numpy(), color=COLOR[p], lw=1.1, zorder=3)
        sign = {1: "+", -1: MINUS, 0: "không rõ"}[expected_sign(concept)]
        ax.set_title(name, fontsize=8.5, fontweight="bold", pad=13)
        ax.text(0, 1.03, ", ".join(concept["features"]) + f"  ·  kỳ vọng: {sign}", transform=ax.transAxes,
                fontsize=6.5, color=MUTED, va="bottom", ha="left")
        year_axis(ax, 4)
        decimal_axis(ax, 2)
    for ax in axes.flat[len(concepts):]:
        ax.set_visible(False)
    axes.flat[0].set_ylim(low - pad, high + pad)
    axes.flat[0].yaxis.set_major_locator(MultipleLocator(0.03))
    fig.supylabel("Tổng trọng số của concept (σ20 / 1 độ lệch chuẩn feature)", fontsize=8.5, color=INK2)
    legend = [Line2D([], [], color=BLUE, lw=1.4, label=LABEL["p2"]),
              Line2D([], [], color=ORANGE, lw=1.4, label=LABEL["p3"]),
              Line2D([], [], color=ORANGE, lw=0.7, alpha=0.45, label="P3 báo drift")]
    note = (f"{source(paths['p2'], paths['p3'], RESULTS_DIR.parent / 'config' / 'concepts.yaml')} Trọng số là trọng "
            "số dùng để dự báo từng phiên (đã gồm trung bình Polyak); không vẽ hệ số chặn. Chiều kỳ vọng lấy từ "
            f"expected_sign của các feature trong concepts.yaml. {POST_HOC} (trọng số được trích ở nhật ký mục 8).")
    titles(fig, f"Đường đi trọng số {MODEL[MODEL_KEY]} theo {len(concepts)} concept — thiết kế A, seed {SEED}",
           "Mỗi ô là tổng trọng số các feature (đã chuẩn hoá z-score) của một concept: dự báo đổi bao nhiêu (đơn vị "
           "σ20 của lợi suất) khi mọi feature của concept cùng tăng 1 độ lệch chuẩn. Từ "
           f"{day(grouped['p3'].index[0])} đến {day(grouped['p3'].index[-1])}, tổng |thay đổi| của {len(concepts)} "
           f"concept là {vn(moved['p2'], 3)} ở P2 và {vn(moved['p3'], 3)} ở P3 (gấp "
           f"{vn(moved['p3'] / moved['p2'], 1)} lần): P3 học {count(calls['train_calls_p3'])} lượt so với "
           f"{count(calls['train_calls_p2'])} của P2 (replay và học tăng tốc sau drift).", note, bare, legend)
    return fig


def figure_relative_mae(bare: bool = False) -> Figure:
    """Hình 4: MAE so với trung bình lịch sử (%), 4 model × 5 pipeline × 5 thiết kế, seed 1."""
    path = RESULTS_DIR / "metrics_all_pipelines.csv"
    table = relative_to_history(pd.read_csv(path))
    values = table.to_numpy()
    rows, cols = values.shape
    cmap, norm = diverging(), Normalize(-SCALE, SCALE)

    fig = Figure(figsize=(WIDTH, 6.6), layout="constrained")
    ax = fig.subplots()
    mesh = ax.pcolormesh(np.arange(cols + 1), np.arange(rows + 1), values, cmap=cmap, norm=norm,
                         edgecolors=SURFACE, linewidth=1.2)
    for i in range(rows):
        for j in range(cols):
            ax.text(j + 0.5, i + 0.5, vn(values[i, j], 2, sign=True), ha="center", va="center", fontsize=7.5,
                    color=ink_on(cmap(norm(values[i, j]))))            # ngoài thang → màu đầu mút
    for k in range(1, len(MODELS) + 1):                       # khe giữa các nhóm model và trước cột trung bình
        ax.axhline(k * len(PIPELINES), color=SURFACE, lw=5)
    ax.axvline(cols - 1, color=SURFACE, lw=5)
    ax.set_ylim(rows, 0)
    ax.grid(False)
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.xaxis.tick_top()
    ax.set_xticks(np.arange(cols) + 0.5, [*DESIGNS, "TB 5 thiết kế"], fontsize=8, color=INK)

    labels, longest = [], 0
    for model, pipeline in table.index:
        if model == "benchmark":
            label = "Mốc: " + NAMES[pipeline].lower()
        else:
            label = NAMES[pipeline] + ("*" if pipeline in VARIANTS else "")
            label += {BEST: " (tốt nhất)", DEMO: " (demo)"}.get((model, pipeline), "")
        labels.append(label)
        longest = max(longest, len(label))
    ax.set_yticks(np.arange(rows) + 0.5, labels, fontsize=8, color=INK)
    for tick, key in zip(ax.get_yticklabels(), table.index):
        if key in (BEST, DEMO):
            tick.set_fontweight("bold")
    for k, model in enumerate(MODELS):
        ax.annotate(MODEL[model], xy=(0, (k + 0.5) * len(PIPELINES)), xycoords=ax.get_yaxis_transform(),
                    xytext=(-(4.4 * longest + 16), 0), textcoords="offset points", ha="right", va="center",
                    fontsize=9, fontweight="bold", color=INK)

    over, under = values.max() > SCALE, values.min() < -SCALE
    extend = "both" if over and under else "max" if over else "min" if under else "neither"
    bar = fig.colorbar(mesh, ax=ax, location="bottom", shrink=0.55, aspect=35, pad=0.02, extend=extend)
    bar.set_label("MAE so với trung bình lịch sử (%): xanh = tốt hơn, đỏ = kém hơn", fontsize=8, color=INK2)
    bar.outline.set_visible(False)
    bar.ax.tick_params(length=0, labelsize=7.5)
    bar.set_ticks([-SCALE, -SCALE / 2, 0, SCALE / 2, SCALE])
    bar.ax.xaxis.set_major_formatter(signed_ticks(1))

    sgbr = table.loc[[("sgbr", p) for p in PIPELINES], list(DESIGNS)]
    note = (f"{source(path)} Seed 1 ở cả 5 thiết kế. * Biến thể P3 làm sau khi đã có kết quả. So với trung bình lịch "
            f"sử và hai biến thể P3: {POST_HOC.lower()} (protocol mục 4.1 không dùng mốc tham chiếu).")
    titles(fig, "MAE so với trung bình lịch sử — 4 model × 5 pipeline × 5 thiết kế",
           "Ô = (MAE ÷ MAE của trung bình lịch sử cùng thiết kế − 1) × 100; âm (xanh) là tốt hơn trung bình lịch "
           "sử. Cột cuối là trung bình 5 thiết kế, chính là cột \"So với trung bình lịch sử\" của bảng xếp hạng gộp. "
           f"Thang màu cắt ở ±{vn(SCALE, 0)}%: các ô SGBR ({vn(sgbr.min().min(), 1, sign=True)}% đến "
           f"{vn(sgbr.max().max(), 1, sign=True)}%) vượt thang, đọc số trong ô.", note, bare)
    return fig


BENCH_PIPELINES = ("p1", "p2", "p3", "p3_k0")                       # hình 6: đúng các dòng của bảng thiết kế A
BENCH_METRICS = (("MAE", "MAE (%)"), ("MSE", "MSE (%)"), ("RMSE", "RMSE (%)"), ("DA", "DA (điểm %)"))


def relative_to_hist_mean(metrics: pd.DataFrame, design: str = DESIGN, seed: str = "1") -> pd.DataFrame:
    """Một thiết kế, so với trung bình lịch sử: hàng = model × pipeline (rồi mốc dự báo 0), cột = thước đo.
    MAE / MSE / RMSE = (giá trị ÷ giá trị của trung bình lịch sử − 1) × 100; DA = DA − DA của trung bình lịch sử
    (điểm %). Dự báo 0 không có chiều nên ô DA của nó là NaN."""
    part = metrics[(metrics["design"] == design) & (metrics["seed"].astype(str) == seed)]
    part = part.set_index(["model", "pipeline"])
    ref = part.loc[("benchmark", "hist")]
    order = [(m, p) for m in MODELS for p in BENCH_PIPELINES] + [("benchmark", "zero")]
    part = part.reindex(pd.MultiIndex.from_tuples(order, names=["model", "pipeline"]))
    return pd.DataFrame({metric: 100 * (part[metric] - ref[metric]) if metric == "DA"
                         else 100 * (part[metric] / ref[metric] - 1) for metric, _ in BENCH_METRICS})


def figure_hist_mean_A(bare: bool = False) -> Figure:
    """Hình 6: thiết kế A, 4 model × 4 pipeline so với trung bình lịch sử theo MAE, MSE, RMSE, DA, seed 1."""
    path = RESULTS_DIR / "metrics_all_pipelines.csv"
    metrics = pd.read_csv(path)
    table = relative_to_hist_mean(metrics)
    values = table.to_numpy(float)
    rows, cols = values.shape
    shade = values.copy()
    shade[:, list(table.columns).index("DA")] *= -1            # DA cao là tốt: đảo dấu để xanh luôn = tốt hơn mốc
    cmap, norm = diverging(), Normalize(-SCALE, SCALE)

    fig = Figure(figsize=(WIDTH, 5.6), layout="constrained")
    ax = fig.subplots()
    mesh = ax.pcolormesh(np.arange(cols + 1), np.arange(rows + 1), np.ma.masked_invalid(shade), cmap=cmap, norm=norm,
                         edgecolors=SURFACE, linewidth=1.2)
    for i in range(rows):
        for j in range(cols):
            if np.isnan(values[i, j]):
                ax.add_patch(Rectangle((j, i), 1, 1, facecolor=NEUTRAL, edgecolor=SURFACE, lw=1.2))
                ax.text(j + 0.5, i + 0.5, "—", ha="center", va="center", fontsize=7.5, color=MUTED)
            else:
                ax.text(j + 0.5, i + 0.5, vn(values[i, j], 2, sign=True), ha="center", va="center", fontsize=7.5,
                        color=ink_on(cmap(norm(shade[i, j]))))            # ngoài thang → màu đầu mút
    for k in range(1, len(MODELS) + 1):                        # khe giữa các nhóm model và trước dòng mốc
        ax.axhline(k * len(BENCH_PIPELINES), color=SURFACE, lw=5)
    ax.axvline(cols - 1, color=SURFACE, lw=5)                  # khe trước cột DA (đơn vị khác)
    ax.set_xlim(0, cols)
    ax.set_ylim(rows, 0)
    ax.grid(False)
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.xaxis.tick_top()
    ax.set_xticks(np.arange(cols) + 0.5, [label for _, label in BENCH_METRICS], fontsize=8, color=INK)

    labels, longest = [], 0
    for model, pipeline in table.index:
        if model == "benchmark":
            label = "Mốc: " + NAMES[pipeline].lower()
        else:
            label = NAMES[pipeline]
        labels.append(label)
        longest = max(longest, len(label))
    ax.set_yticks(np.arange(rows) + 0.5, labels, fontsize=8, color=INK)
    for k, model in enumerate(MODELS):
        ax.annotate(MODEL[model], xy=(0, (k + 0.5) * len(BENCH_PIPELINES)), xycoords=ax.get_yaxis_transform(),
                    xytext=(-(4.4 * longest + 16), 0), textcoords="offset points", ha="right", va="center",
                    fontsize=9, fontweight="bold", color=INK)

    over, under = np.nanmax(shade) > SCALE, np.nanmin(shade) < -SCALE
    extend = "both" if over and under else "max" if over else "min" if under else "neither"
    bar = fig.colorbar(mesh, ax=ax, location="bottom", shrink=0.55, aspect=35, pad=0.02, extend=extend)
    bar.set_label("So với trung bình lịch sử: xanh = tốt hơn, đỏ = kém hơn (% với MAE / MSE / RMSE, điểm % với DA)",
                  fontsize=8, color=INK2)
    bar.outline.set_visible(False)
    bar.ax.tick_params(length=0, labelsize=7.5)
    bar.set_ticks([-SCALE, -SCALE / 2, 0, SCALE / 2, SCALE])
    bar.ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: "0" if abs(v) < 1e-12 else vn(abs(v), 1)))

    hist = metrics.query("design == @DESIGN and model == 'benchmark' and pipeline == 'hist'").iloc[0]
    note = (f"Trung bình lịch sử trên thiết kế A ({count(int(hist.n))} phiên, seed 1): MAE {vn(100 * hist.MAE, 4)}%, "
            f"MSE {vn(1e4 * hist.MSE, 4)} %², RMSE {vn(100 * hist.RMSE, 4)}%, DA {vn(100 * hist.DA, 2)}%.\n"
            f"{source(path)} P3 không replay làm sau khi đã có kết quả. So với trung bình lịch sử và P3 không replay: "
            f"{POST_HOC.lower()} (protocol mục 4.1 không dùng mốc tham chiếu). Không có kiểm định.")
    titles(fig, "Thiết kế A — 4 model × 4 pipeline so với trung bình lịch sử",
           "MAE, MSE, RMSE: ô = (giá trị ÷ giá trị của trung bình lịch sử − 1) × 100, âm là tốt hơn. DA: ô = DA − DA "
           "của trung bình lịch sử (điểm %), dương là tốt hơn; dự báo 0 không có chiều nên không có DA. Màu luôn theo "
           f"hướng: xanh = tốt hơn, đỏ = kém hơn. Thang màu cắt ở ±{vn(SCALE, 0)}: các ô SGBR và phần lớn ô PA vượt "
           "thang, đọc số trong ô.", note, bare)
    return fig


def figure_forgetting(bare: bool = False) -> Figure:
    """Hình 5: ma trận quên 8 × 8 (D5) của SGD, P2 và P3, theo % so với lúc vừa học xong chế độ."""
    folder = run_dir(DESIGN, MODEL_KEY, SEED)
    paths = {p: folder / f"forgetting_{p}.csv" for p in ("p2", "p3")}
    rel = {p: relative_forgetting(pd.read_csv(path).to_numpy(float)) for p, path in paths.items()}
    pred = predictions()
    exams = pred[pred["exam"]].groupby("regime").size()
    size = next(iter(rel.values())).shape[0]
    off = ~np.eye(size, dtype=bool)
    limit = np.ceil(2 * max(np.abs(m[off]).max() for m in rel.values())) / 2
    cmap, norm = diverging(), Normalize(-limit, limit)

    fig = Figure(figsize=(WIDTH, 4.0), layout="constrained")
    axes = fig.subplots(1, 2, sharey=True)
    for ax, (p, matrix) in zip(axes, rel.items()):
        shown = np.where(off, matrix, np.nan)
        mesh = ax.pcolormesh(np.arange(size + 1) + 0.5, np.arange(size + 1) + 0.5, shown, cmap=cmap, norm=norm,
                             edgecolors=SURFACE, linewidth=1.0)
        for i in range(size):
            ax.add_patch(Rectangle((i + 0.5, i + 0.5), 1, 1, facecolor=NEUTRAL, edgecolor=SURFACE, lw=1.0))
            for j in range(size):
                if i != j:
                    ax.text(j + 1, i + 1, vn(matrix[i, j], 2), ha="center", va="center", fontsize=6.3,
                            color=ink_on(cmap(norm(matrix[i, j]))))
        ax.add_patch(Rectangle((0.5, size - 0.5), size - 1, 1, fill=False, edgecolor=INK, lw=1.2, zorder=5))
        ax.set_xlim(0.5, size + 0.5)
        ax.set_ylim(size + 0.5, 0.5)
        ax.set_aspect("equal")
        ax.grid(False)
        ax.tick_params(length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ticks = np.arange(1, size + 1)
        ax.set_xticks(ticks, [str(t) for t in ticks])
        ax.set_yticks(ticks, [str(t) for t in ticks])
        ax.set_xlabel("Chấm trên đề thi của chế độ j")
        ax.set_title(f"{LABEL[p]}\nquên D5 (hàng {size}, khung đen): TB {vn(matrix[-1, :-1].mean(), 2, sign=True)}%",
                     fontsize=8.5)
    axes[0].set_ylabel("Ảnh chụp cuối chế độ i")
    bar = fig.colorbar(mesh, ax=list(axes), shrink=0.8, aspect=25, pad=0.02)
    bar.set_label("% so với ô chéo R[j, j] (dương = kém đi)", fontsize=8, color=INK2)
    bar.outline.set_visible(False)
    bar.ax.tick_params(length=0, labelsize=7.5)
    bar.ax.yaxis.set_major_formatter(signed_ticks(1))

    counts = ", ".join(str(int(exams.get(r, 0))) for r in range(1, size + 1))
    note = (f"Số phiên đề thi của chế độ 1–{size}: {counts} (cột ít đề thi thì nhiễu). P1 không học thêm nên quên = 0 "
            f"theo định nghĩa, không vẽ.\n{source(paths['p2'], paths['p3'])} Ma trận quên là D5 theo protocol (mục "
            "4.3); chia cho ô chéo R[j, j] chỉ là cách trình bày để so các cột.")
    titles(fig, f"Ma trận quên {size} × {size} — thiết kế A, {MODEL[MODEL_KEY]}, seed {SEED}",
           "Ô (i, j) = MAE của ảnh chụp cuối chế độ i trên các phiên đề thi của chế độ j, so với ô chéo R[j, j] (%). "
           "Dưới đường chéo: model đã học xong chế độ j, dương là quên; trên đường chéo: model chưa học chế độ j.",
           note, bare)
    return fig


FIGURES: dict[int, tuple[str, Callable[[bool], Figure]]] = {
    1: ("fig1_cum_abs_error_A_sgd.png", figure_cumulative_error),
    2: ("fig2_drift_volatility_A_sgd.png", figure_drift_volatility),
    3: ("fig3_weights_by_concept_A_sgd.png", figure_weights),
    4: ("fig4_mae_vs_hist_mean.png", figure_relative_mae),
    5: ("fig5_forgetting_A_sgd.png", figure_forgetting),
    6: ("fig6_A_vs_hist_mean.png", figure_hist_mean_A),
}


def render(keys: list[int], out: Path, bare: bool = False) -> list[Path]:
    """Vẽ các hình ``keys`` vào thư mục ``out``; trả về đường dẫn các file đã ghi."""
    out.mkdir(parents=True, exist_ok=True)
    written = []
    with matplotlib.rc_context(style()):
        for key in keys:
            name, build = FIGURES[key]
            path = out / name
            build(bare).savefig(path, dpi=DPI, bbox_inches="tight", pad_inches=0.08)
            written.append(path)
    return written


def main(argv: list[str] | None = None) -> None:
    """Điểm chạy dòng lệnh."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--only", nargs="+", type=int, choices=sorted(FIGURES), help="số thứ tự hình cần vẽ")
    parser.add_argument("--out", type=Path, default=OUT_DIR, help="thư mục ghi PNG")
    parser.add_argument("--bare", action="store_true", help="bỏ tiêu đề, dòng hướng dẫn đọc và ghi chú nguồn")
    args = parser.parse_args(argv)
    for path in render(args.only or sorted(FIGURES), args.out, args.bare):
        print(f"-> {path}")


if __name__ == "__main__":
    main()

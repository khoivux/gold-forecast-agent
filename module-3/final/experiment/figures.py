"""Hình cho chương kết quả của luận văn, vẽ CHỈ từ các file kết quả đã lưu.

Không chạy lại thí nghiệm, không ghi vào file kết quả nào: chỉ đọc ``final/results/metrics_all_pipelines.csv``. Ghi PNG
200 dpi vào ``final/results/figures/``:

6. ``fig6_A_vs_hist_mean.png``: thiết kế A, 4 model × (P1, P2, P3, P3 không replay) so với trung bình lịch sử theo
   MAE, MSE, RMSE (%) và DA (điểm %), seed 1.

Số 6 giữ theo tên file đã dùng trong luận văn; hình 1–5 đã bỏ (08/12/2026). Hình 7 do
``results/cost/fig7_pipeline_cost.py`` vẽ, hình 8 do ``drift_figure.py`` vẽ (dùng chung các hàm định dạng ở đây).

Quy tắc L10: hình vẽ sau khi đã có kết quả. Phần không thuộc protocol (so với trung bình lịch sử, biến thể P3 không
replay) được ghi "bổ sung sau kết quả, chỉ để đối chiếu" ngay trên hình.

Chạy từ ``module-3/``::

    python -m final.experiment.figures
    python -m final.experiment.figures --bare          # bỏ tiêu đề, dòng hướng dẫn và ghi chú (để chèn vào luận văn)
"""

from __future__ import annotations

import argparse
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
from matplotlib.patches import Rectangle
from matplotlib.ticker import FuncFormatter

from final.experiment.config import RESULTS_DIR
from final.experiment.report import MODEL
from final.experiment.run import MODELS, run_dir
from final.experiment.tables import BEST
from final.experiment.variants import NAMES

OUT_DIR = RESULTS_DIR / "figures"
DPI = 200
WIDTH = 6.8                                  # inch, vừa khổ chữ A4 của luận văn
DESIGN, MODEL_KEY, SEED = "A", BEST[0], 1    # thiết kế chính, SGD (model tốt nhất, cũng là model demo), seed chính
SCALE = 1.0                                  # hình 6: thang màu cắt ở ±1% (các ô SGBR vượt thang, đọc số trong ô)

# Bảng màu tham chiếu (skill dataviz, chế độ sáng): ô màu 1–2 cho chuỗi, xám cho khung; cặp phân kỳ xanh ↔ đỏ.
INK, INK2, MUTED = "#0b0b0b", "#52514e", "#898781"
GRID, AXIS, NEUTRAL, SURFACE = "#e1e0d9", "#c3c2b7", "#f0efec", "#ffffff"
BLUE, ORANGE, RED = "#2a78d6", "#eb6834", "#e34948"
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

def drift_events(design: str = DESIGN, model: str = MODEL_KEY, seed: int = SEED) -> pd.DataFrame:
    """Các lần P3 xác nhận drift (timestamp, kinds, scored)."""
    return pd.read_csv(run_dir(design, model, seed) / "drift_events.csv", parse_dates=["timestamp"])


# ------------------------------------------------------------------------------------------------------ hình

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


FIGURES: dict[int, tuple[str, Callable[[bool], Figure]]] = {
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

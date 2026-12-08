"""Hình 7: thời gian cập nhật một ngày mới và dữ liệu phải lưu của 4 pipeline.

Số liệu đọc thẳng từ kết quả đo trong ``results/cost/<thiết kế>/`` (không gõ tay); mặc định thiết kế A, cùng thiết kế
với bảng kết quả chính:

- P1 (= P1-R: model của P1 train lại từ đầu trên toàn bộ dữ liệu mỗi ngày): ``retrain.csv``, cột ``p1_r_s`` ở mốc cuối
  (phiên cuối của snapshot, mọi phiên có nhãn trừ phiên đề thi), đổi sang ms. Sinh bởi
  ``python -m final.experiment.cost``.
- P2, P3, P3-NR: trung vị thời gian mỗi phiên trong ``summary.csv`` (dòng ``p2``, ``p3``, ``p3_k0``), đổi µs → ms.
  Sinh bởi ``python -m final.experiment.cost``.
- Dữ liệu phải lưu: dòng ``TỔNG`` của ``min_storage.csv``, đổi byte → kB (1 kB = 1.000 byte). Sinh bởi
  ``python -m final.experiment.min_storage``.

Chạy từ ``module-3/``::

    .venv\\Scripts\\python.exe final\\results\\cost\\fig7_pipeline_cost.py        # thiết kế A
    .venv\\Scripts\\python.exe final\\results\\cost\\fig7_pipeline_cost.py B      # thiết kế B
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
DESIGN = sys.argv[1] if len(sys.argv) > 1 else "A"
DATA = HERE / DESIGN
OUT = HERE.parent / "figures" / ("fig7_pipeline_cost.png" if DESIGN == "A" else f"fig7_pipeline_cost_{DESIGN}.png")
MODELS = {"sgd": "SGD", "pa": "PA", "arf": "ARF", "sgbr": "SGBR"}
P = ["P1", "P2", "P3", "P3-NR"]
C = ["#257de0", "#f47230", "#00b894", "#f2a600"]

# ------------------------------------------------------------------ đọc số liệu
retrain = pd.read_csv(DATA / "retrain.csv", parse_dates=["timestamp"])
latest = retrain[retrain["timestamp"] == retrain["timestamp"].max()].set_index("model")
summary = pd.read_csv(DATA / "summary.csv").set_index(["model", "pipeline"])
storage = pd.read_csv(DATA / "min_storage.csv")

T = {label: [latest.loc[m, "p1_r_s"] * 1e3,
             *(summary.loc[(m, key), "median"] / 1e3 for key in ("p2", "p3", "p3_k0"))]
     for m, label in MODELS.items()}
totals = storage[storage["part"] == "TỔNG"].set_index("pipeline")["bytes"]
S = [totals[p] / 1e3 for p in ("P1-R", "P2", "P3", "P3-k0")]

print("Thời gian (ms), mốc", latest["timestamp"].iloc[0].date())
print(pd.DataFrame(T, index=P).T.round(2).to_string())
print("Dữ liệu phải lưu (kB):", dict(zip(P, np.round(S, 1))))


def vn(v: float, digits: int = 2) -> str:
    """Số kiểu Việt Nam: 3.312 / 0,83 / 2,2. Từ 10 trở lên làm tròn tới đơn vị."""
    s = f"{v:,.0f}" if v >= 10 else f"{v:.{digits}f}"
    return s.replace(",", "X").replace(".", ",").replace("X", ".")


# ------------------------------------------------------------------ vẽ
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.8), gridspec_kw={"width_ratios": [2.2, 1]})
x = np.arange(len(T))
w = 0.2
for i, p in enumerate(P):
    vals = [r[i] for r in T.values()]
    bars = a1.bar(x + (i - 1.5) * w, vals, w * 0.92, color=C[i], label=p, zorder=3)
    for b, v in zip(bars, vals):
        a1.text(b.get_x() + b.get_width() / 2, v * 1.12, vn(v), ha="center", va="bottom", fontsize=8, color="#444")
# Thang log (không ghi chữ "thang log" trên trục): mốc 0,1 → 10.000 ms
a1.set_yscale("log")
a1.set_ylim(0.1, 20000)
a1.set_yticks([0.1, 1, 10, 100, 1000, 10000])
a1.set_yticklabels(["0,1", "1", "10", "100", "1.000", "10.000"])
a1.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
a1.set_xticks(x)
a1.set_xticklabels(list(T))
a1.set_ylabel("ms")
a1.set_title("Thời gian cập nhật", fontsize=11)
a1.legend(ncol=4, frameon=False, loc="upper left")

bars = a2.bar(P, S, 0.6, color=C, zorder=3)
for b, v in zip(bars, S):
    a2.text(b.get_x() + b.get_width() / 2, v + max(S) * 0.015, vn(v, 1), ha="center",
            va="bottom", fontsize=9, color="#444")
a2.set_ylim(0, max(S) * 1.14)
a2.set_ylabel("kB")
a2.set_title("Dữ liệu phải lưu", fontsize=11)

for a in (a1, a2):
    a.grid(axis="y", color="#e7e7e7", zorder=0)
    a.set_axisbelow(True)
    for s in ("top", "right"):
        a.spines[s].set_visible(False)
    a.spines["left"].set_color("#c2c2c2")
    a.spines["bottom"].set_color("#c2c2c2")
fig.tight_layout()
fig.savefig(OUT, dpi=200)
print("ghi", OUT)

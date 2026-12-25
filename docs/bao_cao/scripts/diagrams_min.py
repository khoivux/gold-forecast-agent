"""Vẽ lại 7 sơ đồ ở dạng tối giản: mỗi khối chỉ còn tên ngắn, các bước đánh số ①②③…
Phần mô tả chi tiết nằm trong nội dung báo cáo.
Dùng: python diagrams_min.py <thu_muc_ra>"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle
import sys, os
plt.rcParams["font.family"] = "DejaVu Sans"
OUT = os.path.join(sys.argv[1] if len(sys.argv) > 1 else ".", "")
os.makedirs(OUT, exist_ok=True)
C = {"m1": "#DCEBFA", "m2": "#FDEBD3", "m3": "#DFF3E3", "web": "#EDE3F7", "db": "#F2F2F2", "llm": "#FBE0E0", "w": "#FFFFFF"}
EC = {"m1": "#4a7fb5", "m2": "#c98a2b", "m3": "#4c9a5b"}


def canvas(w, h):
    fig, ax = plt.subplots(figsize=(w, h))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    return fig, ax


def box(ax, x, y, w, h, text="", fc="#FFFFFF", ec="#333333", fs=12, bold=False, r=0.02, lw=1.3):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0.004,rounding_size={r}", fc=fc, ec=ec, lw=lw))
    if text:
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, fontweight="bold" if bold else "normal")
    return (x, y, w, h)


def arrow(ax, p, q, ls="-", color="#333333"):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=14, color=color, lw=1.3, linestyle=ls))


def num(ax, x, y, n, r=0.018, fc="#333333", aspect=1.0):
    ax.add_patch(matplotlib.patches.Ellipse((x, y), 2 * r, 2 * r * aspect, fc=fc, ec="none", zorder=5))
    ax.text(x, y, str(n), ha="center", va="center", fontsize=10, color="white", fontweight="bold", zorder=6)


def save(fig, name):
    fig.savefig(OUT + name, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def R(b):  # right-mid
    return (b[0] + b[2], b[1] + b[3] / 2)


def L(b):
    return (b[0], b[1] + b[3] / 2)


def T(b):
    return (b[0] + b[2] / 2, b[1] + b[3])


def B(b):
    return (b[0] + b[2] / 2, b[1])


# 1. Kiến trúc tổng thể --------------------------------------------------------
fig, ax = canvas(12, 7)
asp = 12 / 7
cols = [("m1", 0.02, "Module 1"), ("m3", 0.36, "Module 3"), ("m2", 0.70, "Module 2")]
for k, x0, t in cols:
    ax.add_patch(FancyBboxPatch((x0, 0.03), 0.28, 0.90, boxstyle="round,pad=0.005", fc=C[k], ec=EC[k], lw=1.6))
    ax.text(x0 + 0.14, 0.885, t, ha="center", va="center", fontsize=14, fontweight="bold")
bw, bh = 0.22, 0.085
m1 = [box(ax, 0.05, y, bw, bh, s, fs=12, fc=fc) for y, s, fc in
      [(0.74, "Thu thập", C["w"]), (0.58, "Làm sạch", C["w"]), (0.42, "SQLite · Feature Store", C["db"]),
       (0.26, "AI Agent", C["w"]), (0.08, "Web", C["web"])]]
for a, b in zip(m1[:-1], m1[1:]):
    arrow(ax, B(a), T(b))
m3 = [box(ax, 0.39, y, bw, bh, s, fs=12) for y, s in
      [(0.74, "Đặc trưng"), (0.56, "P1 · P2 · P3"), (0.40, "Phát hiện drift"), (0.20, "API")]]
for a, b in zip(m3[:-1], m3[1:]):
    arrow(ax, B(a), T(b))
m2 = [box(ax, 0.73, y, bw, bh, s, fs=12, fc=fc) for y, s, fc in
      [(0.74, "SHAP", C["w"]), (0.56, "Context Engine", C["w"]), (0.40, "Explanation Object", C["w"]), (0.20, "LLM", C["llm"])]]
for a, b in zip(m2[:-1], m2[1:]):
    arrow(ax, B(a), T(b))
# luồng liên module
arrow(ax, R(m1[2]), L(m3[0])); num(ax, 0.315, 0.67, 1, aspect=asp)
arrow(ax, (0.61, 0.60), (0.73, 0.78)); num(ax, 0.67, 0.72, 3, aspect=asp)
arrow(ax, (0.73, 0.235), (0.61, 0.235)); num(ax, 0.67, 0.265, 4, aspect=asp)
arrow(ax, (0.27, 0.315), (0.39, 0.255), ls="--"); num(ax, 0.33, 0.315, 2, aspect=asp)
arrow(ax, (0.39, 0.215), (0.27, 0.13)); num(ax, 0.33, 0.15, 5, aspect=asp)
save(fig, "kien_truc_tong_the.png")

# 2. Luồng dữ liệu module 1 ---------------------------------------------------
fig, ax = canvas(12, 5)
srcs = ["Yahoo Finance", "FRED", "NY Fed", "GPR", "SPDR GLD", "CFTC", "GDELT"]
col = box(ax, 0.24, 0.40, 0.12, 0.20, "Collector", fs=12, bold=True)
for i, s_ in enumerate(srcs):
    b_ = box(ax, 0.01, 0.87 - i * 0.13, 0.15, 0.09, s_, fc=C["m1"], fs=11)
    arrow(ax, R(b_), L(col))
raw = box(ax, 0.42, 0.62, 0.12, 0.13, "SQLite raw", fc=C["db"], fs=12)
cln = box(ax, 0.42, 0.25, 0.12, 0.13, "Cleaner", fs=12)
qg = box(ax, 0.60, 0.43, 0.12, 0.14, "Quality Gate", fs=12)
fs_ = box(ax, 0.79, 0.43, 0.19, 0.14, "Feature Store", fc=C["db"], fs=12)
m3 = box(ax, 0.79, 0.12, 0.19, 0.13, "Module 3", fc=C["m3"], fs=12, bold=True)
ag = box(ax, 0.79, 0.75, 0.19, 0.13, "AI Agent · Web", fc=C["web"], fs=12)
arrow(ax, R(col), L(raw)); arrow(ax, B(raw), T(cln)); arrow(ax, R(cln), L(qg))
arrow(ax, R(qg), L(fs_)); arrow(ax, B(fs_), T(m3), ls="--"); arrow(ax, T(fs_), B(ag))
for (x, y), n in zip([(0.20, 0.50), (0.39, 0.62), (0.48, 0.47), (0.57, 0.38), (0.755, 0.55), (0.91, 0.335)], range(1, 7)):
    num(ax, x, y, n, aspect=12 / 5)
save(fig, "luong_du_lieu_m1.png")

# 3. Ba pipeline -------------------------------------------------------------
fig, ax = canvas(10, 4.6)
asp = 10 / 4.6
pre = box(ax, 0.02, 0.38, 0.16, 0.24, "Pretrain", fc=C["db"], fs=13, bold=True)
ps = [box(ax, 0.34, y, 0.18, 0.18, t, fc=fc, fs=14, bold=True) for y, t, fc in
      [(0.76, "P1", "#E6E6E6"), (0.41, "P2", C["m1"]), (0.06, "P3", C["m3"])]]
ev = box(ax, 0.72, 0.36, 0.18, 0.28, "Đánh giá", fc=C["m2"], fs=13, bold=True)
for p in ps:
    arrow(ax, R(pre), L(p)); arrow(ax, R(p), L(ev))
save(fig, "ba_pipeline.png")

# 4. Prequential -------------------------------------------------------------
fig, ax = canvas(11, 3.4)
asp = 11 / 3.4
labels = ["t−2", "t−1", "t", "t+1", "t+2", "t+3"]
bx = []
for i, s in enumerate(labels):
    fc = C["m3"] if s == "t" else "#F4F4F4"
    bx.append(box(ax, 0.03 + i * 0.16, 0.62, 0.12, 0.22, s, fc=fc, fs=14, bold=(s == "t")))
for a, b in zip(bx[:-1], bx[1:]):
    arrow(ax, R(a), L(b))
st = [box(ax, x, 0.08, 0.12, 0.22, s, fc=fc, fs=13) for x, s, fc in
      [(0.20, "Học", C["m1"]), (0.40, "Dự báo", C["m2"]), (0.60, "Chấm", C["llm"])]]
arrow(ax, B(bx[2]), T(st[0]))
arrow(ax, R(st[0]), L(st[1])); arrow(ax, R(st[1]), L(st[2]))
for b, n in zip(st, [1, 2, 3]):
    num(ax, b[0] + 0.012, b[1] + b[3] - 0.01, n, r=0.014, aspect=asp)
save(fig, "prequential.png")

# 5. Biểu đồ tuần tự: pha hằng ngày (1-8) và pha phục vụ người dùng (9-12) ---------------------------
fig, ax = canvas(12, 7)
asp = 12 / 7
actors = ["Web", "Module 1", "SQLite", "Module 3", "XAI", "LLM", "API"]
fcs = [C["web"], C["m1"], C["db"], C["m3"], C["m2"], C["llm"], C["m3"]]
xs = [0.06 + i * 0.147 for i in range(7)]
for x, a_, fc in zip(xs, actors, fcs):
    box(ax, x - 0.06, 0.90, 0.12, 0.08, a_, fc=fc, fs=12, bold=True)
    ax.plot([x, x], [0.02, 0.90], ls="--", color="#999", lw=1)
msgs = [(1, 2), (3, 2), (3, 3), (3, 4), (4, 4), (4, 5), (5, 4), (3, 6), None, (0, 1), (1, 6), (6, 1), (1, 0)]
y = 0.85
k = 0
for m in msgs:
    if m is None:
        ax.plot([0.0, 1.0], [y + 0.02, y + 0.02], color="#555", lw=1.4, ls=(0, (6, 4)))
        y -= 0.04
        continue
    a_, b_ = m
    k += 1
    if a_ == b_:
        x0 = xs[a_]
        ax.plot([x0, x0 + 0.045, x0 + 0.045], [y + 0.01, y + 0.01, y - 0.03], color="#333", lw=1.3)
        arrow(ax, (x0 + 0.045, y - 0.03), (x0, y - 0.03))
        num(ax, x0 + 0.075, y - 0.01, k, r=0.014, aspect=asp)
        y -= 0.09
    else:
        arrow(ax, (xs[a_], y), (xs[b_], y), ls="--" if k == 2 else "-")
        num(ax, (xs[a_] + xs[b_]) / 2, y + 0.025, k, r=0.014, aspect=asp)
        y -= 0.065
save(fig, "luong_xai_sequence.png")

# 6. Context Engine ----------------------------------------------------------
fig, ax = canvas(11, 2.6)
asp = 11 / 2.6
items = [("x(t)", C["m1"]), ("φᵢ(t)", C["m3"]), ("score(c)", C["m2"]), ("{ JSON }", C["db"]), ("LLM", C["llm"])]
bs = [box(ax, 0.01 + i * 0.2, 0.15, 0.16, 0.6, s, fc=fc, fs=15, bold=True) for i, (s, fc) in enumerate(items)]
for i, (a, b) in enumerate(zip(bs[:-1], bs[1:])):
    arrow(ax, R(a), L(b))
    num(ax, (R(a)[0] + L(b)[0]) / 2, 0.62, i + 1, r=0.013, aspect=asp)
save(fig, "context_engine.png")

# 7. LangGraph agent ---------------------------------------------------------
fig, ax = canvas(12, 4.4)
asp = 12 / 4.4
q = box(ax, 0.01, 0.40, 0.11, 0.2, "Câu hỏi", fc=C["web"], fs=12)
ia = box(ax, 0.17, 0.40, 0.13, 0.2, "Intent", fs=12, bold=True)
tools = [box(ax, 0.38, 0.74 - i * 0.33, 0.22, 0.18, s_, fc=C["m1"], fs=11.5) for i, s_ in
         enumerate(["MARKET_DATA", "EXPLAIN_PREDICTION", "DRIFT"])]
syn = box(ax, 0.66, 0.40, 0.14, 0.2, "Synthesizer", fs=12, bold=True)
gr = box(ax, 0.86, 0.40, 0.13, 0.2, "Guardrail", fc=C["llm"], fs=12)
arrow(ax, R(q), L(ia))
for t in tools:
    arrow(ax, R(ia), L(t)); arrow(ax, R(t), L(syn))
arrow(ax, R(syn), L(gr))
for (x, y), n in zip([(0.145, 0.56), (0.34, 0.64), (0.63, 0.64), (0.83, 0.56)], range(1, 5)):
    num(ax, x, y, n, aspect=asp)
save(fig, "langgraph_agent.png")
print("ok")

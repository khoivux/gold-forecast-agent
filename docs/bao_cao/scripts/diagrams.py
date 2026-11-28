"""Vẽ 8 sơ đồ minh họa cho báo cáo (kiến trúc, luồng dữ liệu, KG, pipeline, prequential, sequence, Context Engine, LangGraph).
Dùng: python diagrams.py <thu_muc_ra>"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
plt.rcParams["font.family"] = "DejaVu Sans"
import sys, os
OUT = os.path.join(sys.argv[1] if len(sys.argv) > 1 else ".", "")
os.makedirs(OUT, exist_ok=True)
C = {"m1": "#DCEBFA", "m2": "#FDEBD3", "m3": "#DFF3E3", "web": "#EDE3F7", "db": "#F2F2F2", "llm": "#FBE0E0"}

def box(ax, x, y, w, h, text, fc="#FFFFFF", ec="#333333", fs=10, bold=False, r=0.02):
    p = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0.005,rounding_size={r}", fc=fc, ec=ec, lw=1.2)
    ax.add_patch(p)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
            fontweight="bold" if bold else "normal", wrap=True)

def arrow(ax, x1, y1, x2, y2, text=None, fs=8.5, color="#333333", style="-|>", ls="-", off=(0, 0.012)):
    a = FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style, mutation_scale=13, color=color, lw=1.2, linestyle=ls)
    ax.add_patch(a)
    if text:
        ax.text((x1 + x2) / 2 + off[0], (y1 + y2) / 2 + off[1], text, ha="center", va="bottom", fontsize=fs, color="#222")

def canvas(w=12, h=7):
    fig, ax = plt.subplots(figsize=(w, h))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    return fig, ax

def save(fig, name):
    fig.savefig(OUT + name, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)

# 1. Kiến trúc tổng thể
fig, ax = canvas(13, 7.5)
ax.add_patch(FancyBboxPatch((0.01, 0.05), 0.30, 0.88, boxstyle="round,pad=0.005", fc=C["m1"], ec="#4a7fb5", lw=1.5))
ax.text(0.16, 0.885, "MODULE 1 – Dữ liệu,\nAgent và Web", ha="center", fontsize=10.5, fontweight="bold")
box(ax, 0.03, 0.76, 0.26, 0.09, "Agent thu thập dữ liệu\n(Yahoo, FRED, NY Fed, GPR,\nGDELT, CFTC, GLD)", fs=8)
box(ax, 0.03, 0.62, 0.26, 0.09, "Làm sạch, căn lịch phiên,\nkiểm tra chất lượng (Quality Gate)", fs=8.5)
box(ax, 0.03, 0.47, 0.12, 0.10, "CSDL SQLite\n(raw, news,\nevidence)", fc=C["db"], fs=8.5)
box(ax, 0.17, 0.47, 0.12, 0.10, "Feature Store\n(point-in-time)", fc=C["db"], fs=8.5)
box(ax, 0.03, 0.33, 0.26, 0.09, "Knowledge Graph\nNgày → Sự kiện → Thực thể → Concept", fc=C["db"], fs=8.5)
box(ax, 0.03, 0.19, 0.26, 0.09, "AI Agent (LangGraph)\n+ FastAPI Gateway", fs=8.5)
box(ax, 0.03, 0.07, 0.26, 0.08, "Web Dashboard (Streamlit)", fc=C["web"], fs=9, bold=True)
for y1, y2 in [(0.76, 0.71), (0.62, 0.57)]:
    arrow(ax, 0.16, y1, 0.16, y2)
arrow(ax, 0.09, 0.47, 0.09, 0.42); arrow(ax, 0.16, 0.33, 0.16, 0.28); arrow(ax, 0.16, 0.19, 0.16, 0.15)

ax.add_patch(FancyBboxPatch((0.36, 0.05), 0.30, 0.88, boxstyle="round,pad=0.005", fc=C["m3"], ec="#4c9a5b", lw=1.5))
ax.text(0.51, 0.885, "MODULE 3 – Online & Continual\nLearning", ha="center", fontsize=10.5, fontweight="bold")
box(ax, 0.38, 0.74, 0.26, 0.11, "Xây dựng 21 đặc trưng\nchuẩn hoá z-score đóng băng\nnhãn y/σ20", fs=8.5)
box(ax, 0.38, 0.55, 0.26, 0.14, "Mô hình học trực tuyến\nP1 offline · P2 online\nP3 online + continual\n(SGD, PA, ARF, SGBR)", fs=8.5)
box(ax, 0.38, 0.40, 0.26, 0.10, "Bộ phát hiện drift\n(ADWIN, Page-Hinkley, KS)\n+ bộ nhớ replay", fs=8.5)
box(ax, 0.38, 0.19, 0.26, 0.12, "API dự báo + giải thích\n(FastAPI: /forecast,\n/explanation, /drift-status)", fs=8.5, bold=True)
arrow(ax, 0.51, 0.74, 0.51, 0.69); arrow(ax, 0.51, 0.55, 0.51, 0.50); arrow(ax, 0.51, 0.40, 0.51, 0.31)

ax.add_patch(FancyBboxPatch((0.71, 0.05), 0.28, 0.88, boxstyle="round,pad=0.005", fc=C["m2"], ec="#c98a2b", lw=1.5))
ax.text(0.85, 0.885, "MODULE 2 –\nXAI & Concept", ha="center", fontsize=10.5, fontweight="bold")
box(ax, 0.73, 0.72, 0.24, 0.11, "Tính đóng góp đặc trưng\nSHAP (LinearExplainer)\nφᵢ = wᵢ·xᵢ", fs=8.5)
box(ax, 0.73, 0.55, 0.24, 0.11, "Context Engine\nánh xạ 21 đặc trưng →\n10 concept thị trường", fs=8.5)
box(ax, 0.73, 0.38, 0.24, 0.11, "Evidence + Explanation\nObject (JSON)", fs=8.5)
box(ax, 0.73, 0.19, 0.24, 0.12, "LLM sinh lời giải thích\ntự nhiên (có guardrail,\nfallback template)", fc=C["llm"], fs=8.5)
arrow(ax, 0.85, 0.72, 0.85, 0.66); arrow(ax, 0.85, 0.55, 0.85, 0.49); arrow(ax, 0.85, 0.38, 0.85, 0.31)

arrow(ax, 0.29, 0.52, 0.38, 0.78, "dữ liệu\nngày", fs=8, off=(0.035,0))
arrow(ax, 0.64, 0.60, 0.73, 0.77, "w(t), x(t), ŷ", fs=8, off=(-0.03,0))
arrow(ax, 0.73, 0.24, 0.64, 0.24, "giải thích", fs=8)
arrow(ax, 0.38, 0.23, 0.29, 0.23, "JSON dự báo\n+ giải thích", fs=8)
arrow(ax, 0.29, 0.21, 0.38, 0.21, None, ls="--")
ax.text(0.335, 0.175, "gọi API", ha="center", fontsize=8)
save(fig, "kien_truc_tong_the.png")

# 2. Luồng dữ liệu module 1
fig, ax = canvas(13, 5.2)
srcs = ["Yahoo Finance\nGC=F, SI=F, DXY,\nCL=F, ^GSPC", "FRED / Bộ Tài chính Mỹ\nDFII10, DGS2, T10YIE", "NY Fed\nEFFR", "Caldara–Iacoviello\nGPR ngày", "SPDR GLD\nlượng vàng (tấn)", "CFTC COT\nvị thế đầu cơ", "GDELT\ntin tức, tone"]
for i, s in enumerate(srcs):
    box(ax, 0.01, 0.88 - i * 0.135, 0.17, 0.11, s, fc=C["m1"], fs=7.5)
    arrow(ax, 0.18, 0.935 - i * 0.135, 0.25, 0.5)
box(ax, 0.25, 0.38, 0.13, 0.24, "Collector\n(lập lịch\nAPScheduler /\nTask Scheduler\n07:00 hằng ngày)", fs=8.5)
box(ax, 0.42, 0.55, 0.14, 0.17, "SQLite raw\nraw_market_quotes\nraw_macro, raw_gpr\nnews_evidence", fc=C["db"], fs=8)
box(ax, 0.42, 0.28, 0.14, 0.17, "Cleaner\ncăn lịch phiên vàng\nđộ trễ công bố\nffill ≤ 3, không bfill", fs=8)
box(ax, 0.60, 0.40, 0.14, 0.20, "Quality Gate\nkiểm tra khoảng trống,\ngiá trị bất thường,\nrò rỉ tương lai", fs=8)
box(ax, 0.78, 0.66, 0.20, 0.15, "Feature Store\n(CSV/Parquet, snapshot\nSHA-256)", fc=C["db"], fs=8.5)
box(ax, 0.78, 0.43, 0.20, 0.15, "Evidence Store\n(tin bài: tiêu đề, URL,\nnguồn, tone)", fc=C["db"], fs=8.5)
box(ax, 0.78, 0.20, 0.20, 0.15, "Knowledge Graph\n(kg_nodes, kg_edges)", fc=C["db"], fs=8.5)
arrow(ax, 0.38, 0.55, 0.42, 0.63); arrow(ax, 0.49, 0.55, 0.49, 0.45); arrow(ax, 0.56, 0.37, 0.60, 0.45)
arrow(ax, 0.74, 0.55, 0.78, 0.72); arrow(ax, 0.74, 0.50, 0.78, 0.50); arrow(ax, 0.88, 0.43, 0.88, 0.35)
ax.text(0.88, 0.13, "→ Module 3 (huấn luyện), Agent, Web", ha="center", fontsize=8.5, style="italic")
save(fig, "luong_du_lieu_m1.png")

# 3. Lược đồ KG
fig, ax = canvas(11, 5.5)
nodes = {"Date": (0.10, 0.5, "#cfe2f3"), "Event": (0.33, 0.78, "#fde9c8"), "MarketMetric": (0.33, 0.22, "#d9ead3"),
         "Entity": (0.60, 0.78, "#ead1dc"), "Concept": (0.60, 0.22, "#fff2cc"), "Gold / Target": (0.88, 0.5, "#f4cccc")}
for n, (x, y, c) in nodes.items():
    box(ax, x - 0.08, y - 0.07, 0.16, 0.14, n, fc=c, fs=10, bold=True, r=0.05)
def e(a, b, t, off=(0, 0.01)):
    xa, ya, _ = nodes[a]; xb, yb, _ = nodes[b]
    arrow(ax, xa + (0.08 if xb > xa else 0), ya + (0.07 if yb > ya else (-0.07 if yb < ya else 0)) * (0 if xb != xa else 1),
          xb - (0.08 if xb > xa else -0.08 if xb < xa else 0), yb, t, fs=8.5, off=off)
arrow(ax, 0.16, 0.55, 0.25, 0.75, "OCCURRED_ON", fs=8.5, off=(-0.05, 0))
arrow(ax, 0.16, 0.45, 0.25, 0.25, "RECORDED_METRIC", fs=8.5, off=(-0.06, -0.03))
arrow(ax, 0.41, 0.78, 0.52, 0.78, "MENTIONS", fs=8.5)
arrow(ax, 0.38, 0.71, 0.55, 0.29, "CLASSIFIED_AS", fs=8.5, off=(-0.075, 0))
arrow(ax, 0.60, 0.71, 0.60, 0.29, "RELATES_TO", fs=8.5, off=(0.06, 0))
arrow(ax, 0.68, 0.25, 0.81, 0.45, "IMPACTS", fs=8.5, off=(0.03, -0.03))
arrow(ax, 0.41, 0.20, 0.52, 0.20, "IMPACTS", fs=8.5)
save(fig, "luoc_do_kg.png")

# 4. Ba pipeline
fig, ax = canvas(13, 5.5)
box(ax, 0.01, 0.38, 0.16, 0.24, "Pretrain\n2003–2008\n(cùng một ảnh chụp\nmô hình)", fc=C["db"], fs=9, bold=True)
rows = [("P1 – Offline", "Đóng băng mô hình, chỉ dự báo", "#e8e8e8", 0.74),
        ("P2 – Online", "Mỗi phiên: dự báo → nhận nhãn trễ 1 phiên → học 1 bước", C["m1"], 0.42),
        ("P3 – Online + Continual", "Như P2 + replay k = 2 mẫu cũ mỗi phiên\n+ bộ phát hiện drift; khi drift: mở đoạn nhớ mới,\nđặt lại Polyak, học tăng tốc m = 2 lần trong N = 50 phiên", C["m3"], 0.06)]
for name, desc, c, y in rows:
    box(ax, 0.24, y, 0.18, 0.20, name.replace(" + ", "\n+ "), fc=c, fs=10, bold=True)
    box(ax, 0.46, y, 0.36, 0.20, desc, fc="white", fs=8.5)
    arrow(ax, 0.17, 0.5, 0.24, y + 0.10)
    arrow(ax, 0.42, y + 0.10, 0.46, y + 0.10)
    arrow(ax, 0.82, y + 0.10, 0.86, 0.5)
box(ax, 0.86, 0.36, 0.13, 0.28, "Đánh giá trên\ncùng tập test\n2009–2026\n(DA, MSE,\nMAE, RMSE)", fc=C["m2"], fs=9)
save(fig, "ba_pipeline.png")

# 5. Prequential
fig, ax = canvas(12, 3.6)
for i in range(6):
    x = 0.05 + i * 0.15
    box(ax, x, 0.45, 0.12, 0.2, f"phiên t{'' if i == 2 else ('−' + str(2 - i) if i < 2 else '+' + str(i - 2))}", fc="#f5f5f5", fs=9)
box(ax, 0.32, 0.05, 0.36, 0.25, "Tại phiên t:  ① nhận nhãn y(t−1) → P2, P3 học\n② P1, P2, P3 dự báo ŷ(t)   ③ ghi sai số khi y(t) đến", fc=C["m3"], fs=9)
arrow(ax, 0.41, 0.45, 0.45, 0.30)
for i in range(5):
    arrow(ax, 0.17 + i * 0.15, 0.55, 0.20 + i * 0.15, 0.55)
ax.text(0.5, 0.82, "Đánh giá tuần tự (prequential): dự báo trước – học sau, không có dữ liệu tương lai", ha="center", fontsize=10.5)
save(fig, "prequential.png")

# 6. Luồng XAI sequence
fig, ax = canvas(13, 7)
lanes = ["Người dùng\n(Web)", "Module 1\nAgent/API", "Module 3\nAPI dự báo", "Mô hình\nSGD + P3", "Module 2\nXAI + Concept", "LLM"]
xs = [0.07 + i * 0.172 for i in range(6)]
for x, l in zip(xs, lanes):
    box(ax, x - 0.07, 0.88, 0.14, 0.09, l, fc=C["web"] if "Web" in l else "#eef3f8", fs=9, bold=True)
    ax.plot([x, x], [0.05, 0.88], ls="--", color="#999", lw=0.8)
steps = [(0, 1, "1. Hỏi / mở trang dự báo"), (1, 2, "2. GET /forecast"), (2, 3, "3. Dữ liệu mới nhất → ŷ(t), w(t), x(t)"),
         (2, 4, "4. Gọi hàm XAI"), (4, 4, "5. SHAP φᵢ → 10 concept + evidence"), (4, 5, "6. Explanation Object"),
         (5, 4, "7. Lời giải thích tự nhiên"), (4, 2, "8. Kiểm tra guardrail"), (2, 1, "9. JSON: dự báo + concept + lời giải thích"),
         (1, 0, "10. Hiển thị biểu đồ, concept, giải thích")]
y = 0.82
for a, b, t in steps:
    if a == b:
        ax.text(xs[a] + 0.01, y, t, fontsize=8.5, va="center")
    else:
        arrow(ax, xs[a], y, xs[b], y, None)
        ax.text((xs[a] + xs[b]) / 2, y + 0.008, t, ha="center", va="bottom", fontsize=8.3)
    y -= 0.075
save(fig, "luong_xai_sequence.png")

# 7. Context engine 4 bước
fig, ax = canvas(13, 3.2)
st = [("21 đặc trưng\nđã chuẩn hoá\nx(t)", C["m1"]), ("Đóng góp\nφᵢ(t) = wᵢ(t)·xᵢ(t)\n(SHAP tuyến tính)", C["m3"]),
      ("10 concept\nscore(c) = |Σ φᵢ|\n+ expected_sign", C["m2"]), ("Explanation\nObject (JSON)\n+ evidence", "#eeeeee"), ("LLM diễn đạt\n(guardrail số liệu)", C["llm"])]
for i, (t, c) in enumerate(st):
    box(ax, 0.01 + i * 0.2, 0.2, 0.17, 0.6, t, fc=c, fs=9.5)
    if i < 4:
        arrow(ax, 0.18 + i * 0.2, 0.5, 0.21 + i * 0.2, 0.5)
save(fig, "context_engine.png")

# 8. LangGraph agent
fig, ax = canvas(12, 5)
box(ax, 0.01, 0.42, 0.13, 0.16, "Câu hỏi\nngười dùng", fc=C["web"], fs=9)
box(ax, 0.19, 0.42, 0.15, 0.16, "intent_analyzer\n(phân loại\nđa ý định)", fs=9)
tools_ = ["MARKET_DATA\nget_latest_market_data", "EXPLAIN_PREDICTION\nforecast + XAI + KG", "NEWS\nget_top_news + KG", "DRIFT\ncheck_drift_status"]
for i, t in enumerate(tools_):
    box(ax, 0.41, 0.78 - i * 0.22, 0.22, 0.17, t, fc=C["m1"], fs=8.5)
    arrow(ax, 0.34, 0.5, 0.41, 0.865 - i * 0.22)
    arrow(ax, 0.63, 0.865 - i * 0.22, 0.69, 0.5)
box(ax, 0.69, 0.40, 0.14, 0.2, "gather +\nsynthesizer\n(LLM hoặc\ntemplate)", fs=9)
box(ax, 0.87, 0.40, 0.12, 0.2, "guardrail\nsố liệu\n→ trả lời", fc=C["llm"], fs=9)
arrow(ax, 0.14, 0.5, 0.19, 0.5); arrow(ax, 0.83, 0.5, 0.87, 0.5)
save(fig, "langgraph_agent.png")
print("ok")

"""
visualize_for_report.py
Tạo toàn bộ figure cho báo cáo từ kết quả thực nghiệm đã có sẵn.
Chạy từ thư mục: d:\DATN\module-3\experiments\
    python visualize_for_report.py
Figure xuất ra: results/figures/report/
"""

from __future__ import annotations
import sys, warnings, os
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import LinearSegmentedColormap
warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent
OUTDIR = ROOT / "results" / "figures" / "report"
OUTDIR.mkdir(parents=True, exist_ok=True)

# ── Màu sắc nhất quán ────────────────────────────────────────────────────────
SURFACE  = "#fcfcfb"
INK      = "#0b0b0b"
INK2     = "#52514e"
MUTED    = "#898781"
GRID     = "#e8e7e3"
RAMP     = ["#cde2fb","#9ec5f4","#6da7ec","#3987e5","#256abf","#184f95","#0d366b"]
CMAP_SEQ = LinearSegmentedColormap.from_list("seq_blue", RAMP)

# Màu cho từng cấu hình (nhất quán qua tất cả figure)
CONFIG_COLORS = {
    "B1": "#898781",   # xám
    "B2": "#e8a000",   # cam
    "M1a":"#3987e5",   # xanh dương
    "M1b":"#6da7ec",   # xanh nhạt
    "M2": "#184f95",   # xanh đậm
    "M3": "#256abf",   # xanh vừa
    "POOL":"#52514e",  # xám đậm
}
CONFIG_LABEL = {
    "B1":"B1 (Dự báo = 0)",
    "B2":"B2 (Offline, retrain quý)",
    "M1a":"M1a (Online + burn-in)",
    "M1b":"M1b (Online, cold start)",
    "M2":"M2 (Pretrain + online)",
    "M3":"M3 (Continual Learning)",
    "POOL":"POOL (Ensemble)",
}

REGIMES = [
    {"id":1,"start":"2009-01-01","end":"2011-08-31","label":"R1\nPhục hồi"},
    {"id":2,"start":"2011-09-01","end":"2015-12-31","label":"R2\nGiảm dài"},
    {"id":3,"start":"2016-01-01","end":"2018-12-31","label":"R3\nĐi ngang"},
    {"id":4,"start":"2019-01-01","end":"2020-02-29","label":"R4\nTăng"},
    {"id":5,"start":"2020-03-01","end":"2020-04-30","label":"R5\nCOVID"},
    {"id":6,"start":"2020-05-01","end":"2021-12-31","label":"R6\nHậu COVID"},
    {"id":7,"start":"2022-01-01","end":"2023-12-31","label":"R7\nFed siết"},
    {"id":8,"start":"2024-01-01","end":"2026-10-31","label":"R8\nĐỉnh liên tiếp"},
]

def style_ax(ax, title="", xlabel="", ylabel=""):
    ax.set_facecolor(SURFACE)
    for spine in ax.spines.values():
        spine.set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=8.5)
    ax.grid(axis="y", color=GRID, linewidth=0.6, zorder=0)
    if title:  ax.set_title(title, color=INK, fontsize=10, loc="left", pad=6)
    if xlabel: ax.set_xlabel(xlabel, color=INK2, fontsize=8.5)
    if ylabel: ax.set_ylabel(ylabel, color=INK2, fontsize=8.5)

def savefig(fig, name):
    path = OUTDIR / name
    fig.savefig(path, facecolor=SURFACE, bbox_inches="tight", dpi=150)
    plt.close(fig)
    print(f"  Saved: {path.relative_to(ROOT)}")

# ══════════════════════════════════════════════════════════════════════════════
# Figure 1: 8 feature — phân phối & thống kê mô tả
# ══════════════════════════════════════════════════════════════════════════════
def fig_feature_distribution():
    df = pd.read_csv(ROOT / "data/processed/gold_daily.csv", index_col=0, parse_dates=True)
    features_8 = ["ret_lag_1","ret_lag_2","mom_5","vol_20",
                  "vol_ratio_5_20","dxy_ret_5","real_yield_diff_5","dist_ma_20"]
    feat_labels = {
        "ret_lag_1":        "ret_lag_1\n(Lợi suất hôm nay)",
        "ret_lag_2":        "ret_lag_2\n(Lợi suất hôm qua)",
        "mom_5":            "mom_5\n(Đà 5 phiên)",
        "vol_20":           "vol_20\n(Biến động 20 phiên)",
        "vol_ratio_5_20":   "vol_ratio_5_20\n(Tỉ số biến động)",
        "dxy_ret_5":        "dxy_ret_5\n(USD 5 phiên)",
        "real_yield_diff_5":"real_yield_diff_5\n(Lãi suất thực Δ5)",
        "dist_ma_20":       "dist_ma_20\n(Giá cách MA20)",
    }
    concepts = {
        "ret_lag_1":"Market Momentum","ret_lag_2":"Market Momentum",
        "mom_5":"Market Momentum","dist_ma_20":"Market Momentum",
        "vol_20":"Volatility","vol_ratio_5_20":"Volatility",
        "dxy_ret_5":"USD Weakness","real_yield_diff_5":"Real Yield Pressure",
    }
    concept_colors = {
        "Market Momentum":"#3987e5","Volatility":"#e8a000",
        "USD Weakness":"#256abf","Real Yield Pressure":"#c0392b",
    }

    # Tính feature từ dữ liệu thô
    p = df["gold_price"].copy()
    r = np.log(p / p.shift(1))

    feat_data = {}
    feat_data["ret_lag_1"]          = r.shift(0)
    feat_data["ret_lag_2"]          = r.shift(1)
    feat_data["mom_5"]              = r.rolling(5).sum()
    feat_data["vol_20"]             = r.rolling(20).std()
    feat_data["vol_ratio_5_20"]     = r.rolling(5).std() / r.rolling(20).std()
    if "dxy" in df.columns:
        d = np.log(df["dxy"] / df["dxy"].shift(5))
        feat_data["dxy_ret_5"] = d
    else:
        feat_data["dxy_ret_5"] = pd.Series(np.nan, index=df.index)
    if "real_yield" in df.columns:
        feat_data["real_yield_diff_5"] = df["real_yield"] - df["real_yield"].shift(5)
    else:
        feat_data["real_yield_diff_5"] = pd.Series(np.nan, index=df.index)
    feat_data["dist_ma_20"] = p / p.rolling(20).mean() - 1

    fig, axes = plt.subplots(2, 4, figsize=(14, 7))
    fig.patch.set_facecolor(SURFACE)
    fig.suptitle("Hình 3.X — Phân phối 8 đặc trưng đầu vào (2003–2026, trước chuẩn hóa)",
                 color=INK, fontsize=11, x=0.01, ha="left")

    for ax, feat in zip(axes.flat, features_8):
        vals = feat_data[feat].dropna()
        q1, q99 = vals.quantile(0.01), vals.quantile(0.99)
        vals_clipped = vals.clip(q1, q99)
        c = concept_colors[concepts[feat]]
        ax.hist(vals_clipped, bins=60, color=c, alpha=0.75, linewidth=0)
        ax.axvline(0, color=INK, linewidth=0.8, linestyle="--", alpha=0.5)
        style_ax(ax, title=feat_labels[feat])
        ax.set_xlabel(f"μ={vals.mean():.4f}  σ={vals.std():.4f}", fontsize=7.5, color=INK2)
        ax.yaxis.set_visible(False)

    # Legend concept
    patches = [mpatches.Patch(color=c, label=k)
               for k, c in concept_colors.items()]
    fig.legend(handles=patches, loc="lower center", ncol=4,
               fontsize=8.5, frameon=False, labelcolor=INK2)
    fig.tight_layout(rect=[0, 0.04, 1, 0.97])
    savefig(fig, "F01_feature_distributions.png")

# ══════════════════════════════════════════════════════════════════════════════
# Figure 2: Tương quan giữa các feature (heatmap)
# ══════════════════════════════════════════════════════════════════════════════
def fig_feature_correlation():
    df = pd.read_csv(ROOT / "data/processed/gold_daily.csv", index_col=0, parse_dates=True)
    p = df["gold_price"]
    r = np.log(p / p.shift(1))

    feat_map = {
        "ret_lag_1": r.shift(0),
        "ret_lag_2": r.shift(1),
        "mom_5":     r.rolling(5).sum(),
        "vol_20":    r.rolling(20).std(),
        "vol_ratio_5_20": r.rolling(5).std() / r.rolling(20).std(),
        "dxy_ret_5": (np.log(df["dxy"]/df["dxy"].shift(5)) if "dxy" in df.columns
                      else pd.Series(np.nan, index=df.index)),
        "real_yield_diff_5": (df["real_yield"]-df["real_yield"].shift(5) if "real_yield" in df.columns
                              else pd.Series(np.nan, index=df.index)),
        "dist_ma_20": p / p.rolling(20).mean() - 1,
    }
    fdf = pd.DataFrame(feat_map).dropna()
    corr = fdf.corr()

    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    fig.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)

    cmap2 = LinearSegmentedColormap.from_list("div", ["#c0392b","#fcfcfb","#3987e5"])
    im = ax.imshow(corr.values, cmap=cmap2, vmin=-1, vmax=1)
    labels = list(corr.columns)
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=35, ha="right", fontsize=8.5, color=INK2)
    ax.set_yticklabels(labels, fontsize=8.5, color=INK2)
    for i in range(len(labels)):
        for j in range(len(labels)):
            v = corr.values[i,j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7.5,
                    color=SURFACE if abs(v) > 0.6 else INK)
    for spine in ax.spines.values(): spine.set_visible(False)
    ax.tick_params(length=0)
    plt.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    ax.set_title("Hình 3.X — Ma trận tương quan 8 đặc trưng (2003–2026)\n"
                 "Cặp cao nhất: mom_5 ~ dist_ma_20 = +0.76 (cùng đo xu hướng ngắn hạn)",
                 color=INK, fontsize=9.5, loc="left")
    fig.tight_layout()
    savefig(fig, "F02_feature_correlation.png")

# ══════════════════════════════════════════════════════════════════════════════
# Figure 3: VIF của 8 feature
# ══════════════════════════════════════════════════════════════════════════════
def fig_vif():
    vif = pd.read_csv(ROOT / "results/data_audit_vif_core.csv", index_col=0, header=0)
    vif.columns = ["VIF"]
    vif = vif.sort_values("VIF", ascending=True)

    fig, ax = plt.subplots(figsize=(7, 4))
    fig.patch.set_facecolor(SURFACE)
    colors = ["#e8a000" if v >= 5 else "#3987e5" for v in vif["VIF"]]
    bars = ax.barh(vif.index, vif["VIF"], color=colors, height=0.55, zorder=3)
    ax.axvline(5, color="#c0392b", linewidth=1, linestyle="--", label="Ngưỡng lo ngại (VIF=5)")
    ax.axvline(10, color="#c0392b", linewidth=1, linestyle=":", label="Ngưỡng nghiêm trọng (VIF=10)")
    for bar, v in zip(bars, vif["VIF"]):
        ax.text(bar.get_width() + 0.03, bar.get_y() + bar.get_height()/2,
                f"{v:.2f}", va="center", fontsize=8.5, color=INK)
    style_ax(ax, title="Hình 3.X — Variance Inflation Factor (VIF) của 8 đặc trưng",
             xlabel="VIF", ylabel="")
    ax.legend(fontsize=8.5, frameon=False, labelcolor=INK2)
    ax.set_xlim(0, max(vif["VIF"]) * 1.2)
    fig.tight_layout()
    savefig(fig, "F03_vif.png")

# ══════════════════════════════════════════════════════════════════════════════
# Figure 4: Ablation — đóng góp từng feature
# ══════════════════════════════════════════════════════════════════════════════
def fig_ablation_feature():
    abl = pd.read_csv(ROOT / "results/ablation_core.csv")
    # chỉ lấy dòng "bỏ" (không lấy "thêm")
    drop = abl[abl["ho"] == "bo"].copy()
    drop["feature"] = drop["bien the"].str.replace("bo ", "")
    drop = drop.sort_values("doi MAE %", ascending=False)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    fig.patch.set_facecolor(SURFACE)
    colors = ["#e8a000" if v > 0 else "#3987e5" for v in drop["doi MAE %"]]
    bars = ax.barh(drop["feature"], drop["doi MAE %"], color=colors, height=0.55, zorder=3)
    ax.axvline(0, color=INK, linewidth=0.8)
    for bar, v in zip(bars, drop["doi MAE %"]):
        ax.text(v + (0.002 if v >= 0 else -0.002),
                bar.get_y() + bar.get_height()/2,
                f"{v:+.3f}%", va="center",
                ha="left" if v >= 0 else "right", fontsize=8, color=INK)
    style_ax(ax, title="Hình 3.X — Ablation: thay đổi MAE khi bỏ từng feature (2009–2026)\n"
                       "Giá trị dương = feature có ích (bỏ đi thì xấu hơn)",
             xlabel="Thay đổi MAE (%)", ylabel="Feature bị bỏ")
    fig.tight_layout()
    savefig(fig, "F04_ablation_feature.png")

# ══════════════════════════════════════════════════════════════════════════════
# Figure 5: Concept ablation (explain_ablation) — group Shapley vs ablation
# ══════════════════════════════════════════════════════════════════════════════
def fig_concept_ablation():
    ea = pd.read_csv(ROOT / "results/explain_ablation.csv")
    ea = ea.sort_values("ablation_rel_mae_rise", ascending=False)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    fig.patch.set_facecolor(SURFACE)

    concept_colors_list = [
        "#3987e5","#256abf","#e8a000","#c0392b","#6da7ec","#52514e","#898781"
    ]
    colors = [concept_colors_list[i % len(concept_colors_list)] for i in range(len(ea))]

    # Subplot 1: ablation RelMAE rise
    ax1 = axes[0]
    bars1 = ax1.barh(ea["concept"], ea["ablation_rel_mae_rise"]*100, color=colors, height=0.55)
    ax1.axvline(0, color=INK, linewidth=0.8)
    for bar, v in zip(bars1, ea["ablation_rel_mae_rise"]*100):
        ax1.text(v + 0.02, bar.get_y()+bar.get_height()/2,
                 f"{v:+.2f}%", va="center", fontsize=8, color=INK)
    style_ax(ax1, title="(a) Tăng RelMAE khi bỏ concept\n(dương = concept có ích)",
             xlabel="RelMAE tăng (%)", ylabel="Market Concept")

    # Subplot 2: group Shapley share
    ax2 = axes[1]
    bars2 = ax2.barh(ea["concept"], ea["group_shapley_share_pct"], color=colors, height=0.55)
    for bar, v in zip(bars2, ea["group_shapley_share_pct"]):
        ax2.text(v + 0.3, bar.get_y()+bar.get_height()/2,
                 f"{v:.1f}%", va="center", fontsize=8, color=INK)
    style_ax(ax2, title="(b) Tỷ phần Group Shapley\n(phương pháp attribution tổng hợp)",
             xlabel="Tỷ phần (%)", ylabel="")

    fig.suptitle("Hình 3.X — Đánh giá tầm quan trọng Market Concepts: Ablation vs Attribution",
                 color=INK, fontsize=11, x=0.01, ha="left")
    fig.tight_layout()
    savefig(fig, "F05_concept_ablation.png")

# ══════════════════════════════════════════════════════════════════════════════
# Figure 6: Concept contribution theo regime (heatmap)
# ══════════════════════════════════════════════════════════════════════════════
def fig_concept_regimes():
    online = pd.read_csv(ROOT / "results/explain_regimes_online.csv", index_col=0)
    static = pd.read_csv(ROOT / "results/explain_regimes_static.csv", index_col=0)

    regime_labels = {f"R{r['id']}": r["label"] for r in REGIMES}
    online.columns = [f"R{i+1}" for i in range(len(online.columns))]
    static.columns = [f"R{i+1}" for i in range(len(static.columns))]

    vmax = max(float(online.max().max()), float(static.max().max()))
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=True)
    fig.patch.set_facecolor(SURFACE)

    for ax, m, title in [(axes[0], online, "Mô hình Online (trọng số thay đổi)"),
                         (axes[1], static, "Mô hình Đóng băng 2008")]:
        ax.set_facecolor(SURFACE)
        ax.imshow(m.to_numpy()*100, cmap=CMAP_SEQ, vmin=0, vmax=vmax*100, aspect="auto")
        ax.set_xticks(range(m.shape[1]))
        ax.set_xticklabels(m.columns, color=INK2, fontsize=8)
        ax.set_yticks(range(m.shape[0]))
        ax.set_yticklabels(m.index, color=INK2, fontsize=8.5)
        ax.set_title(title, color=INK, fontsize=10, loc="left")
        for i in range(m.shape[0]):
            for j in range(m.shape[1]):
                v = m.iat[i,j]*100
                ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=8,
                        color=SURFACE if v > 55*vmax else INK)
        for s in ax.spines.values(): s.set_visible(False)
        ax.tick_params(length=0)

    # Thêm label chế độ ở axes[0]
    for j, (rid, lbl) in enumerate(regime_labels.items()):
        axes[0].text(j, -0.8, lbl.replace("\n","\n"), ha="center", va="top",
                     fontsize=6.5, color=INK2, transform=axes[0].get_xaxis_transform())

    corr = float(np.corrcoef(online.to_numpy().ravel(), static.to_numpy().ravel())[0,1])
    fig.suptitle(f"Hình 3.X — Tỷ phần đóng góp (%) theo Market Concept, 8 chế độ thị trường\n"
                 f"Tương quan hai bản đồ r={corr:.2f} → thay đổi giải thích do DỮ LIỆU (không phải mô hình)",
                 color=INK, fontsize=10, x=0.01, ha="left")
    fig.tight_layout()
    savefig(fig, "F06_concept_regimes_heatmap.png")

# ══════════════════════════════════════════════════════════════════════════════
# Figure 7: Explanation drift — phân phối concept theo thời gian (line chart)
# ══════════════════════════════════════════════════════════════════════════════
def fig_explanation_drift():
    if not (ROOT / "results/explain_arrays.npz").exists():
        print("  Skip F07: explain_arrays.npz not found (run explain_ablation.py first)")
        return

    data = np.load(ROOT / "results/explain_arrays.npz", allow_pickle=True)
    X = data["X"]
    W = data["W"]
    names = list(data["names"])
    dates = pd.to_datetime(data["dates"])

    import yaml
    concepts_file = ROOT.parent.parent / "module-2" / "config" / "concepts.yaml"
    if not concepts_file.exists():
        print("  Skip F07: concepts.yaml not found")
        return
    concepts_cfg = yaml.safe_load(concepts_file.read_text(encoding="utf-8"))["concepts"]
    mapping = {}
    for concept, body in concepts_cfg.items():
        if body.get("owner") != "M3": continue
        for feat in body.get("features", []):
            mapping[feat] = concept.replace(" (M3 daily)", "")

    # Tính contribution per session
    contrib = W * X  # shape (T, n_features)
    concepts_present = sorted(set(mapping.get(n, "Other") for n in names))
    contrib_df = pd.DataFrame(index=dates)
    for c in concepts_present:
        cols = [i for i,n in enumerate(names) if mapping.get(n) == c]
        if cols:
            contrib_df[c] = np.abs(contrib[:, cols].sum(axis=1))
    # Tính share
    total = contrib_df.sum(axis=1).replace(0, np.nan)
    share_df = contrib_df.div(total, axis=0)

    # Rolling mean 60 phiên
    rolling = share_df.rolling(60, min_periods=20).mean()

    fig, ax = plt.subplots(figsize=(13, 5))
    fig.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)
    concept_colors_map = {
        "Volatility Persistence":"#3987e5","Volatility":"#6da7ec",
        "Market Momentum":"#e8a000","USD Weakness":"#256abf",
        "Safe-Haven Demand":"#c0392b","Real Yield Pressure":"#52514e",
        "Downside Risk":"#898781",
    }
    for c in rolling.columns:
        col = concept_colors_map.get(c, "#0b0b0b")
        ax.plot(rolling.index, rolling[c]*100, label=c, color=col, linewidth=1.4, alpha=0.9)

    # Vẽ đường phân chia regime
    for r in REGIMES:
        ax.axvline(pd.Timestamp(r["start"]), color=GRID, linewidth=0.8, linestyle="--", alpha=0.6)
        ax.text(pd.Timestamp(r["start"]), ax.get_ylim()[1] if ax.get_ylim()[1] > 0 else 50,
                r["label"].split("\n")[0], color=INK2, fontsize=6.5, va="top", rotation=90)

    ax.legend(ncol=2, fontsize=8, frameon=False, labelcolor=INK2, loc="upper right")
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:.0f}%"))
    style_ax(ax, title="Hình 3.X — Explanation Drift: Tỷ phần đóng góp Market Concept theo thời gian\n"
                       "(cuốn 60 phiên, mô hình biến động online)",
             xlabel="", ylabel="Tỷ phần đóng góp (%)")
    fig.tight_layout()
    savefig(fig, "F07_explanation_drift_timeseries.png")

# ══════════════════════════════════════════════════════════════════════════════
# Figure 8: Hiệu năng các cấu hình — Table1 RelMAE bar chart
# ══════════════════════════════════════════════════════════════════════════════
def fig_relmae_comparison():
    t1 = pd.read_csv(ROOT / "results/return_h1_core/table1_main.csv", index_col=0)
    configs = [c for c in ["B2","M1a","M1b","M2","M3","POOL"] if c in t1.index]
    vals = t1.loc[configs, "rel_mae"]
    ci_lo = t1.loc[configs, "ci_low"]
    ci_hi = t1.loc[configs, "ci_high"]
    errs = [(v - lo, hi - v) for v, lo, hi in zip(vals, ci_lo, ci_hi)]

    fig, ax = plt.subplots(figsize=(9, 4.5))
    fig.patch.set_facecolor(SURFACE)
    x = np.arange(len(configs))
    colors_bar = [CONFIG_COLORS.get(c, "#0b0b0b") for c in configs]
    bars = ax.bar(x, vals, 0.5, color=colors_bar, zorder=3,
                  yerr=np.array(errs).T, capsize=4, error_kw={"linewidth":1.2,"color":INK2})
    ax.axhline(1.0, color=INK, linewidth=1.2, linestyle="--", label="B1 (RelMAE = 1.0)")

    for bar, v, cfg in zip(bars, vals, configs):
        ax.text(bar.get_x()+bar.get_width()/2, v + 0.0004,
                f"{v:.4f}", ha="center", va="bottom", fontsize=8, color=INK)

    ax.set_xticks(x)
    ax.set_xticklabels([CONFIG_LABEL.get(c, c) for c in configs],
                       rotation=15, ha="right", fontsize=8.5)
    ax.set_ylim(0.994, 1.008)
    ax.legend(fontsize=8.5, frameon=False)
    style_ax(ax, title="Hình 3.X — RelMAE các cấu hình (task: return h=1, 8 feature, 2009–2026)\n"
                       "Thanh lỗi = CI 95% bootstrap khối (block_length=20, 2000 lần)",
             ylabel="RelMAE (thấp hơn = tốt hơn)")
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:.4f}"))
    fig.tight_layout()
    savefig(fig, "F08_relmae_comparison.png")

# ══════════════════════════════════════════════════════════════════════════════
# Figure 9: RelMAE theo regime (heatmap)
# ══════════════════════════════════════════════════════════════════════════════
def fig_relmae_by_regime():
    t4 = pd.read_csv(ROOT / "results/return_h1_core/table4_regime.csv", index_col=0)
    configs_show = [c for c in ["B2","M1a","M2","M3"] if c in t4.index]
    regime_cols = [c for c in t4.columns if c.startswith("R") and c != "n_sessions"]
    t4_show = t4.loc[configs_show, regime_cols].astype(float)
    n_sess = t4.loc["n_sessions", regime_cols].astype(float)

    # Màu: < 1 tốt hơn B1 (xanh), > 1 tệ hơn B1 (đỏ)
    cmap_div = LinearSegmentedColormap.from_list("div", ["#3987e5","#fcfcfb","#c0392b"])
    vmin, vmax = 0.98, 1.03

    fig, ax = plt.subplots(figsize=(11, 4))
    fig.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)
    im = ax.imshow(t4_show.to_numpy(), cmap=cmap_div, vmin=vmin, vmax=vmax, aspect="auto")
    ax.set_xticks(range(len(regime_cols)))
    regime_x_labels = []
    for c in regime_cols:
        idx = int(c[1:]) - 1
        if idx < len(REGIMES):
            lbl = f"{c}\n{REGIMES[idx]['label'].replace(chr(10),' ')}"
            n = int(n_sess[c])
            regime_x_labels.append(f"{c}\nn={n}")
        else:
            regime_x_labels.append(c)
    ax.set_xticklabels(regime_x_labels, fontsize=8, color=INK2)
    ax.set_yticks(range(len(configs_show)))
    ax.set_yticklabels([CONFIG_LABEL.get(c, c) for c in configs_show], fontsize=8.5, color=INK2)
    for i, cfg in enumerate(configs_show):
        for j, reg in enumerate(regime_cols):
            v = t4_show.at[cfg, reg]
            ax.text(j, i, f"{v:.3f}", ha="center", va="center", fontsize=8,
                    color=SURFACE if abs(v - 1) > 0.012 else INK)
    for s in ax.spines.values(): s.set_visible(False)
    ax.tick_params(length=0)
    plt.colorbar(im, ax=ax, fraction=0.02, pad=0.01,
                 label="RelMAE (< 1.0 = tốt hơn B1)")
    ax.set_title("Hình 3.X — RelMAE theo 8 chế độ thị trường (task: return h=1)\n"
                 "Xanh = tốt hơn B1; Đỏ = kém hơn B1",
                 color=INK, fontsize=10, loc="left")
    fig.tight_layout()
    savefig(fig, "F09_relmae_by_regime.png")

# ══════════════════════════════════════════════════════════════════════════════
# Figure 10: Chi phí tính toán — cost frontier
# ══════════════════════════════════════════════════════════════════════════════
def fig_cost_frontier():
    t2 = pd.read_csv(ROOT / "results/return_h1_core/table2_cost.csv", index_col=0)
    t1 = pd.read_csv(ROOT / "results/return_h1_core/table1_main.csv", index_col=0)
    configs = [c for c in t1.index if c in t2.index and c != "B1"]

    fig, ax = plt.subplots(figsize=(8, 5))
    fig.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)

    for cfg in configs:
        cost_ms = t2.at[cfg, "update_ms_mean"] if "update_ms_mean" in t2.columns else t2.at[cfg, t2.columns[2]]
        rel_mae = t1.at[cfg, "rel_mae"]
        c = CONFIG_COLORS.get(cfg, "#0b0b0b")
        ax.scatter(cost_ms, rel_mae, color=c, s=90, zorder=5)
        ax.annotate(CONFIG_LABEL.get(cfg, cfg), (cost_ms, rel_mae),
                    textcoords="offset points", xytext=(6, 3),
                    fontsize=8, color=INK2)

    ax.axhline(1.0, color=MUTED, linewidth=0.8, linestyle="--")
    style_ax(ax, title="Hình 3.X — Đánh đổi Độ chính xác vs Chi phí tính toán\n"
                       "Góc dưới-trái = tốt nhất (nhanh + chính xác)",
             xlabel="Thời gian cập nhật trung bình (ms/phiên)",
             ylabel="RelMAE (thấp hơn = tốt hơn)")
    ax.set_xscale("log")
    fig.tight_layout()
    savefig(fig, "F10_cost_frontier.png")

# ══════════════════════════════════════════════════════════════════════════════
# Figure 11: So sánh learner — bar chart RelMAE
# ══════════════════════════════════════════════════════════════════════════════
def fig_compare_learners():
    df = pd.read_csv(ROOT / "results/compare_learners_return.csv")
    df = df.sort_values("rel_mae")
    top = df.head(10)

    fig, ax = plt.subplots(figsize=(9, 5))
    fig.patch.set_facecolor(SURFACE)
    highlight = {"PassiveAggressive", "SGD-huber"}
    colors_bar = ["#184f95" if r in highlight else "#9ec5f4" for r in top["learner"]]
    bars = ax.barh(top["learner"], top["rel_mae"], color=colors_bar, height=0.55, zorder=3)
    ax.axvline(1.0, color=MUTED, linewidth=0.8, linestyle="--", label="B1 (baseline)")
    for bar, v in zip(bars, top["rel_mae"]):
        ax.text(v + 0.0003, bar.get_y()+bar.get_height()/2,
                f"{v:.4f}", va="center", fontsize=8, color=INK)
    style_ax(ax, title="Hình 3.X — So sánh Online Learner (top 10 theo RelMAE, task return h=1)\n"
                       "Xanh đậm = learner được chọn trong dự án",
             xlabel="RelMAE")
    ax.legend(fontsize=8.5, frameon=False)
    ax.set_xlim(0.995, 1.005)
    fig.tight_layout()
    savefig(fig, "F11_compare_learners.png")

# ══════════════════════════════════════════════════════════════════════════════
# Figure 12: Giá vàng lịch sử + regime markers
# ══════════════════════════════════════════════════════════════════════════════
def fig_gold_price_regimes():
    df = pd.read_csv(ROOT / "data/processed/gold_daily.csv", index_col=0, parse_dates=True)
    df = df["2003":]

    regime_colors = [
        "#cde2fb","#9ec5f4","#6da7ec","#3987e5",
        "#c0392b","#6da7ec","#256abf","#184f95"
    ]

    fig, axes = plt.subplots(2, 1, figsize=(13, 7), gridspec_kw={"height_ratios":[3,1]})
    fig.patch.set_facecolor(SURFACE)

    ax1 = axes[0]
    ax1.plot(df.index, df["gold_price"], color=INK, linewidth=0.8, alpha=0.9)
    for r, col in zip(REGIMES, regime_colors):
        s, e = pd.Timestamp(r["start"]), pd.Timestamp(r["end"] if r["end"] else "2026-10-31")
        ax1.axvspan(s, e, alpha=0.12, color=col, zorder=0)
        mid = s + (e - s) / 2
        ax1.text(mid, df["gold_price"].max() * 0.97, r["label"].split("\n")[0],
                 ha="center", va="top", fontsize=7, color=INK2, rotation=0)
    style_ax(ax1, title="Hình 3.X — Giá vàng COMEX (USD/troy oz) và 8 chế độ thị trường, 2003–2026",
             ylabel="Giá vàng (USD/oz)")

    # Subplot 2: log return
    ax2 = axes[1]
    r = np.log(df["gold_price"] / df["gold_price"].shift(1))
    ax2.fill_between(r.index, r, 0, where=(r >= 0), color="#3987e5", alpha=0.6, linewidth=0)
    ax2.fill_between(r.index, r, 0, where=(r < 0), color="#c0392b", alpha=0.6, linewidth=0)
    ax2.axhline(0, color=INK, linewidth=0.5)
    style_ax(ax2, ylabel="Log return ngày", xlabel="")
    ax2.set_ylim(-0.08, 0.08)

    # Đường phân chia eval_start
    for ax in axes:
        ax.axvline(pd.Timestamp("2009-01-01"), color="#e8a000", linewidth=1.5,
                   linestyle="--", alpha=0.8)
    axes[0].text(pd.Timestamp("2009-01-01"), df["gold_price"].min() * 1.05,
                 " ← Pretrain | Online →", fontsize=8, color="#e8a000", va="bottom")

    fig.tight_layout()
    savefig(fig, "F12_gold_price_regimes.png")

# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    print(f"Output directory: {OUTDIR}")
    print()

    steps = [
        ("F01 Feature distributions",     fig_feature_distribution),
        ("F02 Feature correlation",        fig_feature_correlation),
        ("F03 VIF",                        fig_vif),
        ("F04 Ablation feature",           fig_ablation_feature),
        ("F05 Concept ablation",           fig_concept_ablation),
        ("F06 Concept regimes heatmap",    fig_concept_regimes),
        ("F07 Explanation drift",          fig_explanation_drift),
        ("F08 RelMAE comparison",          fig_relmae_comparison),
        ("F09 RelMAE by regime",           fig_relmae_by_regime),
        ("F10 Cost frontier",              fig_cost_frontier),
        ("F11 Compare learners",           fig_compare_learners),
        ("F12 Gold price regimes",         fig_gold_price_regimes),
    ]
    for label, fn in steps:
        print(f"[{label}]")
        try:
            fn()
        except Exception as exc:
            print(f"  ERROR: {exc}")
    print(f"\nDone. {len(steps)} figures -> {OUTDIR}")

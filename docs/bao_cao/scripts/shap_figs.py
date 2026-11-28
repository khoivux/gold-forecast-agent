"""Vẽ lại 2 hình SHAP (thác nước + tỉ phần concept) từ một Explanation Object JSON.
Dùng: python shap_figs.py <duong_dan_json> <thu_muc_ra>
JSON cần các khóa: prediction.log_return, prediction.sigma20, top_attributions, all_concept_shares."""
import json, sys
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.family"] = "DejaVu Sans"
d = json.load(open(sys.argv[1], encoding="utf-8")); out = Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
pred = d["prediction"]["log_return"] / d["prediction"]["sigma20"]
top = d["top_attributions"]; base = pred - sum(t["attribution"] for t in top)
labels = ["Baseline"] + [t["feature"] for t in top] + ["Dự báo"]
fig, ax = plt.subplots(figsize=(12, 4.8)); cum = base
ax.bar(0, base, color="#9e9e9e")
for i, t in enumerate(top, 1):
    a = t["attribution"]; ax.bar(i, a, bottom=cum, color="#d9534f" if a > 0 else "#2b7bba"); cum += a
    ax.text(i, cum + (0.004 if a > 0 else -0.012), f"{a:+.4f}", ha="center", fontsize=8)
ax.bar(len(top) + 1, pred, color="#f0ad4e"); ax.text(len(top) + 1, pred + 0.004, f"{pred:+.4f}", ha="center", fontsize=8)
ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=9)
ax.axhline(0, color="black", lw=.6); ax.set_ylabel("Đóng góp (thang nhãn chuẩn hóa y/σ20)"); ax.grid(axis="y", alpha=.3)
fig.tight_layout(); fig.savefig(out / "shap_waterfall.png", dpi=200); plt.close()
sh = sorted(d["all_concept_shares"].items(), key=lambda x: x[1])
fig, ax = plt.subplots(figsize=(9, 5)); ax.barh([k for k, _ in sh], [v for _, v in sh], color="#4a7fb5")
for i, (_, v) in enumerate(sh): ax.text(v + .3, i, f"{v:.1f}%", va="center", fontsize=9)
ax.set_xlabel("Tỉ phần đóng góp (%)"); ax.grid(axis="x", alpha=.3); fig.tight_layout(); fig.savefig(out / "shap_concept_bar.png", dpi=200)
print("ok", out)

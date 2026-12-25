"""Hình chi phí cập nhật. Số liệu lấy từ khóa cost trong module-3/final/results/A/<model>/seed1/run_info.json.
Dùng: python costfig.py <thu_muc_ra>"""
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np
plt.rcParams["font.family"]="DejaVu Sans"
m=["SGD","PA","ARF","SGBR"]; p2=[0.902,0.934,0.694,4.077]; p3=[4.298,4.479,3.495,14.407]
mae2=[0.7761,0.7841,0.7818,0.8246]; mae3=[0.7775,0.7859,0.7842,0.8287]
fig,axs=plt.subplots(1,2,figsize=(12,4.3)); x=np.arange(4)
axs[0].bar(x-.18,p2,.36,label="P2 (4.039 lần cập nhật)",color="#4a7fb5"); axs[0].bar(x+.18,p3,.36,label="P3 (≈12.300 lần cập nhật)",color="#e67e22")
axs[0].set_xticks(x); axs[0].set_xticklabels(m); axs[0].set_ylabel("Thời gian học online 2009–2026 (giây)"); axs[0].legend(fontsize=9); axs[0].grid(axis="y",alpha=.3)
for i in range(4):
    axs[0].text(i-.18,p2[i]+.2,f"{p2[i]:.1f}",ha="center",fontsize=8); axs[0].text(i+.18,p3[i]+.2,f"{p3[i]:.1f}",ha="center",fontsize=8)
for i,n in enumerate(m):
    axs[1].scatter(p2[i],mae2[i],color="#4a7fb5",s=50); axs[1].scatter(p3[i],mae3[i],color="#e67e22",s=50)
    axs[1].annotate(n,(p2[i],mae2[i]),textcoords="offset points",xytext=(5,4),fontsize=8.5); axs[1].annotate(n,(p3[i],mae3[i]),textcoords="offset points",xytext=(5,4),fontsize=8.5)
axs[1].axhline(0.7758,ls="--",color="gray"); axs[1].text(9,0.7765,"Trung bình lịch sử (0,7758)",fontsize=8.5,color="gray")
axs[1].set_xlabel("Thời gian học (giây)"); axs[1].set_ylabel("MAE (%) – thiết kế A"); axs[1].grid(alpha=.3)
axs[1].scatter([],[],color="#4a7fb5",label="P2"); axs[1].scatter([],[],color="#e67e22",label="P3"); axs[1].legend(fontsize=9)
fig.tight_layout(); import sys,os; fig.savefig(os.path.join(sys.argv[1] if len(sys.argv)>1 else ".","chi_phi_cap_nhat.png"),dpi=200)

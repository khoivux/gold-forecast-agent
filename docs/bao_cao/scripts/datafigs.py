"""Vẽ 3 hình dữ liệu (giá vàng + chế độ, phân phối lợi suất, tương quan 21 đặc trưng) và in bảng thống kê,
MAE theo chế độ, tỉ lệ đồng thuận lý thuyết. Cần: pandas numpy scipy matplotlib pyyaml."""
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, pandas as pd, numpy as np, yaml
plt.rcParams["font.family"]="DejaVu Sans"
import sys, os
# Dùng: python datafigs.py <thu_muc_DATN> <thu_muc_ra>
S=os.path.join(sys.argv[1],"module-3","final")+os.sep; OUT=os.path.join(sys.argv[2],"")
os.makedirs(OUT,exist_ok=True)
g=pd.read_csv(S+"data/snapshot_2026-11-06/gold_daily.csv",parse_dates=["timestamp"])
f=pd.read_csv(S+"data/snapshot_2026-11-06/features_daily.csv",parse_dates=["timestamp"])
reg=[("2009-01-01","2011-08-31","1"),("2011-09-01","2015-12-31","2"),("2016-01-01","2018-12-31","3"),("2019-01-01","2020-02-29","4"),("2020-03-01","2020-04-30","5"),("2020-05-01","2021-12-31","6"),("2022-01-01","2023-12-31","7"),("2024-01-01","2026-11-06","8")]
fig,ax=plt.subplots(figsize=(12,4.6))
ax.axvspan(pd.Timestamp("2003-01-01"),pd.Timestamp("2008-12-31"),color="#dddddd",alpha=.6,label="Pretrain 2003–2008")
cols=["#e8f1fb","#fdf3e3"]
for i,(a,b,n) in enumerate(reg):
    ax.axvspan(pd.Timestamp(a),pd.Timestamp(b),color=cols[i%2],alpha=.9)
    ax.text(pd.Timestamp(a)+(pd.Timestamp(b)-pd.Timestamp(a))/2,g.gold_price.max()*1.02,n,ha="center",fontsize=9)
ax.plot(g.timestamp,g.gold_price,color="#b8860b",lw=1.2)
ax.set_ylabel("USD/troy ounce"); ax.set_xlim(g.timestamp.min(),g.timestamp.max()); ax.grid(alpha=.3)
ax.legend(loc="upper left",fontsize=9); ax.set_ylim(0,g.gold_price.max()*1.08)
fig.tight_layout(); fig.savefig(OUT+"gia_vang_che_do.png",dpi=200); plt.close()
# return distribution + vol
r=f.target_return.dropna()
fig,axs=plt.subplots(1,2,figsize=(12,4.2))
axs[0].hist(r*100,bins=120,density=True,color="#4a7fb5",alpha=.75,label="Lợi suất log thực tế")
x=np.linspace(-6,6,400); s=r.std()*100; m=r.mean()*100
axs[0].plot(x,np.exp(-(x-m)**2/(2*s*s))/(s*np.sqrt(2*np.pi)),color="#c0392b",label="Phân phối chuẩn cùng μ, σ")
axs[0].set_xlim(-5,5); axs[0].set_xlabel("Lợi suất ngày (%)"); axs[0].legend(fontsize=8.5); axs[0].grid(alpha=.3)
axs[1].plot(f.timestamp,f.vol_20*100,color="#2e7d32",lw=.9); axs[1].set_ylabel("σ20 (%/ngày)"); axs[1].grid(alpha=.3)
axs[1].set_title("Độ lệch chuẩn 20 phiên của lợi suất",fontsize=10); axs[0].set_title("Phân phối lợi suất log ngày",fontsize=10)
fig.tight_layout(); fig.savefig(OUT+"phan_phoi_loi_suat.png",dpi=200); plt.close()
from scipy import stats
print("N",len(r),"mean%",r.mean()*100,"std%",r.std()*100,"skew",stats.skew(r),"kurt",stats.kurtosis(r),"min",r.min()*100,"max",r.max()*100)
# correlation 21
feats=[c for c in f.columns if c not in ("timestamp","target_return")]
cm=f[feats].corr()
fig,ax=plt.subplots(figsize=(10,8.6))
im=ax.imshow(cm,cmap="RdBu_r",vmin=-1,vmax=1)
ax.set_xticks(range(len(feats))); ax.set_xticklabels(feats,rotation=60,ha="right",fontsize=8)
ax.set_yticks(range(len(feats))); ax.set_yticklabels(feats,fontsize=8)
for i in range(len(feats)):
    for j in range(len(feats)):
        v=cm.iloc[i,j]; ax.text(j,i,f"{v:.2f}",ha="center",va="center",fontsize=5.5,color="white" if abs(v)>.6 else "black")
fig.colorbar(im,fraction=.04); fig.tight_layout(); fig.savefig(OUT+"tuong_quan_21_dac_trung.png",dpi=200); plt.close()
up=cm.where(np.triu(np.ones(cm.shape),1).astype(bool)).stack().abs().sort_values(ascending=False)
print(up.head(5))
print("corr with target top:", f[feats].corrwith(f.target_return).abs().sort_values(ascending=False).head(5).round(3).to_dict())
print("rows",len(f),f.timestamp.min(),f.timestamp.max(),"missing",f[feats].isna().sum().sum())
# per-regime MAE SGD
p=pd.read_csv(S+"results/A/sgd/seed1/predictions.csv",parse_dates=["timestamp"])
p=p[~p.exam]
rows=[]
for k,gp in p.groupby("regime"):
    rows.append([k,len(gp)]+[ (gp[c]-gp.y).abs().mean()*100 for c in ("p1","p2","p3")])
print(pd.DataFrame(rows,columns=["regime","n","P1","P2","P3"]).round(4).to_string())
# theory agreement
w=pd.read_csv(S+"results/A/sgd/seed1/weights_p3.csv")
cfg=yaml.safe_load(open(S+"config/concepts.yaml"))["concepts"]
out=[]
for c,v in cfg.items():
    for fe,t in v["evidence_templates"].items():
        es=t.get("expected_sign",0)
        if es: out.append([c,fe,es,(np.sign(w[fe])==es).mean()*100, w[fe].iloc[0], w[fe].iloc[-1]])
print(pd.DataFrame(out,columns=["concept","feat","sign","agree%","w_start","w_end"]).round(4).to_string())

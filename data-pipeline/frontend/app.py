"""Streamlit Dashboard. Chạy từ data-pipeline: streamlit run frontend/app.py"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
import streamlit as st  # noqa: E402

from agent import tools  # noqa: E402
from agent.graph import ask  # noqa: E402
from data_agent import config  # noqa: E402

st.set_page_config(page_title="Gold AI Agent", page_icon="🪙", layout="wide")
st.markdown("""<style>
.stApp {background: linear-gradient(135deg,#0f1115 0%,#1a1d24 100%); color:#e8e6e3;}
h1 {background: linear-gradient(90deg,#f5c542,#e0a526); -webkit-background-clip:text; color:transparent;}
[data-testid="stMetric"] {background:rgba(255,255,255,0.04); border:1px solid rgba(245,197,66,.25);
  border-radius:14px; padding:12px;}
</style>""", unsafe_allow_html=True)

st.title("🪙 Gold AI Agent – Dự báo & Giải thích Giá Vàng")

if not config.FEATURE_STORE_PATH.exists():
    st.warning("Chưa có Feature Store. Chạy: `python -m scripts.backfill`")
    st.stop()

df = pd.read_parquet(config.FEATURE_STORE_PATH)
snap = tools.get_latest_market_data()

c = st.columns(4)
c[0].metric("Vàng (USD/oz)", f"{snap.get('gold_price', 0):,.1f}", f"{(snap.get('ret_1') or 0):+.2%}")
c[1].metric("DXY 1 tuần", f"{(snap.get('dxy_ret_5') or 0):+.2%}")
c[2].metric("Lãi suất thực 1 tuần", f"{(snap.get('real_yield_diff_5') or 0):+.2f} điểm %")
c[3].metric("GPR / mức nền", f"{(snap.get('gpr_ratio_30') or 0):.2f}×")

left, right = st.columns([3, 2])
with left:
    tail = df.tail(250)
    fig = go.Figure(go.Scatter(x=tail["date"], y=tail["gold_price"], line=dict(color="#f5c542", width=2), name="Gold"))
    fig.update_layout(template="plotly_dark", height=380, margin=dict(l=10, r=10, t=30, b=10), title="Giá vàng 250 phiên")
    st.plotly_chart(fig, use_container_width=True)
    exp = tools.get_xai_explanation()
    st.subheader("🧭 Market Concepts")
    for ctx in exp["contexts"]:
        st.progress(min(abs(ctx["score"]) * 200, 1.0), text=f"{ctx['name']} – {ctx['strength']}")

with right:
    st.subheader("💬 Hỏi AI Agent")
    if "chat" not in st.session_state:
        st.session_state.chat = []
    for role, msg in st.session_state.chat:
        st.chat_message(role).markdown(msg)
    if q := st.chat_input("Ví dụ: Tại sao dự đoán vàng tăng?"):
        st.session_state.chat += [("user", q), ("assistant", ask(q))]
        st.rerun()

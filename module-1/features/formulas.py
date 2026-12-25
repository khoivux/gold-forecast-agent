"""Công thức 21 feature, CHÉP NGUYÊN từ `module-3/final/features/build_features.py` (bộ chốt 09/11/2026; file đó đã xoá khỏi module-3 ngày 2026-12-06, bản gốc xem trong lịch sử git).

KHÔNG sửa công thức ở đây: M3 đã đóng băng bộ feature. `tests/test_features.py` đối chiếu với snapshot của M3.

Đầu vào là bảng mức thô của `data_agent.cleaner` (các chuỗi ngoài giá vàng ĐÃ lùi theo độ trễ công bố), nên ở dòng t
mọi công thức chỉ dùng các dòng <= t. Danh sách và thứ tự feature lấy từ `config/concepts.yaml`.
"""
from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd
import yaml

from data_agent import config

TARGET = "target_return"

# Tham số dùng trong công thức (khớp với bảng ở mục 3 của note).
VOL_WINDOW = 20         # vol_20
GPR_BASE_WINDOW = 30    # mức nền GPR: trung bình 30 phiên TRƯỚC phiên đang xét
GLD_LAUNCH_SESSIONS = 60  # ~60 phiên đầu của GLD là bơm vốn ban đầu, không phải dòng tiền
CFTC_CHANGE_SESSIONS = 20  # ~4 báo cáo tuần

FORMULAS: dict[str, Callable[[pd.DataFrame], pd.Series]] = {}


def feature(name: str):
    """Đăng ký một hàm công thức dưới tên ``name`` (tên phải trùng với concepts.yaml)."""
    def register(fn: Callable[[pd.DataFrame], pd.Series]):
        FORMULAS[name] = fn
        return fn
    return register


# ------------------------------------------------------------------ hàm phụ trợ
def _log_ret(price: pd.Series, n: int) -> pd.Series:
    """Log return n phiên: ln(x_t / x_{t−n})."""
    return np.log(price / price.shift(n))


def _gold_r(d: pd.DataFrame) -> pd.Series:
    """Log return 1 phiên của vàng: r_t = ln(P_t / P_{t−1})."""
    return _log_ret(d["gold_price"], 1)


def _vs_baseline(x: pd.Series, window: int = GPR_BASE_WINDOW) -> pd.Series:
    """x_t chia cho trung bình ``window`` phiên trước đó (không gồm t): 1 = bình thường,
    2 = gấp đôi mức nền. Không gồm t để một cú sốc không tự kéo mức nền của chính nó."""
    return x / x.rolling(window).mean().shift(1)


# ------------------------------------------------------------- Market Momentum
@feature("ret_1")
def ret_1(d):
    """Lợi suất vàng phiên gần nhất."""
    return _gold_r(d)


@feature("mom_2")
def mom_2(d):
    """Đà 2 phiên: r_t + r_{t−1}."""
    return _log_ret(d["gold_price"], 2)


@feature("mom_5")
def mom_5(d):
    """Đà 1 tuần: r_t + … + r_{t−4}."""
    return _log_ret(d["gold_price"], 5)


@feature("vol_20")
def vol_20(d):
    """Độ lệch chuẩn (ddof = 1, như module-3) của 20 lợi suất gần nhất."""
    return _gold_r(d).rolling(VOL_WINDOW).std(ddof=1)


# ------------------------------------------------------------- Precious Metals
@feature("silver_ret_5")
def silver_ret_5(d):
    """Log return 5 phiên của bạc (cột silver đã lùi 1 ngày)."""
    return _log_ret(d["silver"], 5)


@feature("gold_silver_ratio_chg_5")
def gold_silver_ratio_chg_5(d):
    """Thay đổi 5 phiên của ln(vàng / bạc). Dùng giá vàng phiên TRƯỚC (t − 1) để cùng
    thời điểm với giá bạc đã lùi 1 ngày; dùng giá vàng t thì tỉ số lệch một ngày."""
    ratio = np.log(d["gold_price"].shift(1) / d["silver"])
    return ratio - ratio.shift(5)


# --------------------------------------------------------- Real Yield Pressure
@feature("real_yield_diff_1")
def real_yield_diff_1(d):
    """Thay đổi lợi suất thực 10Y trong 1 phiên (điểm %)."""
    return d["real_yield"].diff(1)


@feature("real_yield_diff_5")
def real_yield_diff_5(d):
    """Thay đổi lợi suất thực 10Y trong 5 phiên (điểm %)."""
    return d["real_yield"].diff(5)


# ------------------------------------------------------------- Monetary Policy
@feature("y2_diff_5")
def y2_diff_5(d):
    """Thay đổi lợi suất 2 năm trong 5 phiên (điểm %)."""
    return d["nominal_2y"].diff(5)


@feature("fed_expect_spread")
def fed_expect_spread(d):
    """Lợi suất 2 năm − EFFR: dương = thị trường chờ Fed tăng lãi suất, âm = chờ cắt."""
    return d["nominal_2y"] - d["effr"]


@feature("fed_expect_spread_diff_5")
def fed_expect_spread_diff_5(d):
    """Thay đổi 5 phiên của ``fed_expect_spread``."""
    return fed_expect_spread(d).diff(5)


# ---------------------------------------------------------------- USD Strength
@feature("dxy_ret_1")
def dxy_ret_1(d):
    """Log return 1 phiên của DXY."""
    return _log_ret(d["dxy"], 1)


@feature("dxy_ret_5")
def dxy_ret_5(d):
    """Log return 5 phiên của DXY."""
    return _log_ret(d["dxy"], 5)


# ---------------------------------------------------------- Inflation Pressure
@feature("breakeven_diff_5")
def breakeven_diff_5(d):
    """Thay đổi 5 phiên của lạm phát kỳ vọng 10Y (điểm %)."""
    return d["breakeven"].diff(5)


@feature("oil_ret_5")
def oil_ret_5(d):
    """Log return 5 phiên của dầu WTI; = 0 khi một trong hai đầu có giá ≤ 0 (log không
    xác định — xảy ra quanh phiên dầu âm 20/04/2020)."""
    oil = d["oil"]
    bad = (oil <= 0) | (oil.shift(5) <= 0)
    out = np.log(oil.where(~bad) / oil.shift(5).where(~bad))
    out[bad] = 0.0
    return out


# -------------------------------------------------------------- Risk Sentiment
@feature("sp500_ret_5")
def sp500_ret_5(d):
    """Log return 5 phiên của S&P 500."""
    return _log_ret(d["sp500"], 5)


# ----------------------------------------------------------- Geopolitical Risk
@feature("gpr_ratio_30")
def gpr_ratio_30(d):
    """GPR so với trung bình 30 phiên trước (1 = bình thường). Phiên thứ Hai đã là max
    của thứ Sáu–Chủ nhật từ bước build_processed. GPR = 0 thì tỉ số = 0, không lỗi."""
    return _vs_baseline(d["gpr"])


@feature("gpr_threat_minus_act")
def gpr_threat_minus_act(d):
    """(đe doạ / mức nền của đe doạ) − (hành động / mức nền của hành động). Chuẩn hoá
    từng thành phần theo mức nền riêng để hai thang đo so được với nhau; dương = căng
    thẳng đang leo thang hơn là đã thành sự kiện."""
    return _vs_baseline(d["gpr_threat"]) - _vs_baseline(d["gpr_act"])


# ----------------------------------------------------------- Investment Demand
@feature("gld_flow_5")
def gld_flow_5(d):
    """Log thay đổi 5 phiên của số tấn vàng GLD nắm giữ (dòng tiền ETF). = 0 trước khi
    quỹ có dữ liệu và trong ``GLD_LAUNCH_SESSIONS`` phiên đầu (giai đoạn bơm vốn)."""
    tonnes = d["gld_tonnes"]
    flow = _log_ret(tonnes, 5)
    seen = tonnes.notna().cumsum()
    return flow.where(seen > GLD_LAUNCH_SESSIONS, 0.0)


# ---------------------------------------------------- Speculative Positioning
@feature("cftc_net")
def cftc_net(d):
    """Vị thế ròng của đầu cơ / open interest, báo cáo gần nhất đã công bố."""
    return d["cftc_net"]


@feature("cftc_net_chg_4w")
def cftc_net_chg_4w(d):
    """Thay đổi của ``cftc_net`` so với 20 phiên trước (≈ 4 báo cáo tuần)."""
    return d["cftc_net"].diff(CFTC_CHANGE_SESSIONS)


# ------------------------------------------------------------------- dựng bảng
def load_concepts() -> dict:
    return yaml.safe_load(config.CONCEPTS_FILE.read_text(encoding="utf-8"))["concepts"]


def feature_names(concepts: dict | None = None) -> list[str]:
    """Feature theo đúng thứ tự trong concepts.yaml; YAML và công thức phải khớp một-một."""
    concepts = concepts or load_concepts()
    names = [f for c in concepts.values() for f in c["features"]]
    duplicated = sorted({n for n in names if names.count(n) > 1})
    missing = [n for n in names if n not in FORMULAS]
    unmapped = [n for n in FORMULAS if n not in names]
    if duplicated or missing or unmapped:
        raise ValueError(f"concepts.yaml và công thức không khớp: lặp {duplicated}, "
                         f"thiếu công thức {missing}, chưa map concept {unmapped}")
    return names


def compute(panel: pd.DataFrame) -> pd.DataFrame:
    """21 feature + `target_return` trên toàn bộ bảng (chưa bỏ dòng khởi động)."""
    out = pd.DataFrame({name: FORMULAS[name](panel) for name in feature_names()}, index=panel.index)
    # Nhãn: log return phiên KẾ TIẾP. Cột duy nhất nhìn về tương lai, chỉ để học/chấm điểm.
    out[TARGET] = np.log(panel["gold_price"].shift(-1) / panel["gold_price"])
    return out

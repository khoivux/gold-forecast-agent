"""Tính 21 feature của ``feature_shortlist.md`` (mục 3) → ``final/data/processed/features_daily.csv``.

Đầu vào: ``final/data/processed/gold_daily.csv`` (mức thô đã căn lịch, các chuỗi ngoài
giá vàng ĐÃ lùi theo độ trễ công bố). Vì vậy ở dòng ``t``:

- ``gold_price`` là giá chốt của chính phiên t (biết ngay sau 13:30 ET),
- mọi cột khác là giá trị của ngày t − 1 (CFTC: báo cáo đã công bố, trễ 7 ngày).

Mọi feature ở dòng t **chỉ dùng các dòng ≤ t** (rolling / shift về quá khứ), nên dùng
được để dự báo ``target_return`` = ln(P_{t+1} / P_t). Test
``final/tests/test_features.py`` kiểm tra điều này bằng cách cắt dữ liệu ở nhiều mốc.

Danh sách và thứ tự feature lấy từ ``final/config/concepts.yaml`` (không hardcode);
file này chỉ chứa CÔNG THỨC. Feature có trong YAML mà chưa có công thức (hoặc ngược
lại) → báo lỗi.

Chạy từ thư mục ``module-3/`` (sau ``build_processed``; ``update_daily`` tự gọi)::

    python -m final.features.build_features
"""

from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd
import yaml

from final.data_pipeline.download_raw import FINAL, load_config

CONCEPTS_FILE = FINAL / "config" / "concepts.yaml"
OUTPUT_FILE = FINAL / "data" / "processed" / "features_daily.csv"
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
    """Đọc ``final/config/concepts.yaml``."""
    return yaml.safe_load(CONCEPTS_FILE.read_text(encoding="utf-8"))["concepts"]


def feature_names(concepts: dict | None = None) -> list[str]:
    """Danh sách feature theo đúng thứ tự trong concepts.yaml. Kiểm tra mỗi tên đều có
    công thức, mọi công thức đều được map vào concept, và không tên nào lặp lại."""
    concepts = concepts or load_concepts()
    names = [f for c in concepts.values() for f in c["features"]]
    duplicated = sorted({n for n in names if names.count(n) > 1})
    missing = [n for n in names if n not in FORMULAS]
    unmapped = [n for n in FORMULAS if n not in names]
    if duplicated or missing or unmapped:
        raise ValueError(f"concepts.yaml và công thức không khớp: lặp {duplicated}, "
                         f"thiếu công thức {missing}, chưa map concept {unmapped}")
    return names


def compute(processed: pd.DataFrame) -> pd.DataFrame:
    """Tính mọi feature + ``target_return`` trên toàn bộ bảng (chưa bỏ dòng khởi động).

    Tách khỏi ``build`` để test cắt dữ liệu gọi lại được trên một phần bảng.
    """
    out = pd.DataFrame({name: FORMULAS[name](processed) for name in feature_names()},
                       index=processed.index)
    # Nhãn: log return phiên KẾ TIẾP. Cột duy nhất nhìn về tương lai, chỉ để học/chấm điểm.
    out[TARGET] = np.log(processed["gold_price"].shift(-1) / processed["gold_price"])
    return out


def build(processed: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Tính feature, bỏ các dòng đầu chưa đủ cửa sổ (warm-up). Trả về (bảng, báo cáo).

    Sau warm-up không được còn ô trống nào, trừ ``target_return`` của phiên cuối
    (chưa có phiên kế tiếp) — giữ dòng đó vì nó là đầu vào cho dự báo mới nhất.
    """
    frame = compute(processed)
    names = [c for c in frame.columns if c != TARGET]
    first = frame[names].dropna().index[0]
    warmup = int((frame.index < first).sum())
    frame = frame[frame.index >= first]
    gaps = frame[names].isna().sum()
    if gaps.any():
        raise ValueError(f"feature còn ô trống sau warm-up:\n{gaps[gaps > 0]}")
    if frame[TARGET].iloc[:-1].isna().any():
        raise ValueError("target_return trống ở giữa bảng")
    report = [
        f"  {len(names)} features + {TARGET}, {len(frame)} rows, "
        f"{frame.index[0].date()} -> {frame.index[-1].date()}",
        f"  warm-up dropped: {warmup} sessions (longest window: GPR baseline "
        f"{GPR_BASE_WINDOW} + 1)",
        f"  last row {frame.index[-1].date()}: {TARGET} empty (next session not settled yet)",
    ]
    return frame, report


def main() -> None:
    """Điểm chạy dòng lệnh: đọc gold_daily.csv, tính feature, ghi features_daily.csv."""
    config = load_config()
    processed = pd.read_csv(FINAL / config["data"]["processed_file"],
                            parse_dates=["timestamp"], index_col="timestamp")
    frame, report = build(processed)
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(OUTPUT_FILE, float_format="%.10g")
    print("\n".join(report))
    print(f"\nSaved -> {OUTPUT_FILE.relative_to(FINAL.parent)}")


if __name__ == "__main__":
    main()

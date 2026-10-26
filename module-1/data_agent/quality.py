"""Data Quality Gate: completeness, range sanity, freshness."""
from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from data_agent import config


@dataclass
class QualityReport:
    passed: bool = True
    issues: list[str] = field(default_factory=list)
    stats: dict = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)

    def fail(self, msg: str) -> None:
        self.passed = False
        self.issues.append(msg)


class QualityGateError(RuntimeError):
    """Dữ liệu không đạt Quality Gate => không được publish Feature Store."""


# Cột bắt buộc phải có giá trị ở phiên mới nhất (nếu thiếu = nguồn đã ngừng/trễ).
LATEST_ROW_REQUIRED = ("gold_close", "dxy_return_24h", "vix_change_24h", "tips_real_yield",
                       "us10y_yield_change_24h", "geopolitical_risk_score")
MAX_FEATURE_NULL_RATIO = 0.10   # sau warm-up
RECENT_ROWS_FOR_NULL_CHECK = 1000
MAX_ABS_DAILY_RETURN = 0.20     # |return 24h| vàng > 20% => nghi roll-gap/lỗi feed


def check_features(df: pd.DataFrame) -> QualityReport:
    """Kiểm tra ma trận feature trước khi publish (index = date)."""
    rep = QualityReport()
    if df.empty:
        rep.fail("Feature matrix rỗng")
        return rep
    if not df.index.is_monotonic_increasing or df.index.has_duplicates:
        rep.fail("Index ngày không tăng dần hoặc trùng ngày")
    num = df.select_dtypes("number")
    if num.isin([float("inf"), float("-inf")]).any().any():
        rep.fail("Có giá trị inf trong feature")
    feat_cols = [c for c in num.columns
                 if c not in ("target_return_next_24h", "gold_close") and (c == "vix_level" or not c.endswith("_level"))]
    # Chỉ xét ~4 năm gần nhất: nguồn mới (GVZ từ 2008, DTWEXBGS từ 2006) bắt đầu muộn là bình thường.
    null_ratio = num[feat_cols].tail(RECENT_ROWS_FOR_NULL_CHECK).isna().mean()
    for col, r in null_ratio[null_ratio > MAX_FEATURE_NULL_RATIO].items():
        rep.fail(f"{col}: thiếu {r:.1%} > {MAX_FEATURE_NULL_RATIO:.0%}")
    last = df.iloc[-1]
    for col in LATEST_ROW_REQUIRED:
        if col in df and pd.isna(last[col]):
            rep.fail(f"{col}: thiếu ở phiên mới nhất {df.index[-1].date()} (nguồn trễ/ngừng cập nhật?)")
    if "gold_return_24h" in df:
        jumps = df["gold_return_24h"].abs()
        n = int((jumps > MAX_ABS_DAILY_RETURN).sum())
        if n:
            rep.fail(f"gold_return_24h: {n} phiên |return| > {MAX_ABS_DAILY_RETURN:.0%} (nghi roll-gap)")
    rep.stats = {"rows": len(df), "end": str(df.index.max().date())}
    return rep


GOLD_GLD_MAX_DIVERGENCE = 0.03  # |ret(GC=F) - ret(GLD)| > 3% => nghi roll-gap / lỗi feed (GLD không roll)


def cross_check_gold(panel: pd.DataFrame, rep: QualityReport | None = None) -> QualityReport:
    """Đối chiếu lợi suất GC=F với ETF GLD. Chỉ cảnh báo (warnings) vì GLD lệch phiên nhỏ là bình thường."""
    rep = rep or QualityReport()
    if not {"gold_close", "gld_close"} <= set(panel.columns):
        return rep
    both = panel[["gold_close", "gld_close"]].dropna()
    div = (both["gold_close"].pct_change() - both["gld_close"].pct_change()).abs()
    bad = div[div > GOLD_GLD_MAX_DIVERGENCE]
    rep.stats["gold_vs_gld_divergent_days"] = int(len(bad))
    if len(bad):
        rep.warnings.append(f"GC=F lệch GLD >{GOLD_GLD_MAX_DIVERGENCE:.0%} ở {len(bad)} phiên "
                            f"(gần nhất {bad.index[-1].date()}) - kiểm tra roll-gap")
    return rep


def check_panel(df: pd.DataFrame, max_gold_missing: float = 0.005) -> QualityReport:
    rep = QualityReport()
    if df.empty:
        rep.fail("Panel rỗng")
        return rep
    rep.stats = {"rows": len(df), "start": str(df.index.min().date()), "end": str(df.index.max().date()),
                 "null_ratio": df.isna().mean().round(4).to_dict()}
    gold_missing = df["gold_close"].isna().mean()
    if gold_missing > max_gold_missing:
        rep.fail(f"gold_close thiếu {gold_missing:.2%} > {max_gold_missing:.2%}")
    for col, (lo, hi) in config.RANGE_CHECKS.items():
        if col in df:
            bad = df[col].dropna()
            bad = bad[(bad < lo) | (bad > hi)]
            if len(bad):
                rep.fail(f"{col}: {len(bad)} giá trị ngoài [{lo}, {hi}]")
    staleness = (pd.Timestamp.utcnow().tz_localize(None) - df.index.max()).days
    rep.stats["staleness_days"] = staleness
    if staleness > 5:
        rep.fail(f"Dữ liệu cũ {staleness} ngày")
    return cross_check_gold(df, rep)

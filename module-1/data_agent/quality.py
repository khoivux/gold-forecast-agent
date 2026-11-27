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


MAX_ABS_DAILY_RETURN = 0.20     # |log return 1 phiên| vàng > 0.20 => nghi roll-gap/lỗi feed
NON_FEATURE_COLUMNS = ("timestamp", "gold_price", "target_return")


def check_features(df: pd.DataFrame) -> QualityReport:
    """Kiểm tra ma trận feature trước khi publish (index = date, đã bỏ warm-up).

    M3 yêu cầu không có ô trống: mọi feature phải đủ ở mọi dòng.
    """
    rep = QualityReport()
    if df.empty:
        rep.fail("Feature matrix rỗng")
        return rep
    if not df.index.is_monotonic_increasing or df.index.has_duplicates:
        rep.fail("Index ngày không tăng dần hoặc trùng ngày")
    feats = df[[c for c in df.columns if c not in NON_FEATURE_COLUMNS]]
    if feats.isin([float("inf"), float("-inf")]).any().any():
        rep.fail("Có giá trị inf trong feature")
    nulls = feats.isna().sum()
    for col, n in nulls[nulls > 0].items():
        rep.fail(f"{col}: thiếu {int(n)} phiên (gần nhất {feats.index[feats[col].isna()][-1].date()})")
    if "vol_20" in feats and (feats["vol_20"] <= 0).any():
        rep.fail("vol_20 <= 0: M3 dùng làm mẫu số của nhãn")
    if "ret_1" in feats:
        n = int((feats["ret_1"].abs() > MAX_ABS_DAILY_RETURN).sum())
        if n:
            rep.fail(f"ret_1: {n} phiên |log return| > {MAX_ABS_DAILY_RETURN} (nghi roll-gap)")
    rep.stats = {"rows": len(df), "end": str(df.index.max().date())}
    return rep


def check_staleness(raw: dict[str, pd.Series], last_session: pd.Timestamp,
                    rep: QualityReport | None = None) -> QualityReport:
    """Căn chỉnh dùng ffill không giới hạn (như M3), nên nguồn ngừng cập nhật phải bị chặn ở đây."""
    rep = rep or QualityReport()
    for name, series in raw.items():
        limit = config.SOURCE_MAX_STALE_DAYS.get(name, config.DEFAULT_MAX_STALE_DAYS)
        if series.empty:
            rep.fail(f"{name}: chưa có dữ liệu")
            continue
        age = (last_session - series.index[-1]).days
        if age > limit:
            rep.fail(f"{name}: quan sát cuối {series.index[-1].date()} cũ {age} ngày so với phiên "
                     f"{last_session.date()} (> {limit})")
    return rep


GOLD_GLD_MAX_DIVERGENCE = 0.03  # |ret(GC=F) - ret(GLD)| > 3% => nghi roll-gap / lỗi feed (GLD không roll)


def cross_check_gold(gold: pd.Series, gld: pd.Series, rep: QualityReport | None = None) -> QualityReport:
    """Đối chiếu lợi suất GC=F với ETF GLD. Chỉ cảnh báo (warnings) vì GLD lệch phiên nhỏ là bình thường."""
    rep = rep or QualityReport()
    both = pd.concat({"gold": gold, "gld": gld.reindex(gold.index)}, axis=1).dropna()
    if both.empty:
        return rep
    div = (both["gold"].pct_change() - both["gld"].pct_change()).abs()
    bad = div[div > GOLD_GLD_MAX_DIVERGENCE]
    rep.stats["gold_vs_gld_divergent_days"] = int(len(bad))
    if len(bad):
        rep.warnings.append(f"GC=F lệch GLD >{GOLD_GLD_MAX_DIVERGENCE:.0%} ở {len(bad)} phiên "
                            f"(gần nhất {bad.index[-1].date()}) - kiểm tra roll-gap")
    return rep


def check_panel(df: pd.DataFrame) -> QualityReport:
    """Báo cáo sau khi nạp: miền giá trị và độ tươi của bảng mức thô."""
    rep = QualityReport()
    if df.empty:
        rep.fail("Panel rỗng")
        return rep
    rep.stats = {"rows": len(df), "start": str(df.index.min().date()), "end": str(df.index.max().date()),
                 "null_ratio": df.isna().mean().round(4).to_dict()}
    for col, (lo, hi) in config.RANGE_CHECKS.items():
        if col in df:
            bad = df[col].dropna()
            bad = bad[(bad < lo) | (bad > hi)]
            if len(bad):
                rep.fail(f"{col}: {len(bad)} giá trị ngoài [{lo}, {hi}]")
    staleness = (pd.Timestamp.now(tz="UTC").tz_localize(None) - df.index.max()).days
    rep.stats["staleness_days"] = staleness
    if staleness > 5:
        rep.fail(f"Dữ liệu cũ {staleness} ngày")
    return rep

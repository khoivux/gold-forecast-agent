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

    def fail(self, msg: str) -> None:
        self.passed = False
        self.issues.append(msg)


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
    return rep

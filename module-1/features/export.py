"""Bàn giao cho Module 3: `features_daily.csv` + `gold_daily.csv` đúng định dạng `module-3/final/data/processed/`.

- `features_daily.csv`: index `timestamp` (ngày phiên), 21 feature theo thứ tự concepts.yaml, `target_return`
  (dòng cuối trống: phiên kế tiếp chưa chốt — M3 dùng làm đầu vào dự báo).
- `gold_daily.csv`: index `timestamp`, 14 cột mức thô đã căn lịch.
"""
from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

from data_agent import config
from features import formulas

logger = logging.getLogger(__name__)


def export_for_m3(feats: pd.DataFrame, panel: pd.DataFrame, out_dir: Path | None = None) -> dict[str, Path]:
    out_dir = Path(out_dir or config.M3_EXPORT_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)
    columns = [*formulas.feature_names(), formulas.TARGET]
    features = feats[columns].rename_axis("timestamp")
    paths = {"features": out_dir / "features_daily.csv", "gold": out_dir / "gold_daily.csv"}
    features.to_csv(paths["features"], float_format="%.10g")
    panel.rename_axis("timestamp").to_csv(paths["gold"])
    logger.info("Xuất cho M3: %d phiên → %s", len(features), out_dir)
    return paths

"""Lớp export cho Member 2 theo quy ước chung (AGENTS.md): timestamp / gold_price / target_return.

Nội bộ M1 giữ tên `timestamp_utc`/`gold_close`/`target_return_next_24h`; chỉ đổi tên ở bản export.
"""
from __future__ import annotations

import pandas as pd

from data_agent import config
from features.builder import model_feature_columns

RENAME = {"timestamp_utc": "timestamp", "gold_close": "gold_price", "target_return_next_24h": "target_return"}


def export_for_m2(feats: pd.DataFrame, include_evidence: bool = True) -> pd.DataFrame:
    """Cột: timestamp, gold_price, target_return, <model features> [, <cột *_level evidence>]."""
    df = feats.reset_index() if "date" not in feats.columns else feats.copy()
    model = model_feature_columns(df.columns)
    evidence = [c for c in df.columns if c.endswith("_level") and c not in model] if include_evidence else []
    cols = ["date", "timestamp_utc", "gold_close", "target_return_next_24h", *model, *evidence]
    return df[cols].rename(columns=RENAME)


def write_export(path=None) -> str:
    feats = pd.read_parquet(config.FEATURE_STORE_PATH)
    out = export_for_m2(feats)
    path = path or config.PROCESSED_DIR / "features_for_m2.parquet"
    out.to_parquet(path, index=False)
    return str(path)

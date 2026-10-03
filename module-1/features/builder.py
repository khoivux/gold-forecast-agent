"""Point-in-Time Feature Store Builder → data/processed/features_point_in_time.parquet."""
from __future__ import annotations

import logging

import pandas as pd

from data_agent import config
from data_agent.cleaner import build_clean_panel
from features.gold_features import build_gold_features, build_market_features
from features.macro_features import build_macro_features
from features.sentiment_features import build_sentiment_features

logger = logging.getLogger(__name__)

# Mốc chốt phiên Mỹ 17:00 New York -> lưu UTC
SESSION_CLOSE_LOCAL = "17:00"


def build_feature_matrix(panel: pd.DataFrame | None = None) -> pd.DataFrame:
    panel = build_clean_panel() if panel is None else panel
    if panel.empty:
        raise RuntimeError("Chưa có dữ liệu raw – hãy chạy scripts/backfill.py trước")
    feats = pd.concat([
        build_gold_features(panel),
        build_market_features(panel),
        build_macro_features(panel),
        build_sentiment_features(panel),
    ], axis=1)
    # Target (chỉ để M2 huấn luyện): lợi suất phiên kế tiếp. Dòng cuối = NaN (chưa đáo hạn).
    feats["target_return_next_24h"] = panel["gold_close"].shift(-1) / panel["gold_close"] - 1
    feats["gold_close"] = panel["gold_close"]

    ts_local = pd.to_datetime(feats.index.strftime("%Y-%m-%d") + " " + SESSION_CLOSE_LOCAL)
    feats.insert(0, "timestamp_utc", ts_local.tz_localize(config.SESSION_TZ).tz_convert("UTC"))
    feats = feats.iloc[30:]  # bỏ giai đoạn warm-up của rolling
    feats.index.name = "date"
    return feats


def write_feature_store(feats: pd.DataFrame) -> str:
    out = feats.reset_index()
    out.to_parquet(config.FEATURE_STORE_PATH, index=False)
    logger.info("Feature Store: %d dòng × %d cột → %s", *out.shape, config.FEATURE_STORE_PATH)
    return str(config.FEATURE_STORE_PATH)


def rebuild_feature_store() -> pd.DataFrame:
    feats = build_feature_matrix()
    write_feature_store(feats)
    return feats

"""Point-in-Time Feature Store Builder → data/processed/features_point_in_time.parquet."""
from __future__ import annotations

import logging

import pandas as pd

from data_agent import config
from data_agent.cleaner import build_clean_panel
from data_agent.quality import QualityGateError, check_features, cross_check_gold
from features.gold_features import build_gold_features, build_market_features
from features.calendar_features import build_calendar_features
from features.macro_features import build_macro_features
from features.sentiment_features import build_sentiment_features

logger = logging.getLogger(__name__)

# Mốc chốt phiên Mỹ 17:00 New York -> lưu UTC
SESSION_CLOSE_LOCAL = "17:00"

# cột evidence-only -> cột nguồn trong panel
EVIDENCE_LEVELS = {"dxy_level": "dxy_close", "sp500_level": "sp500_close",
                   "oil_level": "oil_close", "us10y_level": "us10y"}


def build_feature_matrix(panel: pd.DataFrame | None = None) -> pd.DataFrame:
    panel = build_clean_panel() if panel is None else panel
    if panel.empty:
        raise RuntimeError("Chưa có dữ liệu raw – hãy chạy scripts/backfill.py trước")
    feats = pd.concat([
        build_gold_features(panel),
        build_market_features(panel),
        build_macro_features(panel),
        build_calendar_features(panel),
        build_sentiment_features(panel),
    ], axis=1)
    # Target (chỉ để M2 huấn luyện): lợi suất phiên kế tiếp. Dòng cuối = NaN (chưa đáo hạn).
    feats["target_return_next_24h"] = panel["gold_close"].shift(-1) / panel["gold_close"] - 1
    feats["gold_close"] = panel["gold_close"]
    # Cột evidence (hậu tố _level, KHÔNG dùng để train): mức thô cho Evidence Mapper của M2.
    for col, src in EVIDENCE_LEVELS.items():
        if src in panel:
            feats[col] = panel[src]
    feats["gold_sma_50_level"] = panel["gold_close"].rolling(50).mean()

    ts_local = pd.to_datetime(feats.index.strftime("%Y-%m-%d") + " " + SESSION_CLOSE_LOCAL)
    feats.insert(0, "timestamp_utc", ts_local.tz_localize(config.SESSION_TZ).tz_convert("UTC"))
    feats = feats.iloc[30:]  # bỏ giai đoạn warm-up của rolling
    feats.index.name = "date"
    return feats


MODEL_EXCLUDE = {"date", "timestamp_utc", "gold_close", "target_return_next_24h"}
KEEP_VERSIONS = 10


def model_feature_columns(cols) -> list[str]:
    """Cột dùng để train: loại timestamp/giá/target và các cột evidence `*_level` (trừ `vix_level`)."""
    return [c for c in cols if c not in MODEL_EXCLUDE and (c == "vix_level" or not c.endswith("_level"))]


def _git_sha() -> str | None:
    import subprocess
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=config.ROOT_DIR, capture_output=True,
                              text=True, timeout=5, check=True).stdout.strip() or None
    except Exception:  # noqa: BLE001
        return None


def write_manifest(out: pd.DataFrame, quality=None) -> dict:
    """Ghi `features_manifest.json` + bản parquet có phiên bản (hash nội dung) để M2/M3 tái lập kết quả train."""
    import hashlib
    import json
    from datetime import datetime, timezone

    num = out.select_dtypes("number")
    digest = hashlib.sha256(pd.util.hash_pandas_object(out.astype(str), index=False).values.tobytes()).hexdigest()[:12]
    feats = model_feature_columns(out.columns)
    manifest = {
        "built_at": datetime.now(timezone.utc).isoformat(), "git_sha": _git_sha(), "content_hash": digest,
        "rows": int(len(out)), "start": str(out["date"].min())[:10], "end": str(out["date"].max())[:10],
        "use_news_features": config.USE_NEWS_FEATURES,
        "model_features": feats, "evidence_columns": [c for c in out.columns if c.endswith("_level") and c not in feats],
        "null_ratio_recent_1000": num.tail(1000).isna().mean().round(4).to_dict(),
        "quality": ({"passed": quality.passed, "issues": quality.issues, "warnings": getattr(quality, "warnings", [])}
                    if quality is not None else None),
    }
    manifest_path = config.FEATURE_STORE_PATH.with_name("features_manifest.json")
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    vdir = config.PROCESSED_DIR / "versions"
    vdir.mkdir(exist_ok=True)
    out.to_parquet(vdir / f"features_{str(out['date'].max())[:10]}_{digest}.parquet", index=False)
    for old in sorted(vdir.glob("features_*.parquet"), key=lambda f: f.stat().st_mtime)[:-KEEP_VERSIONS]:
        old.unlink()
    return manifest


def write_feature_store(feats: pd.DataFrame, quality=None) -> str:
    out = feats.reset_index()
    out.to_parquet(config.FEATURE_STORE_PATH, index=False)
    write_manifest(out, quality)
    out.to_csv(config.FEATURE_STORE_PATH.with_suffix(".csv"), index=False)  # bản đọc nhanh, cùng nội dung
    logger.info("Feature Store: %d dòng × %d cột → %s", *out.shape, config.FEATURE_STORE_PATH)
    return str(config.FEATURE_STORE_PATH)


def rebuild_feature_store(enforce_gate: bool = True) -> pd.DataFrame:
    """Dựng lại Feature Store. Gate fail => KHÔNG ghi đè parquet hiện có và raise QualityGateError."""
    panel = build_clean_panel()
    feats = build_feature_matrix(panel)
    rep = cross_check_gold(panel, check_features(feats))
    if not rep.passed:
        msg = "; ".join(rep.issues)
        if enforce_gate:
            logger.error("Quality Gate FAIL – giữ nguyên Feature Store cũ: %s", msg)
            raise QualityGateError(msg)
        logger.warning("Quality Gate FAIL (enforce_gate=False): %s", msg)
    write_feature_store(feats, rep)
    return feats

"""Point-in-Time Feature Store Builder → parquet trong data/processed/ + bảng SQLite `features_daily`
(+ bản bàn giao M3)."""
from __future__ import annotations

import logging

import pandas as pd

from data_agent import config
from data_agent.cleaner import build_clean_panel, load_gld_close, load_raw_series
from data_agent.quality import QualityGateError, check_features, check_staleness, cross_check_gold
from data_agent.storage import replace_features
from features import formulas
from features.export import export_for_m3

logger = logging.getLogger(__name__)

# Mốc chốt phiên Mỹ 17:00 New York -> lưu UTC
SESSION_CLOSE_LOCAL = "17:00"
KEEP_VERSIONS = 10


def build_feature_matrix(panel: pd.DataFrame | None = None) -> pd.DataFrame:
    """Index = date; cột: timestamp, gold_price, 21 feature, target_return (dòng cuối NaN: chưa đáo hạn)."""
    panel = build_clean_panel() if panel is None else panel
    if panel.empty:
        raise RuntimeError("Chưa có dữ liệu raw – hãy chạy scripts/backfill.py trước")
    computed = formulas.compute(panel)
    names = formulas.feature_names()
    complete = computed[names].dropna()
    if complete.empty:
        raise RuntimeError("Chưa đủ lịch sử để tính đủ 21 feature (cần hơn 30 phiên)")
    feats = computed.loc[complete.index[0]:].copy()  # bỏ warm-up (cửa sổ dài nhất: nền GPR 30 + 1 phiên)

    ts_local = pd.to_datetime(feats.index.strftime("%Y-%m-%d") + " " + SESSION_CLOSE_LOCAL)
    feats.insert(0, "timestamp", ts_local.tz_localize(config.SESSION_TZ).tz_convert("UTC"))
    feats.insert(1, "gold_price", panel["gold_price"].reindex(feats.index))
    feats.index.name = "date"
    return feats


def model_feature_columns(cols) -> list[str]:
    """Cột dùng để train: đúng 21 feature, theo thứ tự trong concepts.yaml."""
    present = set(cols)
    return [c for c in formulas.feature_names() if c in present]


def _git_sha() -> str | None:
    import subprocess
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=config.ROOT_DIR, capture_output=True,
                              text=True, timeout=5, check=True).stdout.strip() or None
    except Exception:  # noqa: BLE001
        return None


def write_manifest(out: pd.DataFrame, quality=None) -> dict:
    """Ghi `features_manifest.json` + bản parquet có phiên bản (hash nội dung) để tái lập kết quả train."""
    import hashlib
    import json
    from datetime import datetime, timezone

    num = out.select_dtypes("number")
    digest = hashlib.sha256(pd.util.hash_pandas_object(out.astype(str), index=False).values.tobytes()).hexdigest()[:12]
    manifest = {
        "built_at": datetime.now(timezone.utc).isoformat(), "git_sha": _git_sha(), "content_hash": digest,
        "rows": int(len(out)), "start": str(out["date"].min())[:10], "end": str(out["date"].max())[:10],
        "target": formulas.TARGET, "model_features": model_feature_columns(out.columns),
        "concepts": {name: c["features"] for name, c in formulas.load_concepts().items()},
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
    replace_features(out)  # cùng nội dung trong SQLite, cạnh dữ liệu thô
    logger.info("Feature Store: %d dòng × %d cột → %s", *out.shape, config.FEATURE_STORE_PATH)
    return str(config.FEATURE_STORE_PATH)


def build_and_check(enforce_gate: bool = True) -> tuple[pd.DataFrame, pd.DataFrame, object]:
    """Dựng (panel, feature) và chạy Quality Gate. Gate fail => raise QualityGateError."""
    raw = load_raw_series()
    try:
        panel = build_clean_panel(raw)
    except ValueError as e:  # thiếu nguồn / còn ô trống => không được publish
        logger.error("Không căn chỉnh được dữ liệu: %s", e)
        raise QualityGateError(str(e)) from e
    feats = build_feature_matrix(panel)
    rep = check_features(feats)
    check_staleness(raw, panel.index[-1], rep)
    cross_check_gold(panel["gold_price"], load_gld_close(), rep)
    if not rep.passed:
        msg = "; ".join(rep.issues)
        if enforce_gate:
            logger.error("Quality Gate FAIL – giữ nguyên Feature Store cũ: %s", msg)
            raise QualityGateError(msg)
        logger.warning("Quality Gate FAIL (enforce_gate=False): %s", msg)
    return panel, feats, rep


def rebuild_feature_store(enforce_gate: bool = True) -> pd.DataFrame:
    """Dựng lại Feature Store + file cho M3. Gate fail => KHÔNG ghi đè bản hiện có."""
    panel, feats, rep = build_and_check(enforce_gate)
    write_feature_store(feats, rep)
    export_for_m3(feats, panel)
    return feats

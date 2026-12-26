"""Backfill lịch sử: tải toàn bộ dữ liệu từ DATA_START_DATE và dựng Feature Store.

Chạy từ thư mục data-pipeline:
    python -m scripts.backfill               # kéo mọi nguồn, dựng Feature Store và file cho M3
"""
from __future__ import annotations

import argparse
import json
import logging
import sys

# Ensure UTF-8 output on Windows console
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

from data_agent import config
from data_agent.cleaner import build_clean_panel
from data_agent.collector import collect_all_with_errors
from data_agent.quality import QualityGateError, check_panel
from features.builder import rebuild_feature_store

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default=config.DATA_START_DATE)
    args = ap.parse_args()

    stats, errors = collect_all_with_errors(args.start)
    if errors:
        print("⚠️ Nguồn lỗi:", json.dumps(errors, ensure_ascii=False))
    print("📥 Số dòng đã ghi:", json.dumps(stats, ensure_ascii=False))

    try:
        rep = check_panel(build_clean_panel())
        print("🧪 Dữ liệu căn chỉnh:", "PASS" if rep.passed else "FAIL", rep.issues)
        print("   ", json.dumps({k: v for k, v in rep.stats.items() if k != "null_ratio"}, ensure_ascii=False))
    except ValueError as e:
        print("⛔ Không căn chỉnh được dữ liệu:", e)

    try:
        feats = rebuild_feature_store()
    except QualityGateError as e:
        print("⛔ Quality Gate chặn publish (Feature Store giữ nguyên):", e)
        sys.exit(1)
    print(f"✅ Feature Store: {feats.shape[0]} dòng × {feats.shape[1]} cột → {config.FEATURE_STORE_PATH}")
    print(f"📤 File cho M3: {config.M3_EXPORT_DIR}")
    print(feats.tail(3).T.to_string())


if __name__ == "__main__":
    main()

"""Backfill lịch sử: tải toàn bộ dữ liệu từ DATA_START_DATE và dựng Feature Store.

Chạy từ thư mục module-1:
    python -m scripts.backfill               # thị trường + FRED + GPR
    python -m scripts.backfill --news-days 7 # kèm tin tức GDELT 7 ngày gần nhất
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
    ap.add_argument("--news-days", type=int, default=0)
    args = ap.parse_args()

    stats, errors = collect_all_with_errors(args.start, with_news_days=args.news_days)
    if errors:
        print("⚠️ Nguồn lỗi:", json.dumps(errors, ensure_ascii=False))
    print("📥 Số dòng đã ghi:", json.dumps(stats, ensure_ascii=False))

    rep = check_panel(build_clean_panel())
    print("🧪 Quality gate:", "PASS" if rep.passed else "FAIL", rep.issues)
    print("   ", json.dumps({k: v for k, v in rep.stats.items() if k != "null_ratio"}, ensure_ascii=False))

    try:
        feats = rebuild_feature_store()
    except QualityGateError as e:
        print("⛔ Quality Gate chặn publish (Feature Store giữ nguyên):", e)
        sys.exit(1)
    print(f"✅ Feature Store: {feats.shape[0]} dòng × {feats.shape[1]} cột → {config.FEATURE_STORE_PATH}")
    print(feats.tail(3).T.to_string())


if __name__ == "__main__":
    main()

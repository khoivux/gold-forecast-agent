"""Scheduler chạy nền: chốt cuối phiên Mỹ 17:30 New York, Thứ 2 – Thứ 6.

Chạy: python -m data_agent.scheduler          (chạy nền liên tục)
      python -m data_agent.scheduler --once   (chạy pipeline 1 lần ngay)
"""
from __future__ import annotations

import argparse
import asyncio
import logging
from datetime import datetime, timedelta, timezone

from apscheduler.schedulers.asyncio import AsyncIOScheduler
from apscheduler.triggers.cron import CronTrigger

from data_agent import config
from data_agent.collector import collect_all_with_errors, fetch_gdelt_news
from data_agent.labels import process_matured_predictions
from data_agent.quality import QualityGateError, check_panel
from features.builder import rebuild_feature_store
from features.evidence_store import save_news_evidence

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s",
                    handlers=[logging.StreamHandler(), logging.FileHandler(config.LOG_DIR / "data_agent.log", encoding="utf-8")])
logger = logging.getLogger("scheduler")


async def session_eod_pipeline() -> None:
    logger.info("🔔 Pipeline cuối phiên New York bắt đầu")
    now = datetime.now(timezone.utc)
    start = (now - timedelta(days=10)).strftime("%Y-%m-%d")  # cửa sổ chồng lấn an toàn
    try:
        _, errors = collect_all_with_errors(start)
        if errors:
            logger.warning("Một số nguồn lỗi, dùng dữ liệu cũ (Quality Gate sẽ quyết định): %s", errors)
        try:
            save_news_evidence(fetch_gdelt_news(now.date()))
        except Exception as e:  # noqa: BLE001
            logger.warning("Tin tức lỗi, bỏ qua: %s", e)

        feats = rebuild_feature_store()  # raise QualityGateError => giữ Feature Store cũ
        rep = check_panel(feats)
        logger.info("Quality gate: %s %s", "PASS" if rep.passed else "FAIL", rep.issues)
        await process_matured_predictions(float(feats["gold_close"].iloc[-1]))
        logger.info("✅ Pipeline hoàn tất – mốc mới nhất %s", feats.index[-1].date())
    except QualityGateError as e:
        logger.error("⛔ Quality Gate chặn publish, Feature Store giữ bản cũ: %s", e)
    except Exception:
        logger.exception("❌ Pipeline lỗi")


async def _run_forever() -> None:
    sched = AsyncIOScheduler()
    sched.add_job(session_eod_pipeline, CronTrigger(
        hour=config.SESSION_CUTOFF_HOUR, minute=config.SESSION_CUTOFF_MINUTE,
        day_of_week="mon-fri", timezone=config.SESSION_TZ), id="eod_gold_pipeline")
    sched.start()
    logger.info("🚀 Scheduler đã chạy – trigger %02d:%02d %s (T2–T6)",
                config.SESSION_CUTOFF_HOUR, config.SESSION_CUTOFF_MINUTE, config.SESSION_TZ)
    await asyncio.Event().wait()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--once", action="store_true")
    args = ap.parse_args()
    asyncio.run(session_eod_pipeline() if args.once else _run_forever())

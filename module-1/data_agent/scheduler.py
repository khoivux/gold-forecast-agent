"""Scheduler chạy nền: 00:30 New York, Thứ 3 – Thứ 7 (sau khi nến của phiên Thứ 2 – Thứ 6 đã chốt).

Chạy: python -m data_agent.scheduler          (chạy nền liên tục)
      python -m data_agent.scheduler --once   (chạy pipeline 1 lần ngay)
"""
from __future__ import annotations

import argparse
import asyncio
import logging
import sys
from datetime import datetime, timedelta, timezone

from apscheduler.schedulers.asyncio import AsyncIOScheduler
from apscheduler.triggers.cron import CronTrigger

from data_agent import config
from data_agent.collector import collect_all_with_errors
from data_agent.labels import process_matured_predictions
from data_agent.model_client import trigger_retrain
from data_agent.quality import QualityGateError
from features.builder import rebuild_feature_store

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s",
                    handlers=[logging.StreamHandler(), logging.FileHandler(config.LOG_DIR / "data_agent.log", encoding="utf-8")])
logger = logging.getLogger("scheduler")


async def _notify_model() -> None:
    """Báo module-3 học phiên mới, xong thì lưu lịch sử dự báo. Không bao giờ làm hỏng pipeline của M1."""
    try:
        task = await trigger_retrain()
        if task and task["status"] == "SUCCESS":
            from data_agent import forecast_history
            await asyncio.to_thread(forecast_history.save_latest)
    except Exception:  # noqa: BLE001 - phần báo module-3 là tuỳ chọn
        logger.exception("Không báo/lưu được dự báo của module-3, bỏ qua")


async def session_eod_pipeline() -> bool:
    """True nếu Feature Store được publish; lỗi chỉ ghi log để scheduler chạy nền không dừng."""
    logger.info("🔔 Pipeline cuối phiên New York bắt đầu")  # chạy sau nửa đêm NY
    now = datetime.now(timezone.utc)
    start = (now - timedelta(days=10)).strftime("%Y-%m-%d")  # cửa sổ chồng lấn an toàn
    try:
        _, errors = collect_all_with_errors(start)
        if errors:
            logger.warning("Một số nguồn lỗi, dùng dữ liệu cũ (Quality Gate sẽ quyết định): %s", errors)
        feats = rebuild_feature_store()  # raise QualityGateError => giữ Feature Store cũ
        await process_matured_predictions()
        await _notify_model()
        logger.info("✅ Pipeline hoàn tất – mốc mới nhất %s", feats.index[-1].date())
        return True
    except QualityGateError as e:
        logger.error("⛔ Quality Gate chặn publish, Feature Store giữ bản cũ: %s", e)
    except Exception:
        logger.exception("❌ Pipeline lỗi")
    return False


async def _run_forever() -> None:
    sched = AsyncIOScheduler()
    sched.add_job(session_eod_pipeline, CronTrigger(
        hour=config.SCHEDULE_HOUR, minute=config.SCHEDULE_MINUTE,
        day_of_week=config.SCHEDULE_DAYS, timezone=config.SESSION_TZ), id="eod_gold_pipeline")
    sched.start()
    logger.info("🚀 Scheduler đã chạy – trigger %02d:%02d %s (%s)",
                config.SCHEDULE_HOUR, config.SCHEDULE_MINUTE, config.SESSION_TZ, config.SCHEDULE_DAYS)
    await asyncio.Event().wait()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--once", action="store_true")
    args = ap.parse_args()
    if args.once:  # mã thoát khác 0 để run_project.py / Task Scheduler biết là thất bại
        sys.exit(0 if asyncio.run(session_eod_pipeline()) else 1)
    asyncio.run(_run_forever())

"""Báo cho ocl-xai (dịch vụ mô hình) học các phiên mới sau khi Feature Store được publish.

Gọi ``POST /api/v1/continual/retrain`` rồi hỏi trạng thái tác vụ đến khi xong. ocl-xai chỉ học các phiên mới
(tăng dần) và tự bỏ qua khi chưa có phiên mới, nên gọi thừa không tốn gì. Không bật được server ocl-xai thì chỉ
ghi cảnh báo: ``run_project.py`` vẫn chạy ocl-xai bằng lệnh, nên không bao giờ làm hỏng lần chạy của M1.
"""
from __future__ import annotations

import asyncio
import logging
import time

import httpx

from data_agent import config

logger = logging.getLogger("model_client")

ROUTE = "/api/v1/continual/retrain"
DONE = ("SUCCESS", "FAILURE")


async def trigger_retrain(base_url: str | None = None, timeout: float = 900, poll: float = 3) -> dict | None:
    """Trả về trạng thái cuối của tác vụ (``status`` SUCCESS/FAILURE/TIMEOUT), hoặc None nếu không gọi được.

    ``timeout`` là tổng thời gian chờ (lần đầu phải học lại từ 2003 có thể mất vài phút).
    """
    if not config.MODEL_RETRAIN_ON_UPDATE:
        logger.info("Tắt báo ocl-xai học (M3_RETRAIN_ON_UPDATE=0)")
        return None
    base = (base_url or config.MODEL_API_URL).rstrip("/")
    try:
        async with httpx.AsyncClient(timeout=15) as client:
            reply = await client.post(base + ROUTE)
            reply.raise_for_status()
            task = reply.json()
            deadline = time.monotonic() + timeout
            while task.get("status") not in DONE:
                if time.monotonic() > deadline:
                    task["status"] = "TIMEOUT"
                    break
                await asyncio.sleep(poll)
                status = await client.get(f"{base}{ROUTE}/{task['task_id']}")
                status.raise_for_status()
                task = status.json()
    except httpx.HTTPError as e:
        logger.warning("Không báo được ocl-xai (%s): %s. Chạy run_project.py hoặc bật server ocl-xai để học phiên mới",
                       base, e or type(e).__name__)
        return None
    if task["status"] == "SUCCESS":
        note = "đã có phiên mới nên đã học" if not task.get("skipped") else "chưa có phiên mới, giữ nguyên"
        logger.info("ocl-xai: %s (dự báo đến phiên %s)", note, task.get("as_of"))
    else:
        logger.error("ocl-xai báo %s: %s", task["status"], task.get("error", "quá thời hạn chờ"))
    return task

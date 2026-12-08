"""Báo module-3 học phiên mới sau khi publish Feature Store."""
from __future__ import annotations

import asyncio

import httpx
import pytest

from data_agent import config, model_client, scheduler


def _client_factory(handler):
    real = httpx.AsyncClient

    def make(*args, **kwargs):
        kwargs["transport"] = httpx.MockTransport(handler)
        return real(*args, **kwargs)

    return make


@pytest.fixture
def enabled(monkeypatch):
    monkeypatch.setattr(config, "MODEL_RETRAIN_ON_UPDATE", True)


def test_disabled_makes_no_call(monkeypatch):
    monkeypatch.setattr(model_client.httpx, "AsyncClient", _client_factory(lambda r: pytest.fail("không được gọi")))
    assert asyncio.run(model_client.trigger_retrain("http://model")) is None


def test_waits_until_task_succeeds(enabled, monkeypatch):
    seen = []
    states = iter(["RUNNING", "SUCCESS"])

    def handler(request):
        seen.append((request.method, request.url.path))
        if request.method == "POST":
            return httpx.Response(202, json={"task_id": "t1", "status": "PENDING"})
        return httpx.Response(200, json={"task_id": "t1", "status": next(states), "as_of": "2026-12-04"})

    monkeypatch.setattr(model_client.httpx, "AsyncClient", _client_factory(handler))
    task = asyncio.run(model_client.trigger_retrain("http://model/", poll=0))
    assert task["status"] == "SUCCESS" and task["as_of"] == "2026-12-04"
    assert seen == [("POST", "/api/v1/continual/retrain"), ("GET", "/api/v1/continual/retrain/t1"),
                    ("GET", "/api/v1/continual/retrain/t1")]


def test_reports_failure_and_timeout(enabled, monkeypatch):
    def failing(request):
        if request.method == "POST":
            return httpx.Response(202, json={"task_id": "t1", "status": "PENDING"})
        return httpx.Response(200, json={"task_id": "t1", "status": "FAILURE", "error": "boom"})

    monkeypatch.setattr(model_client.httpx, "AsyncClient", _client_factory(failing))
    assert asyncio.run(model_client.trigger_retrain("http://model", poll=0))["status"] == "FAILURE"

    def never_done(request):
        return httpx.Response(202 if request.method == "POST" else 200, json={"task_id": "t1", "status": "RUNNING"})

    monkeypatch.setattr(model_client.httpx, "AsyncClient", _client_factory(never_done))
    assert asyncio.run(model_client.trigger_retrain("http://model", timeout=0, poll=0))["status"] == "TIMEOUT"


def test_server_down_or_error_is_not_fatal(enabled, monkeypatch):
    def refuse(request):
        raise httpx.ConnectError("refused")

    monkeypatch.setattr(model_client.httpx, "AsyncClient", _client_factory(refuse))
    assert asyncio.run(model_client.trigger_retrain("http://model")) is None

    monkeypatch.setattr(model_client.httpx, "AsyncClient",
                        _client_factory(lambda r: httpx.Response(501, json={"detail": "chỉ đọc cache"})))
    assert asyncio.run(model_client.trigger_retrain("http://model")) is None


def test_pipeline_saves_history_after_successful_retrain(monkeypatch):
    from data_agent import forecast_history

    saved = []

    async def ok():
        return {"status": "SUCCESS", "as_of": "2026-12-04"}

    monkeypatch.setattr(scheduler, "trigger_retrain", ok)
    monkeypatch.setattr(forecast_history, "save_latest", lambda: saved.append(1))
    asyncio.run(scheduler._notify_model())
    assert saved == [1]


@pytest.mark.parametrize("task", [None, {"status": "FAILURE"}, {"status": "TIMEOUT"}])
def test_pipeline_does_not_save_history_otherwise(monkeypatch, task):
    from data_agent import forecast_history

    async def result():
        return task

    monkeypatch.setattr(scheduler, "trigger_retrain", result)
    monkeypatch.setattr(forecast_history, "save_latest", lambda: pytest.fail("không được lưu"))
    asyncio.run(scheduler._notify_model())


def test_notify_never_raises(monkeypatch):
    async def boom():
        raise RuntimeError("lỗi bất ngờ")

    monkeypatch.setattr(scheduler, "trigger_retrain", boom)
    asyncio.run(scheduler._notify_model())      # chỉ ghi log, không làm hỏng pipeline

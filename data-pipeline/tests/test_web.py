"""Trang web nằm trong data-pipeline: trang chính, nến từ database của M1, dashboard lấy từ API của ocl-xai."""
from __future__ import annotations

import httpx
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from api import main
from data_agent import candles, forecast_history, storage
from data_agent.storage import upsert_df


def _quotes(rows):
    upsert_df(pd.DataFrame(rows, columns=["date", "asset", "open", "high", "low", "close"]), "raw_market_quotes")


def test_candles_from_own_database_fix_broken_bars_and_ignore_other_assets():
    _quotes([("2026-11-05", "gold", 4000, 4050, 3990, 4040), ("2026-11-06", "gold", 0, 0, 0, 4070),
             ("2026-11-06", "silver", 50, 51, 49, 50)])
    rows = candles.read_ohlc()
    assert [r["time"] for r in rows] == ["2026-11-05", "2026-11-06"]
    assert rows[0] == {"time": "2026-11-05", "open": 4000, "high": 4050, "low": 3990, "close": 4040}
    assert rows[1]["open"] == rows[1]["low"] == rows[1]["high"] == 4070      # OHLC hỏng → lấp bằng close


def test_candles_from_close_only():
    bars = candles.from_close(["2026-11-05", "2026-11-06"], [100.0, 98.0])
    assert bars[1] == {"time": "2026-11-06", "open": 100.0, "high": 100.0, "low": 98.0, "close": 98.0}


def test_candles_fall_back_to_feature_table_then_fail_clearly():
    with pytest.raises(ValueError, match="backfill"):
        candles.load_candles()
    storage.replace_features(pd.DataFrame([
        {"date": d, "timestamp": pd.Timestamp(d, tz="UTC"), "gold_price": p, "target_return": 0.0}
        for d, p in [("2026-11-05", 100.0), ("2026-11-06", 98.0)]]))
    out = candles.load_candles()
    assert out["close_only"] is True and [c["close"] for c in out["candles"]] == [100.0, 98.0]


def test_page_and_candle_endpoint():
    client = TestClient(main.app)
    page = client.get("/")
    assert page.status_code == 200 and "lightweight-charts" in page.text and "/api/v1/dashboard" in page.text
    assert client.get("/api/v1/candles").status_code == 503                  # chưa có dữ liệu giá
    _quotes([("2026-11-06", "gold", 4000, 4050, 3990, 4040)])
    body = client.get("/api/v1/candles").json()
    assert body["close_only"] is False and body["candles"][0]["close"] == 4040


def test_dashboard_is_forwarded_from_the_model_service(monkeypatch):
    asked = []

    def fake_get(url, timeout):
        asked.append(url)
        return httpx.Response(200, json={"prediction": {"direction": "bullish"}}, request=httpx.Request("GET", url))

    monkeypatch.setattr(main.httpx, "get", fake_get)
    monkeypatch.setattr(main.config, "MODEL_API_URL", "http://model:8001")
    assert TestClient(main.app).get("/api/v1/dashboard").json() == {"prediction": {"direction": "bullish"}}
    assert asked == ["http://model:8001/api/v1/dashboard"]


@pytest.mark.parametrize("failure", [httpx.ConnectError("refused"),
                                     httpx.Response(503, json={"detail": "Chưa có dự báo"},
                                                    request=httpx.Request("GET", "http://model/api/v1/dashboard"))])
def test_dashboard_reports_model_service_problems_as_502(monkeypatch, failure):
    def fake_get(url, timeout):
        if isinstance(failure, Exception):
            raise failure
        return failure

    monkeypatch.setattr(main.httpx, "get", fake_get)
    reply = TestClient(main.app).get("/api/v1/dashboard")
    assert reply.status_code == 502 and "ocl-xai" in reply.json()["detail"]


def test_chat_ui_and_rate_limit(monkeypatch):
    main._chat_hits.clear()
    monkeypatch.setattr(main, "ask", lambda q: f"Trả lời: {q}")
    client = TestClient(main.app)
    page = client.get("/")
    assert "/api/v1/chat" in page.text and 'id="chatBox"' in page.text
    assert client.post("/api/v1/chat", json={"query": "x" * 501}).status_code == 422
    for _ in range(main.CHAT_RATE_LIMIT):
        r = client.post("/api/v1/chat", json={"query": "giá vàng hôm nay"})
        assert r.status_code == 200
    assert client.post("/api/v1/chat", json={"query": "giá vàng hôm nay"}).status_code == 429


def test_forecast_history_endpoint_and_chart_toggle():
    client = TestClient(main.app)
    page = client.get("/")
    assert 'id="toggleHist"' in page.text and "/api/v1/forecast-history" in page.text
    assert "SGD + Online Continual Learning" in page.text
    assert "<dt>Độ bất định</dt>" not in page.text and "<dt>Khoảng 95%</dt>" not in page.text
    assert client.get("/api/v1/forecast-history").json() == {"items": []}
    forecast_history.save({
        "as_of": "2026-11-05", "generated_at": "2026-11-05T22:00:00Z", "model_version": "sgd_p3",
        "direction": "bullish", "expected_return": 0.005, "p1": 0.002, "p2": 0.003, "p3": 0.005,
        "sigma20": 0.01, "gold_price": 4000.0, "implied_price": 4020.05, "ci_low": -0.01, "ci_high": 0.02,
        "uncertainty": 0.3, "drift_detected": 0, "last_drift": None, "contexts": None,
        "natural_language": None, "llm_used": 0, "data_source": "test", "origin": "sample",
    })
    body = client.get("/api/v1/forecast-history").json()
    assert len(body["items"]) == 1 and body["items"][0]["implied_price"] == 4020.05
    item = body["items"][0]                       # ±1 độ lệch chuẩn = nửa khoảng 95% / 1,96
    assert abs(item["error_std"] - 0.03 / (2 * 1.96)) < 1e-12
    assert item["band_low"] < item["implied_price"] < item["band_high"]

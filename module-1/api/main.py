"""FastAPI Gateway + trang web. Chạy: uvicorn api.main:app --reload --port 8000

Trang web (``frontend/web/index.html``) nằm ở ``/``; nến lấy từ database của module-1, dự báo + giải thích lấy từ
API của module-3 (``MODEL_API_URL``, mặc định http://127.0.0.1:8001).
"""
from __future__ import annotations

import math
import time
from collections import defaultdict, deque
from pathlib import Path

import httpx
import pandas as pd
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from agent import tools
from agent.graph import ask
from data_agent import candles, config, forecast_history

WEB_DIR = Path(__file__).resolve().parent.parent / "frontend" / "web"

app = FastAPI(title="Gold AI Agent – Module 1 Gateway", version="0.1.0")

CHAT_RATE_LIMIT = 15
CHAT_RATE_WINDOW_SEC = 60.0
_chat_hits: dict[str, deque[float]] = defaultdict(deque)


def _check_chat_rate_limit(client_ip: str) -> None:
    now = time.monotonic()
    q = _chat_hits[client_ip]
    while q and (now - q[0]) > CHAT_RATE_WINDOW_SEC:
        q.popleft()
    if len(q) >= CHAT_RATE_LIMIT:
        raise HTTPException(429, "Bạn gửi quá nhiều câu hỏi liên tiếp, vui lòng thử lại sau ít phút.")
    q.append(now)


class ChatRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=500)


class ChatResponse(BaseModel):
    answer: str


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    return FileResponse(WEB_DIR / "index.html", media_type="text/html")


@app.get("/api/v1/candles")
def get_candles() -> dict:
    try:
        return candles.load_candles()
    except ValueError as e:
        raise HTTPException(503, str(e)) from e


@app.get("/api/v1/forecast-history")
def get_forecast_history(limit: int = Query(500, ge=1, le=5000)) -> dict:
    """Lịch sử giá dự báo ngụ ý từ bảng forecast_history (sắp xếp tăng dần theo ngày)."""
    df = forecast_history.read_history(limit=limit)
    if df.empty:
        return {"items": []}
    df = df.sort_values("as_of", ascending=True)
    items = []
    for row in df.to_dict(orient="records"):
        gp, er, imp = row.get("gold_price"), row.get("expected_return"), row.get("implied_price")
        if imp is None and gp is not None and er is not None and pd.notna(gp) and pd.notna(er):
            imp = float(gp) * math.exp(float(er))
        if imp is None or pd.isna(imp):
            continue
        # khoảng 95% của module-3 = dự báo ± 1,96·RMSE của 60 phiên đã biết kết quả trước đó → suy ra ±1 độ lệch chuẩn
        low, high, std = row.get("ci_low"), row.get("ci_high"), None
        if pd.notna(low) and pd.notna(high):
            std = (float(high) - float(low)) / (2 * 1.96)
        items.append({
            "as_of": str(row["as_of"]),
            "gold_price": None if pd.isna(gp) else float(gp),
            "expected_return": None if pd.isna(er) else float(er),
            "implied_price": round(float(imp), 2),
            "error_std": std,
            "band_low": None if std is None else round(float(imp) * math.exp(-std), 2),
            "band_high": None if std is None else round(float(imp) * math.exp(std), 2),
            "actual_return": None if pd.isna(row.get("actual_return")) else float(row["actual_return"]),
            "hit": None if pd.isna(row.get("hit")) else bool(row["hit"]),
        })
    return {"items": items}


@app.get("/api/v1/dashboard")
def dashboard() -> dict:
    """Dự báo + giải thích do module-3 tính; gateway chỉ chuyển tiếp."""
    url = f"{config.MODEL_API_URL}/api/v1/dashboard"
    try:
        reply = httpx.get(url, timeout=15)
        reply.raise_for_status()
    except httpx.HTTPStatusError as e:
        detail = e.response.json().get("detail", "") if e.response.headers.get("content-type", "").startswith(
            "application/json") else ""
        raise HTTPException(502, f"module-3 trả lỗi {e.response.status_code} ({config.MODEL_API_URL}). {detail}") from e
    except httpx.HTTPError as e:
        raise HTTPException(502, f"Không gọi được module-3 ({config.MODEL_API_URL}); đã bật chưa? {e}") from e
    return reply.json()


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "feature_store": config.FEATURE_STORE_PATH.exists()}


@app.get("/api/v1/market/latest")
def market_latest() -> dict:
    return tools.get_latest_market_data()


@app.get("/api/v1/market/history")
def market_history(limit: int = Query(250, ge=1, le=5000)) -> list[dict]:
    if not config.FEATURE_STORE_PATH.exists():
        raise HTTPException(404, "Feature Store chưa có")
    df = pd.read_parquet(config.FEATURE_STORE_PATH).tail(limit)
    df["date"] = df["date"].astype(str)
    df["timestamp"] = df["timestamp"].astype(str)
    return df.where(df.notna(), None).to_dict(orient="records")


@app.post("/api/v1/chat", response_model=ChatResponse)
def chat(req: ChatRequest, request: Request) -> ChatResponse:
    client_ip = request.client.host if request.client else "unknown"
    _check_chat_rate_limit(client_ip)
    return ChatResponse(answer=ask(req.query))

"""FastAPI Gateway. Chạy: uvicorn api.main:app --reload --port 8000"""
from __future__ import annotations

import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

from agent import tools
from agent.graph import ask
from data_agent import config

app = FastAPI(title="Gold AI Agent – Module 1 Gateway", version="0.1.0")


class ChatRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=1000)


class ChatResponse(BaseModel):
    answer: str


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
    df["timestamp_utc"] = df["timestamp_utc"].astype(str)
    return df.where(df.notna(), None).to_dict(orient="records")


@app.get("/api/v1/evidence/top-news")
def top_news(date: str | None = None, topic: str = "all", limit: int = Query(3, ge=1, le=20)) -> list[dict]:
    return tools.get_top_news(date, topic, limit)


@app.post("/api/v1/chat", response_model=ChatResponse)
def chat(req: ChatRequest) -> ChatResponse:
    return ChatResponse(answer=ask(req.query))

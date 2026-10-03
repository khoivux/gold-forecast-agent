"""Evidence Store: lưu headline thực tế & cung cấp get_top_news() cho M2/Agent."""
from __future__ import annotations

from typing import Any

import pandas as pd

from data_agent.storage import get_conn, init_db, read_sql
from features.sentiment_features import headline_conflict_score, headline_sentiment


def save_news_evidence(df: pd.DataFrame) -> int:
    if df is None or df.empty:
        return 0
    init_db()
    df = df.copy()
    df["risk_score"] = df["headline"].map(headline_conflict_score)
    df["tone"] = df["headline"].map(headline_sentiment)
    rows = df[["date", "headline", "topic", "risk_score", "tone", "source", "url"]].values.tolist()
    with get_conn() as conn:
        cur = conn.executemany(
            "INSERT OR IGNORE INTO news_evidence (date, headline, topic, risk_score, tone, source, url) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)", rows)
        return cur.rowcount or 0


def get_top_news(date: str, topic: str = "geopolitics", limit: int = 3) -> list[dict[str, Any]]:
    """Trả về tối đa `limit` headline nổi bật của ngày `date` (YYYY-MM-DD)."""
    where, params = "date = ?", [date]
    if topic != "all":
        where += " AND topic = ?"
        params.append(topic)
    df = read_sql(
        f"SELECT date, headline, topic, risk_score, tone, source, url FROM news_evidence "
        f"WHERE {where} ORDER BY risk_score DESC, ABS(tone) DESC, id DESC LIMIT ?",
        tuple(params + [limit]))
    return df.to_dict(orient="records")

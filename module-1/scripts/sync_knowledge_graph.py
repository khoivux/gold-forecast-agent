"""Script đồng bộ toàn bộ dữ liệu lịch sử (news_evidence và feature metrics) vào Knowledge Graph."""
from __future__ import annotations

import logging
import sys

# Ensure UTF-8 output on Windows console
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

import pandas as pd

from data_agent import config
from data_agent.storage import read_sql
from knowledge_graph.builder import KGBuilder
from knowledge_graph.graph_store import GraphStore

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s")
logger = logging.getLogger("sync_kg")


def sync_kg() -> None:
    builder = KGBuilder()
    store = GraphStore()

    # 1. Đồng bộ bài báo từ news_evidence
    logger.info("Đang nạp bài báo từ news_evidence...")
    df_news = read_sql("SELECT date, headline, topic, risk_score, tone, source, url FROM news_evidence")
    n_news = builder.ingest_news_dataframe(df_news)
    logger.info("Đã đồng bộ %d bài báo vào Knowledge Graph.", n_news)

    # 2. Đồng bộ các chỉ số thị trường gần nhất từ Feature Store
    if config.FEATURE_STORE_PATH.exists():
        logger.info("Đang nạp metrics từ Feature Store: %s...", config.FEATURE_STORE_PATH)
        df_feat = pd.read_parquet(config.FEATURE_STORE_PATH)
        # Lấy 30 phiên gần nhất để đồ thị trực quan và tập trung
        recent = df_feat.tail(30)
        n_days = 0
        for _, row in recent.iterrows():
            d = str(pd.Timestamp(row["date"]).date())
            metrics = {
                "gold_return_24h": row.get("gold_return_24h"),
                "dxy_return_24h": row.get("dxy_return_24h"),
                "us10y_yield_change_24h": row.get("us10y_yield_change_24h"),
                "vix_change_24h": row.get("vix_change_24h"),
                "geopolitical_risk_score": row.get("geopolitical_risk_score"),
            }
            builder.ingest_market_snapshot(d, metrics)
            n_days += 1
        logger.info("Đã đồng bộ metrics của %d phiên giao dịch vào Knowledge Graph.", n_days)

    counts = store.count()
    logger.info("✅ Hoàn tất! Hiện trạng Knowledge Graph: %d Nodes, %d Edges.", counts["nodes"], counts["edges"])


if __name__ == "__main__":
    sync_kg()

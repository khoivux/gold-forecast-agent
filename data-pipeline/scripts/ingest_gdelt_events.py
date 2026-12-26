"""Nạp lịch sử GDELT 1.0 Events daily (có resume). Chạy từ data-pipeline:

    python -m scripts.ingest_gdelt_events --start 2018-01-01            # đến hôm qua
    python -m scripts.ingest_gdelt_events --start 2026-09-01 --end 2026-09-07

Toàn bộ 2018→nay ~3.000 file x ~3.5MB: chạy nền nhiều giờ, dừng/chạy lại an toàn (bỏ qua ngày đã nạp).
"""
from __future__ import annotations

import argparse
import logging
from datetime import date, datetime, timedelta, timezone

from data_agent.gdelt_events import ingest

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2018-01-01")
    ap.add_argument("--end", default=None)
    ap.add_argument("--sleep", type=float, default=0.3)
    a = ap.parse_args()
    end = date.fromisoformat(a.end) if a.end else (datetime.now(timezone.utc).date() - timedelta(days=1))
    n = ingest(date.fromisoformat(a.start), end, sleep=a.sleep)
    print(f"✅ Đã nạp {n} ngày GDELT Events")


if __name__ == "__main__":
    main()

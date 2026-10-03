"""Cấu hình tập trung cho Module 1: nguồn dữ liệu, đường dẫn, publication lag."""
from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parent.parent
load_dotenv(ROOT_DIR / ".env")

# ---- Đường dẫn lưu trữ ----
DATA_DIR = ROOT_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
EXTERNAL_DIR = RAW_DIR / "external"
PROCESSED_DIR = DATA_DIR / "processed"
LOG_DIR = ROOT_DIR / "logs"
SQLITE_PATH = RAW_DIR / "market_quotes_raw.sqlite"
FEATURE_STORE_PATH = PROCESSED_DIR / "features_point_in_time.parquet"

for _d in (RAW_DIR, EXTERNAL_DIR, PROCESSED_DIR, LOG_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# ---- API keys & service URLs ----
FRED_API_KEY = os.getenv("FRED_API_KEY", "").strip()
NEWSAPI_KEY = os.getenv("NEWSAPI_KEY", "").strip()
M2_XAI_URL = os.getenv("M2_XAI_URL", "").strip()
M3_CONTINUAL_URL = os.getenv("M3_CONTINUAL_URL", "").strip()
DATA_START_DATE = os.getenv("DATA_START_DATE", "2018-01-01")

# ---- Mã thị trường (yfinance) ----
MARKET_TICKERS: dict[str, str] = {
    "GC=F": "gold",
    "DX-Y.NYB": "dxy",
    "^VIX": "vix",
    "CL=F": "oil",
    "^GSPC": "sp500",
    "SI=F": "silver",
}

# ---- Chuỗi vĩ mô FRED: series_id -> (tên cột, publication lag tính theo ngày) ----
FRED_SERIES: dict[str, tuple[str, int]] = {
    "DGS10": ("us10y", 1),
    "DGS2": ("us02y", 1),
    "DFII10": ("tips_real_yield", 1),
    "T10YIE": ("breakeven_10y", 1),
    "FEDFUNDS": ("fed_funds_rate", 30),
    "CPIAUCSL": ("cpi", 45),  # Fallback khi không dùng ALFRED vintage
}

# ---- GPR Index ----
GPR_DAILY_URL = "https://www.matteoiacoviello.com/gpr_files/data_gpr_daily_recent.xls"
GPR_LAG_DAYS = 1  # GPR ngày t chỉ được dùng từ t+1

# ---- Phiên giao dịch: chốt cuối phiên Mỹ ----
SESSION_TZ = "America/New_York"
SESSION_CUTOFF_HOUR = 17
SESSION_CUTOFF_MINUTE = 30

# ---- Zero Leakage ----
FFILL_LIMIT = 3

# ---- Quality gate ----
RANGE_CHECKS = {
    "gold_close": (1000, 6000),
    "vix_close": (5, 150),
    "us10y": (-2.0, 15.0),
}

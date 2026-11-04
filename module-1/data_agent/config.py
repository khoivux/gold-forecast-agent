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
# LLM diễn đạt câu trả lời Agent (tùy chọn). Không có key => dùng template; có key vẫn phải qua guardrail số liệu.
LLM_API_KEY = os.getenv("ANTHROPIC_API_KEY", "").strip()
LLM_MODEL = os.getenv("LLM_MODEL", "claude-haiku-5-5").strip()
USE_LLM_SYNTH = os.getenv("USE_LLM_SYNTH", "true").strip().lower() in ("1", "true", "yes")
DATA_START_DATE = os.getenv("DATA_START_DATE", "2018-01-01")

# ---- Mã thị trường (yfinance) ----
MARKET_TICKERS: dict[str, str] = {
    "GC=F": "gold",
    "DX-Y.NYB": "dxy",
    "^VIX": "vix",
    "CL=F": "oil",
    "^GSPC": "sp500",
    "SI=F": "silver",
    "GLD": "gld",  # ETF vàng (không roll hợp đồng) - dùng đối chiếu GC=F, không là feature
}

# ---- Chuỗi vĩ mô FRED: series_id -> (tên cột, publication lag tính theo ngày) ----
FRED_SERIES: dict[str, tuple[str, int]] = {
    "DGS10": ("us10y", 1),
    "DGS2": ("us02y", 1),
    "DFII10": ("tips_real_yield", 1),
    "T10YIE": ("breakeven_10y", 1),
    "FEDFUNDS": ("fed_funds_rate", 30),
    "CPIAUCSL": ("cpi", 45),  # Fallback khi không dùng ALFRED vintage
    # --- P1: nguồn mới (daily trừ STLFSI4 weekly) ---
    "DFF": ("dff", 1),                         # Fed funds hiệu dụng daily (thay FEDFUNDS monthly)
    "BAA10Y": ("credit_spread_baa10y", 1),     # Moody's BAA - US10Y
    "STLFSI4": ("financial_stress_index", 7),  # St. Louis Fed Financial Stress (weekly)
    "GVZCLS": ("gvz", 1),                      # CBOE Gold Volatility Index
    "DTWEXBGS": ("usd_broad", 1),              # Broad trade-weighted USD (không roll hợp đồng như DXY)
    "T5YIFR": ("t5yifr", 1),                   # 5y5y forward inflation expectation
    "USEPUINDXD": ("epu_daily", 1),            # Economic Policy Uncertainty (news-based, daily)
}

# Số ngày tối đa một quan sát vĩ mô còn được coi là "mới" (tính từ ngày khả dụng).
# Quá hạn => NaN (không carry vô hạn) để Quality Gate bắt được nguồn đã ngừng cập nhật.
SERIES_MAX_STALE_DAYS: dict[str, int] = {
    "fed_funds_rate": 45,  # chuỗi tháng
    "cpi": 60,             # chuỗi tháng, công bố trễ
    "financial_stress_index": 21,  # chuỗi tuần
}

# Feature dựa trên tin tức (sentiment/volume/conflict lexicon, EPU) là OPTIONAL. Mặc định tắt vì
# news_evidence chưa có lịch sử đủ dài; bật bằng USE_NEWS_FEATURES=true trong .env.
USE_NEWS_FEATURES = os.getenv("USE_NEWS_FEATURES", "false").strip().lower() in ("1", "true", "yes")
DEFAULT_MAX_STALE_DAYS = 7  # chuỗi daily (cuối tuần + nghỉ lễ)

# ---- Event calendar (FRED release/dates) ----
CALENDAR_RELEASES: dict[str, int] = {"cpi": 10, "nfp": 50}  # release_id: CPI, Employment Situation
FOMC_CALENDAR_URL = "https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm"
FOMC_HISTORICAL_URL = "https://www.federalreserve.gov/monetarypolicy/fomchistorical{year}.htm"
CALENDAR_START_YEAR = 2003
CALENDAR_MAX_DAYS_AHEAD = 30  # cắt days_to_next_event

# ---- GDELT 1.0 Events daily (lịch sử miễn phí, ~3.5MB/ngày) ----
GDELT_EVENTS_URL = "https://data.gdeltproject.org/events/{day}.export.CSV.zip"
GDELT_EVENTS_LAG_DAYS = 1  # file ngày D (UTC) chỉ dùng từ phiên D+1 (tránh lọt tin sau 17:00 NY)

# ---- GPR Index ----
GPR_DAILY_URL = "https://www.matteoiacoviello.com/gpr_files/data_gpr_daily_recent.xls"
GPR_LAG_DAYS = 1  # GPR ngày t chỉ được dùng từ t+1

# ---- Phiên giao dịch: chốt cuối phiên Mỹ ----
SESSION_TZ = "America/New_York"
SESSION_CLOSE_HOUR = 17  # giờ chốt phiên NY: tin đăng từ mốc này thuộc phiên kế tiếp
SESSION_CUTOFF_HOUR = 17
SESSION_CUTOFF_MINUTE = 30

# ---- Zero Leakage ----
FFILL_LIMIT = 3

# ---- Quality gate ----
RANGE_CHECKS = {
    "gold_close": (250, 6000),
    "vix_close": (5, 150),
    "us10y": (-2.0, 15.0),
}

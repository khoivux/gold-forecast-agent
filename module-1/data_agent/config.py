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
# Có DATABASE_URL (postgresql://...) thì mọi bảng nằm trong PostgreSQL; để trống thì dùng file SQLite ở trên.
DATABASE_URL = os.getenv("DATABASE_URL", "").strip()
# Dự báo mới nhất của module-3 (module-1 lưu vào bảng forecast_history sau mỗi lần dự báo)
M3_FORECAST_JSON = Path(os.getenv("M3_FORECAST_JSON", "").strip()
                        or ROOT_DIR.parent / "module-3" / "final" / "data" / "processed" / "forecast_xai_latest.json")
FEATURE_STORE_PATH = PROCESSED_DIR / "features_point_in_time.parquet"
CONCEPTS_FILE = ROOT_DIR / "config" / "concepts.yaml"  # danh sách + thứ tự 21 feature (chép từ module-3)

for _d in (RAW_DIR, EXTERNAL_DIR, PROCESSED_DIR, LOG_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# Thư mục ghi features_daily.csv + gold_daily.csv cho Module 3 (đặt M3_EXPORT_DIR trong .env để trỏ nơi khác)
M3_EXPORT_DIR = Path(os.getenv("M3_EXPORT_DIR", "").strip() or PROCESSED_DIR / "m3")

# ---- API keys & service URLs ----
FRED_API_KEY = os.getenv("FRED_API_KEY", "").strip()
M2_XAI_URL = os.getenv("M2_XAI_URL", "").strip()
M3_CONTINUAL_URL = os.getenv("M3_CONTINUAL_URL", "").strip()
# LLM diễn đạt câu trả lời Agent (tùy chọn). Không có key => dùng template; có key vẫn phải qua guardrail số liệu.
# Dịch vụ mô hình (module-3) mà trang web gọi để lấy dự báo + giải thích
MODEL_API_URL = (os.getenv("MODEL_API_URL", "").strip() or M3_CONTINUAL_URL or M2_XAI_URL
                 or "http://127.0.0.1:8001").rstrip("/")
# Sau khi publish Feature Store, gọi module-3 học phiên mới (tắt: M3_RETRAIN_ON_UPDATE=0)
MODEL_RETRAIN_ON_UPDATE = os.getenv("M3_RETRAIN_ON_UPDATE", "1").strip().lower() not in ("0", "false", "no", "off")
LLM_API_KEY = os.getenv("ANTHROPIC_API_KEY", "").strip()
LLM_MODEL = os.getenv("LLM_MODEL", "claude-haiku-5-5").strip()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip()
USE_LLM_SYNTH = os.getenv("USE_LLM_SYNTH", "true").strip().lower() in ("1", "true", "yes")
DATA_START_DATE = os.getenv("DATA_START_DATE", "2003-01-01")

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

# ---- Chuỗi vĩ mô FRED: series_id -> (tên chuỗi, publication lag tham khảo theo ngày) ----
# Lag thực dùng cho feature nằm ở PANEL_SOURCES; chuỗi không có ở đó chỉ được lưu thô.
FRED_SERIES: dict[str, tuple[str, int]] = {
    "DGS10": ("us10y", 1),
    "DGS2": ("us02y", 1),
    "DFII10": ("tips_real_yield", 1),
    "T10YIE": ("breakeven_10y", 1),
    "FEDFUNDS": ("fed_funds_rate", 30),
    "CPIAUCSL": ("cpi", 45),
    "DFF": ("dff", 1),
    "BAA10Y": ("credit_spread_baa10y", 1),
    "STLFSI4": ("financial_stress_index", 7),
    "GVZCLS": ("gvz", 1),
    "DTWEXBGS": ("usd_broad", 1),
    "T5YIFR": ("t5yifr", 1),
    "USEPUINDXD": ("epu_daily", 1),
}

# ---- Event calendar (FRED release/dates) ----
CALENDAR_RELEASES: dict[str, int] = {"cpi": 10, "nfp": 50}  # release_id: CPI, Employment Situation
FOMC_CALENDAR_URL = "https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm"
FOMC_HISTORICAL_URL = "https://www.federalreserve.gov/monetarypolicy/fomchistorical{year}.htm"
CALENDAR_START_YEAR = 2003

# ---- GDELT 1.0 Events daily (lịch sử miễn phí, ~3.5MB/ngày; chỉ lưu thô, không sinh feature) ----
GDELT_EVENTS_URL = "https://data.gdeltproject.org/events/{day}.export.CSV.zip"

# ---- GPR Index ----
GPR_DAILY_URL = "https://www.matteoiacoviello.com/gpr_files/data_gpr_daily_recent.xls"

# ---- Nguồn bổ sung cho bộ 21 feature (cùng nguồn với module-3/final) ----
NYFED_EFFR_URL = ("https://markets.newyorkfed.org/api/rates/unsecured/effr/search.csv"
                  "?startDate={start}&endDate={end}")
GLD_ARCHIVE_URL = "https://api.spdrgoldshares.com/api/v1/historical-archive?product=GLD&exchange=NYSE"
CFTC_URL = "https://www.cftc.gov/files/dea/history/deacot{year}.zip"
CFTC_USER_AGENT = "DATN-module1-data/1.0"  # CFTC trả 403 cho User-Agent giả trình duyệt
CFTC_GOLD_CODE = "088691"                  # vàng COMEX
BUFFER_DAYS = 45  # tải sớm hơn ngày bắt đầu để phiên đầu đã có giá trị trễ (CFTC theo tuần, trễ 7 ngày)

# Dự phòng U.S. Treasury khi FRED lỗi: series_id -> (đường cong, cột)
TREASURY_URL = ("https://home.treasury.gov/resource-center/data-chart-center/interest-rates/"
                "daily-treasury-rates.csv/{year}/all?type={kind}&field_tdr_date_value={year}&page&_format=csv")
TREASURY_KIND = {"nominal": "daily_treasury_yield_curve", "real": "daily_treasury_real_yield_curve"}
TREASURY_FALLBACK: dict[str, tuple[str, str | None]] = {
    "DGS2": ("nominal", "2 Yr"), "DFII10": ("real", "10 YR"), "T10YIE": ("breakeven", None),
}

# ---- Phiên giao dịch ----
SESSION_TZ = "America/New_York"
SESSION_CLOSE_HOUR = 17  # mốc chốt phiên NY (timestamp của Feature Store, đáo hạn nhãn)
# Chạy sau nửa đêm NY: nến Yahoo của phiên vừa qua đã chốt (collector bỏ nến của ngày hiện tại)
SCHEDULE_HOUR = 0
SCHEDULE_MINUTE = 30
SCHEDULE_DAYS = "tue-sat"

# ---- Căn chỉnh point-in-time cho 21 feature (khớp module-3/final/config/data.yaml) ----
FEATURE_START = "2003-01-01"
# Phiên sàn không chốt giá nhưng Yahoo vẫn ghi một dòng
DROP_SESSIONS = ("2006-09-04", "2007-01-02", "2023-11-23", "2025-07-04")
# cột panel -> (bảng thô, khoá trong bảng, lag ngày lịch). Thứ tự = thứ tự cột gold_daily.csv của M3.
PANEL_SOURCES: dict[str, tuple[str, str, int]] = {
    "gold_price": ("market", "gold", 0),
    "silver": ("market", "silver", 1),
    "real_yield": ("macro", "tips_real_yield", 1),
    "nominal_2y": ("macro", "us02y", 1),
    "effr": ("macro", "effr", 1),
    "dxy": ("market", "dxy", 1),
    "breakeven": ("macro", "breakeven_10y", 1),
    "oil": ("market", "oil", 1),
    "sp500": ("market", "sp500", 1),
    "gpr": ("gpr", "gprd", 1),
    "gpr_threat": ("gpr", "gprd_threat", 1),
    "gpr_act": ("gpr", "gprd_act", 1),
    "gld_tonnes": ("macro", "gld_tonnes", 1),
    "cftc_net": ("macro", "cftc_net", 7),
}
LATE_START_COLUMNS = ("gld_tonnes",)  # GLD ra mắt 11/2004: được trống trước giá trị đầu tiên

# ---- Quality gate ----
# Tuổi tối đa (ngày) của quan sát mới nhất so với phiên cuối; quá hạn => nguồn đã ngừng/trễ
DEFAULT_MAX_STALE_DAYS = 7
SOURCE_MAX_STALE_DAYS: dict[str, int] = {"gpr": 14, "gpr_threat": 14, "gpr_act": 14, "cftc_net": 16}
RANGE_CHECKS = {
    "gold_price": (250, 10000),
    "real_yield": (-3.0, 10.0),
    "nominal_2y": (-1.0, 15.0),
}

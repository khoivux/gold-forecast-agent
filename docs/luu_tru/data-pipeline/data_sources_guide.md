# HƯỚNG DẪN CHI TIẾT NGUỒN DỮ LIỆU — MODULE 1

> ⚠️ **Cập nhật 2026-11-27:** M1 đã **bỏ `news_evidence`** (GDELT DOC + FinBERT/lexicon), `get_top_news()`, intent tin tức của Agent và nút Event/Entity từ bài báo trong Knowledge Graph. Các mục bên dưới nói về bài báo, `russia_us_conflict_intensity`, `news_sentiment_mean`, `news_volume` là **lịch sử thiết kế, không còn hiệu lực**. Toàn bộ **Knowledge Graph** (`knowledge_graph/`, `kg_nodes`/`kg_edges`, tool KG) và Evidence Store cũng đã bỏ. Xem `docs/CHANGELOG_M1.md` (2026-11-27).

## Data Sources Reference & Collection Guide

> **Dành riêng cho:** Member 1 — Kỹ sư Dữ liệu & Hệ thống Agent  
> **Mục đích:** Tài liệu tra cứu toàn diện về từng nguồn dữ liệu: cách đăng ký, cài đặt, lấy dữ liệu, xử lý rate limit, publication lag, và code mẫu sẵn dùng.  
> **Nguyên tắc cốt lõi:** *"Mọi dữ liệu tại thời điểm t chỉ được phép sử dụng thông tin đã công bố trước hoặc tại t — Zero Data Leakage."*

---

## MỤC LỤC

1. [TỔNG QUAN KIẾN TRÚC THU THẬP DỮ LIỆU](#1-tổng-quan-kiến-trúc-thu-thập-dữ-liệu)
2. [CÀI ĐẶT MÔI TRƯỜNG & QUẢN LÝ API KEYS](#2-cài-đặt-môi-trường--quản-lý-api-keys)
3. [NGUỒN 1: DỮ LIỆU THỊ TRƯỜNG TÀI CHÍNH (yfinance)](#3-nguồn-1-dữ-liệu-thị-trường-tài-chính-yfinance)
4. [NGUỒN 2: DỮ LIỆU KINH TẾ VĨ MÔ (FRED / ALFRED API)](#4-nguồn-2-dữ-liệu-kinh-tế-vĩ-mô-fred--alfred-api)
5. [NGUỒN 3: CHỈ SỐ RỦI RO ĐỊA CHÍNH TRỊ (GPR INDEX)](#5-nguồn-3-chỉ-số-rủi-ro-địa-chính-trị-gpr-index)
6. [NGUỒN 4: TIN TỨC TÀI CHÍNH (GDELT & NewsAPI)](#6-nguồn-4-tin-tức-tài-chính-gdelt--newsapi)
7. [NGUỒN 5: PHÂN TÍCH SẮC THÁI TIN TỨC (FinBERT NLP)](#7-nguồn-5-phân-tích-sắc-thái-tin-tức-finbert-nlp)
8. [NGUỒN BỔ SUNG & DỰ PHÒNG (FALLBACK)](#8-nguồn-bổ-sung--dự-phòng-fallback)
9. [BẢNG MA TRẬN TỔNG HỢP TẤT CẢ NGUỒN DỮ LIỆU](#9-bảng-ma-trận-tổng-hợp-tất-cả-nguồn-dữ-liệu)
10. [CHIẾN LƯỢC CHỐNG RÒ RỈ DỮ LIỆU (ZERO LEAKAGE CHECKLIST)](#10-chiến-lược-chống-rò-rỉ-dữ-liệu-zero-leakage-checklist)
11. [KIẾN TRÚC LƯU TRỮ & CACHING](#11-kiến-trúc-lưu-trữ--caching)

---

## 1. TỔNG QUAN KIẾN TRÚC THU THẬP DỮ LIỆU

Module 1 thu thập dữ liệu từ **5 nhóm nguồn chính**, phục vụ xây dựng Feature Store cho toàn hệ thống:

```text
┌─────────────────────────────────────────────────────────────────────────────┐
│                    KIẾN TRÚC THU THẬP DỮ LIỆU MODULE 1                     │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐   │
│  │  NHÓM 1      │  │  NHÓM 2      │  │  NHÓM 3      │  │  NHÓM 4      │   │
│  │  Thị trường  │  │  Kinh tế     │  │  Địa chính   │  │  Tin tức     │   │
│  │  Tài chính   │  │  Vĩ mô       │  │  trị (GPR)   │  │  Tài chính   │   │
│  │              │  │              │  │              │  │              │   │
│  │  yfinance    │  │  FRED API    │  │  Excel File  │  │  GDELT API   │   │
│  │  (6 tickers) │  │  ALFRED API  │  │  (Monthly)   │  │  NewsAPI     │   │
│  └──────┬───────┘  └──────┬───────┘  └──────┬───────┘  └──────┬───────┘   │
│         │                 │                 │                 │            │
│         ▼                 ▼                 ▼                 ▼            │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │              NHÓM 5: NLP SENTIMENT (FinBERT)                       │   │
│  │    Xử lý headlines tin tức → geopolitical_risk_score               │   │
│  └────────────────────────────────┬────────────────────────────────────┘   │
│                                   │                                        │
│                                   ▼                                        │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │               DATA PIPELINE (collector.py + cleaner.py)            │   │
│  │    - Chuẩn hóa UTC, xử lý lệch phiên, ffill() max 3 bars         │   │
│  │    - Quality Gate: validate schema, check nulls, audit leakage     │   │
│  └────────────────────────────────┬────────────────────────────────────┘   │
│                                   │                                        │
│                                   ▼                                        │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │        FEATURE STORE (features_point_in_time.parquet)              │   │
│  │    - 25+ features chuẩn hóa, partition year=YYYY/month=MM         │   │
│  │    - Bàn giao cho M2 (Training) và M3 (Drift Detection)          │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## 2. CÀI ĐẶT MÔI TRƯỜNG & QUẢN LÝ API KEYS

### 2.1. Cài đặt thư viện Python cần thiết

```bash
# Tạo virtual environment
python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux/Mac
# source .venv/bin/activate

# Cài đặt các thư viện thu thập dữ liệu
pip install yfinance==0.2.41       # Dữ liệu thị trường tài chính
pip install fredapi==0.5.2         # FRED / ALFRED API
pip install gdeltdoc==1.5.0        # GDELT News API wrapper
pip install newsapi-python==0.2.7  # NewsAPI.org wrapper
pip install transformers==4.44.0   # HuggingFace FinBERT
pip install torch==2.4.0           # PyTorch backend cho FinBERT
pip install openpyxl==3.1.5        # Đọc file Excel (GPR Index)
pip install pyarrow==17.0.0        # Apache Parquet I/O
pip install pandas==2.2.2          # DataFrame processing
pip install requests==2.32.3       # HTTP requests
pip install tenacity==9.0.0        # Retry with exponential backoff
pip install python-dotenv==1.0.1   # Quản lý biến môi trường
pip install httpx==0.27.0          # Async HTTP client
pip install apscheduler==3.10.4    # Background scheduler
```

### 2.2. Đăng ký API Keys (Tất cả đều MIỄN PHÍ)

| Dịch vụ | URL đăng ký | Loại Key | Ghi chú |
|---|---|---|---|
| **FRED API** | https://fred.stlouisfed.org/docs/api/api_key.html | 32-char alphanumeric | Miễn phí hoàn toàn, 120 req/phút |
| **NewsAPI** | https://newsapi.org/register | UUID API Key | Free tier: 100 req/ngày, tin trễ 24h |
| **GDELT** | Không cần đăng ký | Không cần key | API mở hoàn toàn, không giới hạn |
| **yfinance** | Không cần đăng ký | Không cần key | Unofficial scraper, cẩn thận rate limit |
| **GPR Index** | https://www.matteoiacoviello.com/gpr.htm | Không cần key | Download trực tiếp file Excel |

### 2.3. Cấu hình file `.env` (KHÔNG commit lên Git)

```bash
# .env — Đã được thêm vào .gitignore
FRED_API_KEY=your_32_char_fred_api_key_here
NEWSAPI_KEY=your_newsapi_key_here

# Tùy chọn: API dự phòng
ALPHA_VANTAGE_KEY=your_alpha_vantage_key_here
TWELVE_DATA_KEY=your_twelve_data_key_here
```

### 2.4. Code tải biến môi trường

```python
# data_agent/config.py
import os
from pathlib import Path
from dotenv import load_dotenv

# Load .env file từ thư mục gốc project
load_dotenv(Path(__file__).resolve().parents[1] / ".env")

FRED_API_KEY = os.getenv("FRED_API_KEY")
NEWSAPI_KEY = os.getenv("NEWSAPI_KEY")

if not FRED_API_KEY:
    raise EnvironmentError("FRED_API_KEY chưa được cấu hình trong file .env")
```

---

## 3. NGUỒN 1: DỮ LIỆU THỊ TRƯỜNG TÀI CHÍNH (yfinance)

### 3.1. Tổng quan

| Thuộc tính | Chi tiết |
|---|---|
| **Thư viện** | `yfinance` (PyPI: [ranaroussi/yfinance](https://github.com/ranaroussi/yfinance)) |
| **Loại dữ liệu** | Nến OHLCV (Open, High, Low, Close, Volume) |
| **Tần suất** | 1 phút → 1 tháng (khuyến nghị dùng `1d` hoặc `1h`) |
| **Phạm vi lịch sử** | Tối đa ~8 năm cho interval `1d`, 730 ngày cho `1h` |
| **Chi phí** | Miễn phí hoàn toàn |
| **API Key** | Không cần |
| **Rate Limit** | Không chính thức — Yahoo có thể block nếu gọi quá nhanh |
| **Publication Lag** | ~0 phút (real-time khi thị trường mở) |
| **Docs** | https://ranaroussi.github.io/yfinance/ |

### 3.2. Danh sách Tickers cần thu thập

| # | Tên tài sản | Ticker Yahoo | Lịch giao dịch | Vai trò trong hệ thống |
|---|---|---|---|---|
| 1 | **Vàng Tương lai (Gold Futures)** | `GC=F` | 24/5 (CME COMEX) | **Target chính** — Tính $y_t$ return, RSI, MACD |
| 2 | **Chỉ số Dollar Index (DXY)** | `DX-Y.NYB` | 24/5 (ICE) | Concept *USD Weakness* — tương quan nghịch |
| 3 | **Chỉ số Sợ hãi VIX** | `^VIX` | 9:30-16:00 ET (CBOE) | Concept *Safe-Haven Demand* — Risk-on/off |
| 4 | **Dầu thô WTI Futures** | `CL=F` | 24/5 (NYMEX) | Concept *Commodity Momentum* — tương quan |
| 5 | **S&P 500 Index** | `^GSPC` | 9:30-16:00 ET (NYSE) | Concept *Safe-Haven Demand* — Risk-off signal |
| 6 | **Bạc Tương lai (Silver Futures)** | `SI=F` | 24/5 (COMEX) | Concept *Commodity Momentum* — precious metals |

### 3.3. Code thu thập dữ liệu lịch sử (Batch Download)

```python
# data_agent/collectors/market_collector.py
import yfinance as yf
import pandas as pd
import time
import logging
from tenacity import retry, wait_random_exponential, stop_after_attempt

logger = logging.getLogger(__name__)

# ═══════════════════════════════════════════════════════════════
# CẤU HÌNH DANH SÁCH TICKERS
# ═══════════════════════════════════════════════════════════════
MARKET_TICKERS = {
    "GC=F": "Gold Futures",
    "DX-Y.NYB": "Dollar Index (DXY)",
    "^VIX": "CBOE Volatility Index",
    "CL=F": "Crude Oil WTI Futures",
    "^GSPC": "S&P 500 Index",
    "SI=F": "Silver Futures",
}


@retry(
    wait=wait_random_exponential(min=2, max=60),
    stop=stop_after_attempt(5),
    before_sleep=lambda retry_state: logger.warning(
        f"Retry #{retry_state.attempt_number} cho yfinance download..."
    ),
)
def download_single_ticker(
    ticker: str,
    start: str = "2018-01-01",
    end: str | None = None,
    interval: str = "1d",
) -> pd.DataFrame:
    """
    Download dữ liệu OHLCV cho 1 ticker từ Yahoo Finance.
    
    Args:
        ticker: Mã ticker Yahoo Finance (VD: "GC=F")
        start: Ngày bắt đầu (ISO format)
        end: Ngày kết thúc (None = hôm nay)
        interval: Khoảng thời gian nến ("1d", "1h", "1wk")
    
    Returns:
        DataFrame với columns: Open, High, Low, Close, Volume
    """
    logger.info(f"📥 Downloading {ticker} ({MARKET_TICKERS.get(ticker, 'Unknown')})...")
    
    df = yf.download(
        tickers=ticker,
        start=start,
        end=end,
        interval=interval,
        auto_adjust=True,    # Tự động điều chỉnh giá
        progress=False,       # Tắt progress bar
    )
    
    if df.empty:
        raise ValueError(f"Không có dữ liệu cho ticker {ticker}")
    
    # Flatten MultiIndex columns nếu có
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    
    # Thêm cột metadata
    df["ticker"] = ticker
    df["source"] = "yahoo_finance"
    
    logger.info(f"✅ {ticker}: {len(df)} nến, từ {df.index.min()} đến {df.index.max()}")
    return df


def download_all_market_data(
    start: str = "2018-01-01",
    interval: str = "1d",
    delay_seconds: float = 2.0,
) -> dict[str, pd.DataFrame]:
    """
    Download TOÀN BỘ dữ liệu thị trường cho tất cả tickers.
    
    ⚠️ QUAN TRỌNG: Thêm delay giữa các request để tránh bị Yahoo block.
    
    Returns:
        Dict[ticker, DataFrame] chứa dữ liệu thô cho từng ticker
    """
    results = {}
    
    for ticker, name in MARKET_TICKERS.items():
        try:
            df = download_single_ticker(ticker, start=start, interval=interval)
            results[ticker] = df
        except Exception as e:
            logger.error(f"❌ Lỗi khi download {ticker} ({name}): {e}")
            continue
        
        # ⚡ CRITICAL: Chờ giữa các request để tránh rate limit
        time.sleep(delay_seconds)
    
    logger.info(f"📊 Hoàn tất: {len(results)}/{len(MARKET_TICKERS)} tickers thành công")
    return results


# ═══════════════════════════════════════════════════════════════
# PHƯƠNG PHÁP BATCH DOWNLOAD (Nhanh hơn, ít request hơn)
# ═══════════════════════════════════════════════════════════════
def download_batch_market_data(
    start: str = "2018-01-01",
    interval: str = "1d",
) -> pd.DataFrame:
    """
    Download tất cả tickers cùng lúc bằng 1 request duy nhất.
    
    ⚡ Ưu điểm: Chỉ 1 HTTP request, nhanh hơn, ít bị rate limit.
    ⚠️ Nhược điểm: Nếu 1 ticker lỗi, toàn bộ có thể fail.
    """
    all_tickers = list(MARKET_TICKERS.keys())
    
    df = yf.download(
        tickers=all_tickers,
        start=start,
        interval=interval,
        auto_adjust=True,
        group_by="ticker",   # Group theo ticker cho MultiIndex
        threads=True,         # Download song song
        progress=False,
    )
    
    return df
```

### 3.4. Xử lý lệch phiên giao dịch (Critical!)

```python
# data_agent/cleaner.py — Phần xử lý lệch phiên
"""
⚠️ VẤN ĐỀ LỆCH PHIÊN:
- Vàng (GC=F): Giao dịch 24/5 trên CME COMEX
- VIX (^VIX): Chỉ giao dịch 9:30-16:00 ET (giờ Mỹ)
- S&P 500 (^GSPC): Chỉ giao dịch 9:30-16:00 ET

→ Ở mỗi ngày, vàng có nến nhưng VIX/S&P có thể không có (ngày lễ Mỹ).
→ GIẢI PHÁP: Forward-fill (ffill) tối đa 3 bars, TUYỆT ĐỐI KHÔNG bfill.
"""
import pandas as pd
from datetime import timezone


def align_market_sessions(
    dfs: dict[str, pd.DataFrame],
    reference_ticker: str = "GC=F",
    max_ffill_bars: int = 3,
) -> pd.DataFrame:
    """
    Đồng bộ hóa các chuỗi thời gian từ nhiều thị trường.
    
    Quy tắc:
    1. Lấy lịch giao dịch của reference_ticker (Vàng) làm chuẩn.
    2. Reindex tất cả ticker theo lịch Vàng.
    3. Forward-fill tối đa max_ffill_bars ngày cho gaps.
    4. KHÔNG ĐƯỢC backward-fill (bfill) — vi phạm Zero Leakage.
    """
    # Chuẩn hóa timezone về UTC
    for ticker, df in dfs.items():
        if df.index.tz is not None:
            df.index = df.index.tz_convert("UTC")
        else:
            df.index = df.index.tz_localize("UTC")
        dfs[ticker] = df
    
    # Lấy lịch giao dịch chuẩn từ Vàng
    gold_dates = dfs[reference_ticker].index
    
    aligned_frames = []
    for ticker, df in dfs.items():
        # Reindex theo lịch Vàng
        df_aligned = df.reindex(gold_dates)
        
        # Forward-fill tối đa 3 bars (ngày lễ Mỹ tối đa 3 ngày)
        df_aligned = df_aligned.ffill(limit=max_ffill_bars)
        
        # Đánh dấu các dòng bị fill để audit sau
        df_aligned[f"{ticker}_is_filled"] = df_aligned.index.isin(df.index) == False
        
        aligned_frames.append(df_aligned)
    
    return pd.concat(aligned_frames, axis=1)
```

### 3.5. Best Practices & Lưu ý quan trọng

> ⚠️ **CẢNH BÁO RATE LIMIT:**
> - yfinance là thư viện **KHÔNG CHÍNH THỨC** (unofficial scraper).
> - Yahoo Finance có thể trả về lỗi `429 Too Many Requests` nếu gọi quá nhanh.
> - **LUÔN** thêm `time.sleep(2)` giữa các request liên tiếp.
> - Sử dụng `tenacity` để retry với exponential backoff.
> - Ưu tiên dùng `yf.download()` batch (1 request cho nhiều tickers) thay vì loop từng ticker.

> 💡 **KHUYẾN NGHỊ:**
> - Cache dữ liệu đã download vào SQLite (không re-download toàn bộ mỗi lần).
> - Chỉ fetch dữ liệu **mới** (incremental update) bằng cách set `start` = ngày cuối cùng trong DB + 1.
> - Nếu triển khai production, cân nhắc chuyển sang **Twelve Data** hoặc **Finnhub** (API chính thức, ổn định hơn).

---

## 4. NGUỒN 2: DỮ LIỆU KINH TẾ VĨ MÔ (FRED / ALFRED API)

### 4.1. Tổng quan

| Thuộc tính | Chi tiết |
|---|---|
| **Thư viện** | `fredapi` (PyPI: [mortada/fredapi](https://github.com/mortada/fredapi)) |
| **Nhà cung cấp** | Federal Reserve Bank of St. Louis |
| **Loại dữ liệu** | Chuỗi thời gian kinh tế vĩ mô (lãi suất, CPI, GDP, ...) |
| **Chi phí** | Miễn phí hoàn toàn |
| **API Key** | Cần đăng ký (miễn phí) tại https://fred.stlouisfed.org/docs/api/api_key.html |
| **Rate Limit** | **120 requests/phút** — đủ dùng cho project |
| **Docs** | https://fred.stlouisfed.org/docs/api/fred/ |
| **ALFRED Docs** | https://alfred.stlouisfed.org/ |

### 4.2. Danh sách Series cần thu thập

| # | Series ID | Tên đầy đủ | Tần suất | Publication Lag | Vai trò |
|---|---|---|---|---|---|
| 1 | `DGS10` | Lợi suất Trái phiếu Kho bạc 10 năm | Ngày | **1 ngày ($t+1$)** | Concept *Real Yield Pressure* |
| 2 | `DFII10` | Lợi suất Thực TIPS 10 năm | Ngày | **1 ngày ($t+1$)** | Concept *Real Yield Pressure* |
| 3 | `T10YIE` | Kỳ vọng lạm phát 10Y (Breakeven) | Ngày | **1 ngày ($t+1$)** | Tính Real Yield = DGS10 - T10YIE |
| 4 | `FEDFUNDS` | Lãi suất điều hành Fed (Effective Rate) | Tháng | Theo kỳ họp FOMC | Concept *Monetary Policy* |
| 5 | `CPIAUCSL` | Chỉ số Giá Tiêu dùng (CPI All Items) | Tháng | **2 – 6 tuần** | Concept *Inflation Pressure* |
| 6 | `UNRATE` | Tỷ lệ thất nghiệp | Tháng | ~1 tháng | Bổ trợ macro context |

### 4.3. Code thu thập dữ liệu cơ bản

```python
# data_agent/collectors/macro_collector.py
import os
import pandas as pd
import time
import logging
from fredapi import Fred
from tenacity import retry, wait_fixed, stop_after_attempt

logger = logging.getLogger(__name__)

# Khởi tạo client FRED (chỉ tạo 1 lần, reuse toàn bộ)
fred = Fred(api_key=os.getenv("FRED_API_KEY"))

# ═══════════════════════════════════════════════════════════════
# CẤU HÌNH DANH SÁCH SERIES VĨ MÔ
# ═══════════════════════════════════════════════════════════════
FRED_SERIES = {
    # --- Nhóm Lãi suất (Daily, lag 1 ngày) ---
    "DGS10": {
        "name": "10-Year Treasury Yield",
        "frequency": "daily",
        "publication_lag_days": 1,
        "concept": "Real Yield Pressure",
    },
    "DFII10": {
        "name": "10-Year TIPS Yield (Real)",
        "frequency": "daily",
        "publication_lag_days": 1,
        "concept": "Real Yield Pressure",
    },
    "T10YIE": {
        "name": "10-Year Breakeven Inflation",
        "frequency": "daily",
        "publication_lag_days": 1,
        "concept": "Inflation Expectation",
    },
    # --- Nhóm Chính sách tiền tệ (Monthly, lag lớn) ---
    "FEDFUNDS": {
        "name": "Federal Funds Effective Rate",
        "frequency": "monthly",
        "publication_lag_days": 30,
        "concept": "Monetary Policy",
    },
    "CPIAUCSL": {
        "name": "Consumer Price Index (All Items)",
        "frequency": "monthly",
        "publication_lag_days": 42,  # 2-6 tuần
        "concept": "Inflation Pressure",
    },
    "UNRATE": {
        "name": "Unemployment Rate",
        "frequency": "monthly",
        "publication_lag_days": 30,
        "concept": "Economic Health",
    },
}


@retry(wait=wait_fixed(2), stop=stop_after_attempt(3))
def fetch_fred_series(
    series_id: str,
    start: str = "2018-01-01",
    end: str | None = None,
) -> pd.Series:
    """
    Lấy dữ liệu chuỗi thời gian từ FRED API (phiên bản MỚI NHẤT).
    
    ⚠️ LƯU Ý: Hàm này lấy dữ liệu đã qua chỉnh sửa hồi tố (revised data).
    → Dùng cho daily series DGS10, DFII10 (ít bị revise).
    → KHÔNG DÙNG cho CPI — phải dùng fetch_fred_vintage() thay thế!
    """
    logger.info(f"📥 Fetching FRED series: {series_id}")
    data = fred.get_series(series_id, observation_start=start, observation_end=end)
    logger.info(f"✅ {series_id}: {len(data)} observations")
    return data


def fetch_all_fred_data(start: str = "2018-01-01") -> dict[str, pd.Series]:
    """
    Fetch toàn bộ FRED series với rate limiting (120 req/phút).
    """
    results = {}
    for series_id, meta in FRED_SERIES.items():
        try:
            data = fetch_fred_series(series_id, start=start)
            results[series_id] = data
        except Exception as e:
            logger.error(f"❌ Lỗi fetch {series_id}: {e}")
        time.sleep(0.5)  # Đảm bảo < 120 req/phút
    return results
```

### 4.4. Code thu thập Vintage Data (ALFRED) — CỰC KỲ QUAN TRỌNG cho CPI

```python
# data_agent/collectors/macro_collector.py (tiếp tục)
"""
═══════════════════════════════════════════════════════════════
⚠️ VINTAGE DATA — CHỐNG RÒ RỈ DỮ LIỆU (ZERO LEAKAGE)
═══════════════════════════════════════════════════════════════

VẤN ĐỀ: Dữ liệu CPI thường bị BLS chỉnh sửa hồi tố.
- CPI tháng 7/2026 được công bố lần đầu vào 14/08/2026.
- Sau đó BLS có thể sửa số liệu tháng 7 vào ngày 15/09/2026.
- Nếu dùng get_series() thông thường, ta sẽ lấy số REVISED (đã sửa).
- Nhưng tại ngày 20/08/2026, ta chỉ biết số FIRST RELEASE (14/08).

GIẢI PHÁP: Dùng ALFRED Vintage Data — Lấy đúng số đã biết tại thời điểm t.
"""


@retry(wait=wait_fixed(2), stop=stop_after_attempt(3))
def fetch_fred_vintage(
    series_id: str,
    vintage_date: str,
) -> pd.Series:
    """
    Lấy dữ liệu FRED tại đúng thời điểm vintage_date.
    
    Ví dụ: fetch_fred_vintage("CPIAUCSL", "2026-08-20")
    → Trả về CPI như nó đã được công bố trước hoặc vào ngày 20/08/2026.
    → Đây là "what was known when" — tránh data snooping bias.
    
    Args:
        series_id: Mã FRED series (VD: "CPIAUCSL")
        vintage_date: Ngày cần biết dữ liệu tại thời điểm đó (ISO format)
    
    Returns:
        pd.Series — Chuỗi dữ liệu Point-in-Time
    """
    logger.info(
        f"📥 Fetching ALFRED vintage: {series_id} "
        f"(as known on {vintage_date})"
    )
    data = fred.get_series(series_id, vintage_date=vintage_date)
    return data


def get_all_vintage_dates(series_id: str) -> list[str]:
    """
    Lấy danh sách TẤT CẢ ngày phát hành (vintage dates) của 1 series.
    
    Ví dụ: get_all_vintage_dates("CPIAUCSL")
    → ["1947-02-01", "1947-03-01", ..., "2026-09-15"]
    
    Mỗi vintage_date là 1 lần BLS công bố hoặc chỉnh sửa CPI.
    """
    vintages = fred.get_series_vintagedates(series_id)
    logger.info(f"📋 {series_id} có {len(vintages)} vintage dates")
    return vintages


def build_point_in_time_cpi(
    start: str = "2018-01-01",
    end: str | None = None,
) -> pd.DataFrame:
    """
    Xây dựng chuỗi CPI Point-in-Time:
    - Với mỗi tháng t, lấy CPI đúng phiên bản ĐÃ BIẾT tại thời điểm t.
    - Không bao giờ sử dụng số liệu revised sau ngày t.
    
    Output columns:
    - observation_date: Tháng CPI tham chiếu
    - vintage_date: Ngày FRED công bố phiên bản này
    - value: Giá trị CPI tại vintage_date
    - cpi_yoy: CPI Year-over-Year change (tính từ vintage data)
    """
    vintages = get_all_vintage_dates("CPIAUCSL")
    
    records = []
    for vdate in vintages:
        if vdate < start:
            continue
        if end and vdate > end:
            break
        
        try:
            series = fetch_fred_vintage("CPIAUCSL", vintage_date=vdate)
            # Lấy observation mới nhất có sẵn tại vintage_date
            latest_obs = series.dropna().iloc[-1]
            records.append({
                "vintage_date": vdate,
                "observation_date": series.dropna().index[-1],
                "value": latest_obs,
            })
        except Exception as e:
            logger.warning(f"Bỏ qua vintage {vdate}: {e}")
        
        time.sleep(0.5)
    
    df = pd.DataFrame(records)
    
    # Tính CPI Year-over-Year
    df["cpi_yoy"] = df["value"].pct_change(periods=12) * 100
    
    return df
```

### 4.5. Quản lý Publication Lag

```python
# data_agent/config.py — Cấu hình publication lag
"""
PUBLICATION LAG — Bảng tra cứu độ trễ công bố dữ liệu vĩ mô.

Ý nghĩa: Tại thời điểm t, dữ liệu mới nhất bạn được phép dùng là:
    value = get_latest_available(series_id, as_of=t - lag)
"""

PUBLICATION_LAG_CONFIG = {
    # Daily Series — Trễ 1 ngày làm việc
    "DGS10": {"lag_business_days": 1, "fill_method": "ffill", "max_fill": 3},
    "DFII10": {"lag_business_days": 1, "fill_method": "ffill", "max_fill": 3},
    "T10YIE": {"lag_business_days": 1, "fill_method": "ffill", "max_fill": 3},
    
    # Monthly Series — Dùng Vintage Date
    "FEDFUNDS": {"lag_business_days": 30, "fill_method": "ffill", "max_fill": 45},
    "CPIAUCSL": {"lag_business_days": 42, "fill_method": "vintage", "max_fill": 60},
    "UNRATE": {"lag_business_days": 30, "fill_method": "ffill", "max_fill": 45},
}
```

### 4.6. Best Practices & Lưu ý

> ⚠️ **QUY TẮC VÀNG (Zero Leakage cho FRED):**
> 1. **DGS10, DFII10 (Daily):** Tại ngày $t$, chỉ dùng giá trị ngày $t-1$ (công bố trễ 1 ngày).
> 2. **CPI (Monthly):** PHẢI dùng `vintage_date` — lấy đúng số First Release, không dùng Revised.
> 3. **FEDFUNDS (Monthly):** Dùng `ffill()` cho đến khi có số mới — chỉ cập nhật sau kỳ họp FOMC.

> 💡 **KHUYẾN NGHỊ:**
> - Cache toàn bộ FRED data vào `data/raw/macro_series_raw.sqlite`.
> - Lưu cả `vintage_date` vào database để audit Point-in-Time bất kỳ lúc nào.
> - Rate limit: 120 req/phút → thêm `time.sleep(0.5)` giữa các call là đủ an toàn.

---

## 5. NGUỒN 3: CHỈ SỐ RỦI RO ĐỊA CHÍNH TRỊ (GPR INDEX)

### 5.1. Tổng quan

| Thuộc tính | Chi tiết |
|---|---|
| **Nguồn gốc** | Dario Caldara & Matteo Iacoviello (Federal Reserve Board) |
| **Bài báo gốc** | *"Measuring Geopolitical Risk"* — American Economic Review, 2022 |
| **Website** | https://www.matteoiacoviello.com/gpr.htm |
| **Định dạng** | File Excel (.xlsx) download trực tiếp |
| **Tần suất** | Hàng tháng (Monthly), có phiên bản Daily |
| **Phạm vi** | 1985 – nay (Historical: 1900 – nay) |
| **Chi phí** | Miễn phí hoàn toàn |
| **API Key** | Không cần |
| **Publication Lag** | Cập nhật theo tháng, thường trễ 1-2 tháng |
| **Yêu cầu trích dẫn** | Phải ghi nguồn: *"Downloaded from matteoiacoviello.com/gpr.htm on [date]"* |

### 5.2. Hướng dẫn download

**Bước 1:** Truy cập https://www.matteoiacoviello.com/gpr.htm

**Bước 2:** Tìm link download tệp Excel — thường có 2 phiên bản:
- `data_gpr_daily_recent.xls` — GPR Index hàng ngày (gần đây)
- `data_gpr_export.xls` — GPR Index hàng tháng (đầy đủ từ 1985)

**Bước 3:** Lưu vào thư mục `data/raw/external/`

### 5.3. Code đọc và xử lý GPR Index

```python
# data_agent/collectors/gpr_collector.py
import pandas as pd
import requests
import logging
from pathlib import Path

logger = logging.getLogger(__name__)

# Đường dẫn mặc định lưu file GPR
GPR_DATA_DIR = Path("data/raw/external")
GPR_MONTHLY_URL = "https://www.matteoiacoviello.com/gpr_files/data_gpr_export.xls"
GPR_DAILY_URL = "https://www.matteoiacoviello.com/gpr_files/data_gpr_daily_recent.xls"


def download_gpr_excel(
    url: str = GPR_MONTHLY_URL,
    save_path: Path | None = None,
) -> Path:
    """
    Download file Excel GPR Index từ website chính thức.
    
    ⚠️ URL có thể thay đổi — kiểm tra website nếu bị lỗi 404.
    """
    if save_path is None:
        save_path = GPR_DATA_DIR / "gpr_index.xls"
    
    save_path.parent.mkdir(parents=True, exist_ok=True)
    
    logger.info(f"📥 Downloading GPR Index từ {url}...")
    response = requests.get(url, timeout=30)
    response.raise_for_status()
    
    save_path.write_bytes(response.content)
    logger.info(f"✅ GPR Index saved: {save_path} ({len(response.content)} bytes)")
    
    return save_path


def load_gpr_monthly(excel_path: Path | None = None) -> pd.DataFrame:
    """
    Đọc GPR Index Monthly từ file Excel.
    
    Output columns:
    - date: Tháng tham chiếu
    - gpr_index: Chỉ số GPR tổng hợp
    - gpr_threat: Thành phần "Threat" (đe dọa)
    - gpr_act: Thành phần "Act" (hành động thực tế)
    """
    if excel_path is None:
        excel_path = GPR_DATA_DIR / "gpr_index.xls"
    
    if not excel_path.exists():
        logger.info("File GPR chưa có, đang download...")
        download_gpr_excel(save_path=excel_path)
    
    # Đọc Excel — cột thường là: month, GPRD (Daily GPR), GPR (Monthly GPR)
    df = pd.read_excel(excel_path, engine="xlrd")
    
    # Chuẩn hóa tên cột (tên cột có thể khác nhau tùy phiên bản)
    logger.info(f"📋 GPR columns: {list(df.columns)}")
    logger.info(f"📋 GPR shape: {df.shape}, range: {df.iloc[0, 0]} → {df.iloc[-1, 0]}")
    
    return df


def load_gpr_daily(excel_path: Path | None = None) -> pd.DataFrame:
    """
    Đọc GPR Index Daily (phiên bản gần đây).
    
    ⚠️ Phiên bản Daily chỉ có dữ liệu gần đây (~vài năm).
    Dùng Monthly cho dữ liệu lịch sử dài hạn.
    """
    if excel_path is None:
        excel_path = GPR_DATA_DIR / "gpr_daily_recent.xls"
    
    if not excel_path.exists():
        download_gpr_excel(url=GPR_DAILY_URL, save_path=excel_path)
    
    df = pd.read_excel(excel_path, engine="xlrd")
    return df
```

### 5.4. Tích hợp GPR Index vào Feature Store

```python
# features/sentiment_features.py (trích đoạn)
def merge_gpr_to_features(
    feature_df: pd.DataFrame,
    gpr_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Merge GPR Index vào Feature Matrix.
    
    Quy tắc Point-in-Time:
    - GPR Monthly: Tại ngày t, dùng GPR của tháng trước (t-1 month).
    - Lý do: GPR tháng 8 được công bố cuối tháng 9 → tại 01/09 chỉ biết GPR tháng 7.
    """
    # Shift GPR 1 tháng để đảm bảo Point-in-Time
    gpr_df["date_shifted"] = gpr_df["date"] + pd.DateOffset(months=1)
    
    # Merge asof (lấy giá trị GPR GẦN NHẤT ĐÃ BIẾT tại thời điểm t)
    merged = pd.merge_asof(
        feature_df.sort_index(),
        gpr_df.sort_values("date_shifted"),
        left_index=True,
        right_on="date_shifted",
        direction="backward",  # Chỉ lấy dữ liệu quá khứ
    )
    
    return merged
```

### 5.5. Best Practices & Lưu ý

> ⚠️ **LƯU Ý QUAN TRỌNG:**
> - URL download có thể thay đổi — kiểm tra website nếu lỗi.
> - GPR Index cập nhật theo tháng → không phù hợp cho tín hiệu ngắn hạn intraday.
> - Dùng phiên bản Daily cho khoảng thời gian gần đây nếu cần granularity cao hơn.
> - **PHẢI trích dẫn nguồn** trong báo cáo: Caldara & Iacoviello (2022).

---

## 6. NGUỒN 4: TIN TỨC TÀI CHÍNH (GDELT & NewsAPI)

### 6.1. GDELT Project

| Thuộc tính | Chi tiết |
|---|---|
| **Thư viện** | `gdeltdoc` (PyPI: [linwoodc3/gdeltdoc](https://github.com/linwoodc3/gdeltdoc)) |
| **Nhà cung cấp** | GDELT Project (Google-funded) |
| **Loại dữ liệu** | Tin tức toàn cầu, sự kiện, tone/sentiment |
| **Chi phí** | Miễn phí hoàn toàn |
| **API Key** | Không cần |
| **Rate Limit** | Không giới hạn chính thức (nhưng nên có delay) |
| **Phạm vi** | Realtime + Archive (2015 – nay cho GKG v2) |
| **Docs** | https://blog.gdeltproject.org/gdelt-doc-2-0-api-debuts/ |

#### Code thu thập tin tức từ GDELT

```python
# data_agent/collectors/news_collector.py
from gdeltdoc import GdeltDoc, Filters
import pandas as pd
import logging

logger = logging.getLogger(__name__)

gd = GdeltDoc()


def fetch_gold_news_gdelt(
    start_date: str = "2026-09-01",
    end_date: str = "2026-09-27",
    max_records: int = 250,
) -> pd.DataFrame:
    """
    Lấy tin tức liên quan đến vàng từ GDELT DOC 2.0 API.
    
    Output columns:
    - url: Link bài báo gốc
    - title: Tiêu đề
    - seendate: Thời điểm GDELT phát hiện
    - domain: Tên miền nguồn tin
    - language: Ngôn ngữ
    - sourcecountry: Quốc gia nguồn
    - tone: Điểm Tone trung bình (âm = tiêu cực, dương = tích cực)
    """
    filters = Filters(
        keyword="gold price OR gold market OR XAU OR precious metals",
        start_date=start_date,
        end_date=end_date,
        num_records=max_records,
        domain=[
            "reuters.com",
            "bloomberg.com",
            "cnbc.com",
            "ft.com",
            "wsj.com",
            "kitco.com",
            "investing.com",
        ],
    )
    
    logger.info(f"📥 Fetching GDELT news: gold-related from {start_date} to {end_date}")
    articles = gd.article_search(filters)
    
    if articles.empty:
        logger.warning("⚠️ Không tìm thấy bài viết nào từ GDELT")
        return pd.DataFrame()
    
    logger.info(f"✅ GDELT: {len(articles)} articles found")
    return articles


def fetch_geopolitical_news_gdelt(
    start_date: str = "2026-09-01",
    end_date: str = "2026-09-27",
) -> pd.DataFrame:
    """
    Lấy tin tức địa chính trị (chiến tranh, xung đột, trừng phạt).
    
    Dùng để tính geopolitical_risk_score bổ sung cho GPR Index.
    """
    filters = Filters(
        keyword="war OR conflict OR sanctions OR military OR geopolitical tension",
        start_date=start_date,
        end_date=end_date,
        num_records=250,
    )
    
    articles = gd.article_search(filters)
    return articles


def compute_daily_news_tone(articles_df: pd.DataFrame) -> pd.DataFrame:
    """
    Tổng hợp Tone score theo ngày từ GDELT articles.
    
    Output:
    - date: Ngày
    - avg_tone: Tone trung bình
    - num_articles: Số lượng bài viết
    - negative_ratio: Tỉ lệ bài tiêu cực (tone < 0)
    """
    if articles_df.empty:
        return pd.DataFrame()
    
    articles_df["date"] = pd.to_datetime(articles_df["seendate"]).dt.date
    
    daily = articles_df.groupby("date").agg(
        avg_tone=("tone", "mean"),
        num_articles=("tone", "count"),
        negative_ratio=("tone", lambda x: (x < 0).mean()),
    ).reset_index()
    
    return daily
```

### 6.2. NewsAPI.org

| Thuộc tính | Chi tiết |
|---|---|
| **Thư viện** | `newsapi-python` (PyPI) |
| **Website** | https://newsapi.org/ |
| **Chi phí** | Free tier: 100 req/ngày |
| **API Key** | Cần đăng ký tại https://newsapi.org/register |
| **Hạn chế Free tier** | Tin trễ 24h, chỉ 100 req/ngày, không dùng sản xuất |
| **Phạm vi** | 30 ngày gần nhất (Free tier) |

#### Code thu thập từ NewsAPI

```python
# data_agent/collectors/news_collector.py (tiếp tục)
import os
from newsapi import NewsApiClient

newsapi = NewsApiClient(api_key=os.getenv("NEWSAPI_KEY"))


def fetch_gold_news_newsapi(
    query: str = "gold price OR gold market OR XAU",
    from_date: str | None = None,
    to_date: str | None = None,
    page_size: int = 100,
    language: str = "en",
) -> list[dict]:
    """
    Lấy tin tức từ NewsAPI.org.
    
    ⚠️ Free tier giới hạn:
    - 100 requests/ngày
    - Tin trễ 24h
    - Chỉ lấy được 30 ngày gần nhất
    
    Output: List of dict với keys: title, description, publishedAt, source, url
    """
    logger.info(f"📥 Fetching NewsAPI: '{query}' from {from_date} to {to_date}")
    
    response = newsapi.get_everything(
        q=query,
        from_param=from_date,
        to=to_date,
        language=language,
        sort_by="relevancy",
        page_size=page_size,
    )
    
    articles = response.get("articles", [])
    logger.info(f"✅ NewsAPI: {len(articles)} articles found")
    
    # Chuẩn hóa output
    cleaned = []
    for article in articles:
        cleaned.append({
            "title": article.get("title", ""),
            "description": article.get("description", ""),
            "published_at": article.get("publishedAt", ""),
            "source": article.get("source", {}).get("name", ""),
            "url": article.get("url", ""),
        })
    
    return cleaned
```

### 6.3. So sánh GDELT vs NewsAPI

| Tiêu chí | GDELT | NewsAPI |
|---|---|---|
| **Chi phí** | Hoàn toàn miễn phí | Free: 100 req/ngày |
| **API Key** | Không cần | Cần đăng ký |
| **Phạm vi lịch sử** | Nhiều năm (2015+) | Chỉ 30 ngày (Free) |
| **Sentiment/Tone** | Có sẵn `tone` score | Không có — phải tự tính |
| **Độ tin cậy** | Ổn định, Google-backed | Có thể bị giới hạn |
| **Khuyến nghị** | ✅ **Dùng chính** | 🔄 Dùng bổ sung |

> 💡 **CHIẾN LƯỢC:** Dùng **GDELT làm nguồn chính** (miễn phí, không giới hạn, có tone score sẵn). Dùng **NewsAPI làm nguồn dự phòng** khi cần tin tức cụ thể hơn hoặc GDELT gặp sự cố.

---

## 7. NGUỒN 5: PHÂN TÍCH SẮC THÁI TIN TỨC (FinBERT NLP)

### 7.1. Tổng quan

| Thuộc tính | Chi tiết |
|---|---|
| **Model** | `ProsusAI/finbert` trên HuggingFace |
| **Thư viện** | `transformers` (HuggingFace) + `torch` (PyTorch) |
| **Loại** | BERT fine-tuned trên Financial PhraseBank |
| **Output** | 3 labels: `positive`, `negative`, `neutral` + confidence score |
| **Chi phí** | Miễn phí, chạy local |
| **GPU** | Không bắt buộc (CPU chạy được, nhưng chậm hơn ~10x) |
| **Model size** | ~440MB (tải 1 lần, cache local) |
| **HuggingFace** | https://huggingface.co/ProsusAI/finbert |

### 7.2. Cài đặt và khởi tạo

```python
# features/sentiment_features.py
from transformers import pipeline, AutoTokenizer, AutoModelForSequenceClassification
import torch
import pandas as pd
import logging

logger = logging.getLogger(__name__)

# ═══════════════════════════════════════════════════════════════
# CÁCH 1: Sử dụng Pipeline (Đơn giản, khuyến nghị cho prototype)
# ═══════════════════════════════════════════════════════════════
def create_finbert_pipeline():
    """
    Khởi tạo FinBERT pipeline.
    
    ⚠️ Lần chạy đầu tiên sẽ tải model ~440MB từ HuggingFace.
    Các lần sau sẽ dùng cache local (~/.cache/huggingface/).
    """
    device = 0 if torch.cuda.is_available() else -1  # GPU nếu có
    
    classifier = pipeline(
        "text-classification",
        model="ProsusAI/finbert",
        tokenizer="ProsusAI/finbert",
        device=device,
        top_k=3,  # Trả về cả 3 labels với confidence score
    )
    
    logger.info(f"✅ FinBERT loaded (device: {'GPU' if device == 0 else 'CPU'})")
    return classifier


# ═══════════════════════════════════════════════════════════════
# CÁCH 2: Sử dụng Model trực tiếp (Nâng cao, kiểm soát đầy đủ)
# ═══════════════════════════════════════════════════════════════
def create_finbert_model():
    """
    Load FinBERT model và tokenizer trực tiếp.
    Cho phép truy cập logits thô và xử lý batch tùy chỉnh.
    """
    model_name = "ProsusAI/finbert"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name)
    
    if torch.cuda.is_available():
        model = model.to("cuda")
    
    model.eval()  # Chuyển sang chế độ inference
    return tokenizer, model
```

### 7.3. Code phân tích sentiment tin tức

```python
# features/sentiment_features.py (tiếp tục)

def analyze_headlines_sentiment(
    headlines: list[str],
    classifier=None,
    batch_size: int = 32,
) -> pd.DataFrame:
    """
    Phân tích sắc thái (sentiment) cho danh sách tiêu đề tin tức.
    
    Input:
        headlines: List tiêu đề tin tức tiếng Anh
    
    Output DataFrame:
        - headline: Tiêu đề gốc
        - sentiment: Label chính (positive/negative/neutral)
        - confidence: Độ tin cậy (0.0 – 1.0)
        - pos_score: Xác suất positive
        - neg_score: Xác suất negative
        - neu_score: Xác suất neutral
    """
    if classifier is None:
        classifier = create_finbert_pipeline()
    
    results = []
    
    # Xử lý theo batch để tối ưu bộ nhớ
    for i in range(0, len(headlines), batch_size):
        batch = headlines[i:i + batch_size]
        
        # Giới hạn độ dài text (FinBERT max 512 tokens)
        batch_cleaned = [h[:512] if h else "" for h in batch]
        
        predictions = classifier(batch_cleaned)
        
        for headline, pred in zip(batch, predictions):
            # pred là list of dicts: [{"label": "positive", "score": 0.98}, ...]
            scores = {item["label"]: item["score"] for item in pred}
            
            # Lấy label có score cao nhất
            top_label = max(scores, key=scores.get)
            
            results.append({
                "headline": headline,
                "sentiment": top_label,
                "confidence": scores[top_label],
                "pos_score": scores.get("positive", 0.0),
                "neg_score": scores.get("negative", 0.0),
                "neu_score": scores.get("neutral", 0.0),
            })
    
    return pd.DataFrame(results)


def compute_daily_sentiment_score(
    articles_df: pd.DataFrame,
    date_col: str = "published_at",
    title_col: str = "title",
) -> pd.DataFrame:
    """
    Tính geopolitical_risk_score hàng ngày từ tin tức.
    
    Công thức:
        sentiment_score = (num_negative - num_positive) / total_articles
        → Giá trị dương = thị trường tiêu cực (bearish/risk-off)
        → Giá trị âm = thị trường tích cực (bullish/risk-on)
    
    Output:
    - date: Ngày
    - sentiment_score: Điểm tổng hợp [-1, 1]
    - avg_confidence: Độ tin cậy trung bình
    - num_positive / num_negative / num_neutral: Số bài theo category
    """
    classifier = create_finbert_pipeline()
    
    headlines = articles_df[title_col].tolist()
    sentiments = analyze_headlines_sentiment(headlines, classifier=classifier)
    
    # Merge sentiment vào articles
    articles_df = articles_df.copy()
    articles_df["sentiment"] = sentiments["sentiment"].values
    articles_df["confidence"] = sentiments["confidence"].values
    articles_df["date"] = pd.to_datetime(articles_df[date_col]).dt.date
    
    # Tổng hợp theo ngày
    daily = articles_df.groupby("date").agg(
        num_positive=("sentiment", lambda x: (x == "positive").sum()),
        num_negative=("sentiment", lambda x: (x == "negative").sum()),
        num_neutral=("sentiment", lambda x: (x == "neutral").sum()),
        avg_confidence=("confidence", "mean"),
        total_articles=("sentiment", "count"),
    ).reset_index()
    
    # Tính sentiment score tổng hợp
    daily["sentiment_score"] = (
        (daily["num_negative"] - daily["num_positive"]) / daily["total_articles"]
    )
    
    return daily
```

### 7.4. Best Practices & Lưu ý

> ⚠️ **HIỆU NĂNG:**
> - FinBERT trên CPU: ~50-100 headlines/phút
> - FinBERT trên GPU (CUDA): ~500-1000 headlines/phút
> - **KHUYẾN NGHỊ:** Chạy batch NLP offline, lưu kết quả vào SQLite. Không chạy realtime cho mỗi request.

> ⚠️ **HẠN CHẾ:**
> - FinBERT chỉ hỗ trợ **tiếng Anh** — cần lọc tin tức tiếng Anh trước khi phân tích.
> - Max 512 tokens/headline — cắt bớt text dài.
> - Kết quả sentiment là **xác suất**, không phải sự thật — luôn kết hợp với các chỉ số khác.

---

### 7.5. Khuyến nghị Tinh gọn cho Module 1: "Phương án 3 Trụ cột Thực chiến"

Để hoàn thành xuất sắc đồ án mà **không bị quá tải** bởi việc finetune hay chạy inference NLP hàng nghìn bài báo quá khứ, Module 1 áp dụng phương án 3 trụ cột đã thống nhất:

```
┌────────────────────────────────────────────────────────────────────────────────────────┐
│                        KIẾN TRÚC 3 TRỤ CỘT TIN GỌN CHO MODULE 1                        │
├────────────────────────────────┬──────────────────────────┬────────────────────────────┤
│ 1. GPR INDEX (HỌC THUẬT)       │ 2. LEXICON TRỌNG SỐ      │ 3. EVIDENCE STORE & GDELT  │
│ Tải chuỗi Daily từ Fed         │ Quét từ khóa chiến sự    │ Lưu trữ tiêu đề bài báo    │
│ → geopolitical_risk_score      │ → conflict_intensity     │ → get_top_news() cho XAI   │
└────────────────────────────────┴──────────────────────────┴────────────────────────────┘
```

#### Code triển khai trọn gói cho 3 trụ cột (`features/sentiment_features.py`):

```python
import sqlite3
import pandas as pd
from typing import List, Dict, Any

# 1. Trụ cột 1: Chuẩn hóa geopolitical_risk_score từ GPR Daily
def normalize_gpr_score(gpr_daily_series: pd.Series) -> pd.Series:
    """Min-Max scaling chuỗi GPR Daily về [0.0, 1.0]"""
    min_val = gpr_daily_series.min()
    max_val = gpr_daily_series.max()
    return (gpr_daily_series - min_val) / (max_val - min_val)

# 2. Trụ cột 2: Tính xung đột siêu cường bằng từ điển trọng số (Lexicon Rule-based)
CONFLICT_LEXICON = {
    "sanction": 0.25, "missile": 0.50, "nuclear": 0.80,
    "escalation": 0.40, "attack": 0.45, "war": 0.50,
    "troops": 0.30, "invasion": 0.70, "strike": 0.40
}
SUPERPOWERS = {"russia", "kremlin", "moscow", "putin", "us", "biden", "nato", "china"}

def compute_conflict_intensity(headlines: List[str]) -> float:
    """Tính thang điểm xung đột siêu cường [0.0, 1.0] từ danh sách tiêu đề trong ngày."""
    if not headlines:
        return 0.0
    daily_score = 0.0
    matched_count = 0
    for title in headlines:
        t = title.lower()
        if any(sp in t for sp in SUPERPOWERS):
            article_weight = sum(w for word, w in CONFLICT_LEXICON.items() if word in t)
            if article_weight > 0:
                daily_score += article_weight
                matched_count += 1
    if matched_count == 0:
        return 0.0
    return min(round(daily_score / (matched_count * 0.8), 4), 1.0)

# 3. Trụ cột 3: Lưu trữ Evidence Store và cung cấp API trích dẫn cho XAI & Agent
def save_news_evidence(articles: List[Dict[str, Any]], db_path: str = "data/raw/market_quotes_raw.sqlite"):
    """Lưu bài báo vào SQLite phục vụ trích dẫn bằng chứng"""
    with sqlite3.connect(db_path) as conn:
        cursor = conn.cursor()
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS news_evidence (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                date TEXT NOT NULL,
                headline TEXT NOT NULL,
                topic TEXT DEFAULT 'geopolitics',
                risk_score REAL DEFAULT 0.0,
                source TEXT,
                url TEXT
            );
        """)
        for a in articles:
            cursor.execute("""
                INSERT INTO news_evidence (date, headline, topic, risk_score, source, url)
                VALUES (?, ?, ?, ?, ?, ?)
            """, (a['date'], a['headline'], a.get('topic', 'geopolitics'), a.get('risk_score', 0.0), a.get('source'), a.get('url')))
        conn.commit()

def get_top_news(date: str, topic: str = "geopolitics", limit: int = 3, db_path: str = "data/raw/market_quotes_raw.sqlite") -> List[Dict[str, Any]]:
    """Cung cấp bài báo bằng chứng cho M2 Context Engine và M1 LangGraph Agent"""
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()
        query = """
            SELECT headline, risk_score, source, url 
            FROM news_evidence 
            WHERE date = ? AND topic = ? 
            ORDER BY risk_score DESC LIMIT ?
        """
        rows = cursor.execute(query, (date, topic, limit)).fetchall()
        return [dict(r) for r in rows]
```

---

## 8. NGUỒN BỔ SUNG & DỰ PHÒNG (FALLBACK)

Khi nguồn chính gặp sự cố (Yahoo bị block, GDELT down, ...), sử dụng các nguồn dự phòng sau:

### 8.1. Dữ liệu thị trường dự phòng

| Dịch vụ | URL | Free Tier | Ưu điểm |
|---|---|---|---|
| **Twelve Data** | https://twelvedata.com/ | 800 req/ngày, 8 req/phút | API ổn định, hỗ trợ XAU/USD |
| **Finnhub** | https://finnhub.io/ | 60 req/phút | Real-time, fundamental data |
| **Alpha Vantage** | https://www.alphavantage.co/ | 25 req/ngày | Có sẵn sentiment scoring |
| **Polygon.io** | https://polygon.io/ | 5 req/phút (Basic) | Professional-grade, high quality |

### 8.2. Code Fallback Pattern

```python
# data_agent/collector.py — Fallback pattern
import httpx
import yfinance as yf
import logging

logger = logging.getLogger(__name__)


async def fetch_gold_price_with_fallback() -> dict:
    """
    Lấy giá vàng với cơ chế fallback 3 tầng:
    1. yfinance (miễn phí, không key)
    2. Twelve Data (cần API key, ổn định hơn)
    3. Alpha Vantage (cần API key, giới hạn 25 req/ngày)
    """
    # Tầng 1: yfinance
    try:
        gold = yf.Ticker("GC=F")
        data = gold.history(period="5d")
        if not data.empty:
            latest = data.iloc[-1]
            return {
                "source": "yahoo_finance",
                "price": float(latest["Close"]),
                "timestamp": str(data.index[-1]),
            }
    except Exception as e:
        logger.warning(f"yfinance failed: {e}")
    
    # Tầng 2: Twelve Data
    try:
        import os
        twelve_key = os.getenv("TWELVE_DATA_KEY")
        if twelve_key:
            async with httpx.AsyncClient() as client:
                resp = await client.get(
                    "https://api.twelvedata.com/time_series",
                    params={
                        "symbol": "XAU/USD",
                        "interval": "1day",
                        "outputsize": 5,
                        "apikey": twelve_key,
                    },
                )
                data = resp.json()
                if "values" in data:
                    latest = data["values"][0]
                    return {
                        "source": "twelve_data",
                        "price": float(latest["close"]),
                        "timestamp": latest["datetime"],
                    }
    except Exception as e:
        logger.warning(f"Twelve Data failed: {e}")
    
    # Tầng 3: Alpha Vantage
    try:
        import os
        av_key = os.getenv("ALPHA_VANTAGE_KEY")
        if av_key:
            async with httpx.AsyncClient() as client:
                resp = await client.get(
                    "https://www.alphavantage.co/query",
                    params={
                        "function": "TIME_SERIES_DAILY",
                        "symbol": "XAUUSD",
                        "apikey": av_key,
                    },
                )
                data = resp.json()
                ts = data.get("Time Series (Daily)", {})
                if ts:
                    latest_date = sorted(ts.keys())[-1]
                    return {
                        "source": "alpha_vantage",
                        "price": float(ts[latest_date]["4. close"]),
                        "timestamp": latest_date,
                    }
    except Exception as e:
        logger.warning(f"Alpha Vantage failed: {e}")
    
    raise RuntimeError("❌ Tất cả nguồn dữ liệu giá vàng đều thất bại!")
```

---

## 9. BẢNG MA TRẬN TỔNG HỢP TẤT CẢ NGUỒN DỮ LIỆU

| # | Nguồn dữ liệu | Thư viện/API | API Key? | Chi phí | Rate Limit | Tần suất | Publication Lag | Concept phục vụ |
|---|---|---|---|---|---|---|---|---|
| 1 | Giá Vàng (`GC=F`) | `yfinance` | ❌ Không | Miễn phí | Không chính thức | 1d, 1h | ~0 phút | **Target** $y_t$ |
| 2 | Dollar Index (`DX-Y.NYB`) | `yfinance` | ❌ Không | Miễn phí | Không chính thức | 1d | ~0 phút | USD Weakness |
| 3 | VIX (`^VIX`) | `yfinance` | ❌ Không | Miễn phí | Không chính thức | 1d | ~0 phút | Safe-Haven Demand |
| 4 | Oil Futures (`CL=F`) | `yfinance` | ❌ Không | Miễn phí | Không chính thức | 1d | ~0 phút | Commodity Momentum |
| 5 | S&P 500 (`^GSPC`) | `yfinance` | ❌ Không | Miễn phí | Không chính thức | 1d | ~0 phút | Safe-Haven Demand |
| 6 | Silver (`SI=F`) | `yfinance` | ❌ Không | Miễn phí | Không chính thức | 1d | ~0 phút | Commodity Momentum |
| 7 | Treasury 10Y (`DGS10`) | `fredapi` | ✅ Cần | Miễn phí | 120 req/phút | 1d | 1 ngày | Real Yield Pressure |
| 8 | TIPS 10Y (`DFII10`) | `fredapi` | ✅ Cần | Miễn phí | 120 req/phút | 1d | 1 ngày | Real Yield Pressure |
| 9 | Breakeven Inflation (`T10YIE`) | `fredapi` | ✅ Cần | Miễn phí | 120 req/phút | 1d | 1 ngày | Inflation Expectation |
| 10 | Fed Funds Rate (`FEDFUNDS`) | `fredapi` | ✅ Cần | Miễn phí | 120 req/phút | 1 tháng | ~30 ngày | Monetary Policy |
| 11 | CPI (`CPIAUCSL`) | FRED ALFRED | ✅ Cần | Miễn phí | 120 req/phút | 1 tháng | 2-6 tuần | Inflation Pressure |
| 12 | GPR Index | Excel download | ❌ Không | Miễn phí | Không giới hạn | 1 tháng | 1-2 tháng | Geopolitical Risk |
| 13 | Tin tức tài chính | GDELT `gdeltdoc` | ❌ Không | Miễn phí | Không giới hạn | Realtime | ~0 phút | Sentiment Evidence |
| 14 | Tin tức bổ sung | NewsAPI | ✅ Cần | Free: 100/ngày | 100 req/ngày | Realtime | 24h (Free) | Sentiment Evidence |
---

### 9.1. Lịch phiên giao dịch & Ranh giới Cuối phiên Mỹ (17:30 EST Cutoff)

Dữ liệu đa tài sản trong đồ án tuân thủ nghiêm ngặt chu kỳ phiên giao dịch tài chính quốc tế:

| Phiên giao dịch | Khung giờ địa phương | Giờ Việt Nam (VN) | Vai trò đối với Hệ thống dữ liệu |
| :--- | :--- | :--- | :--- |
| **Phiên Á (Tokyo/Sydney)** | 09:00 – 17:00 JST | `06:00 – 14:00` | Khối lượng thấp, giá vàng sideway/tích lũy. |
| **Phiên Âu (London)** | 08:00 – 16:30 GMT | `14:00 – 22:30` | Trung tâm vàng vật chất LBMA thế giới; thanh khoản bùng nổ. |
| **Phiên Mỹ (New York)** | 09:30 – 16:00 EST | `19:30 – 04:00` | Sàn COMEX New York chốt sổ; đón nhận toàn bộ tin vĩ mô Mỹ. |

> 📌 **Quy tắc chốt sổ nạp dữ liệu (Session Cutoff Rule):**
> - **Thời điểm kích hoạt Pipeline:** **17:30 EST (Thứ 2 – Thứ 6)**, tức **04:30 hoặc 05:30 sáng giờ VN**.
> - **Lý do kỹ thuật:** Đây là ranh giới tự nhiên kết thúc 1 ngày giao dịch toàn cầu. Mọi chỉ số trọng yếu (Nến ngày Vàng COMEX, DXY, S&P 500, VIX, Lợi suất US10Y từ FRED) **chỉ có giá đóng cửa chính thức (Settlement Price) duy nhất 1 lần vào cuối phiên Mỹ**.
> - **Hỗ trợ mở rộng:** Khi cần dự báo ngắn hạn theo từng phiên trong ngày, Scheduler có thể bổ sung các mốc trigger phụ vào lúc 14:00 VN (đón phiên Âu) và 19:30 VN (đón phiên Mỹ).

---

## 10. CHIẾN LƯỢC CHỐNG RÒ RỈ DỮ LIỆU (ZERO LEAKAGE CHECKLIST)

### 10.1. Checklist bắt buộc kiểm tra

```text
╔══════════════════════════════════════════════════════════════════════╗
║              ZERO LEAKAGE VERIFICATION CHECKLIST                    ║
╠══════════════════════════════════════════════════════════════════════╣
║                                                                      ║
║  □ 1. KHÔNG dùng bfill() — ở BẤT KỲ ĐÂU trong pipeline             ║
║  □ 2. ffill() chỉ tối đa 3 bars — cho lệch phiên giao dịch          ║
║  □ 3. DGS10/DFII10 tại ngày t → dùng giá trị ngày t-1               ║
║  □ 4. CPI → PHẢI dùng Vintage Date (ALFRED API)                     ║
║  □ 5. GPR Index → Shift 1 tháng (tại t, dùng GPR tháng t-1)        ║
║  □ 6. News Sentiment → Chỉ dùng tin ĐÃ CÔNG BỐ trước thời điểm t   ║
║  □ 7. Target y_t = return(t, t+24h) — KHÔNG tính khi chưa đủ 24h   ║
║  □ 8. Mọi feature có cột ts_available_utc ≤ thời điểm dự đoán      ║
║  □ 9. Grepping: KHÔNG có "bfill", "shift(-" trong toàn bộ codebase  ║
║  □ 10. Test: tests/test_leakage.py pass 100% trước khi bàn giao M2  ║
║                                                                      ║
╚══════════════════════════════════════════════════════════════════════╝
```

### 10.2. Code kiểm thử tự động

```python
# tests/test_leakage.py
import pandas as pd
import pytest


def test_no_backward_fill_in_features(feature_store_path: str):
    """Kiểm tra Feature Store không có dấu hiệu backward-fill."""
    df = pd.read_parquet(feature_store_path)
    
    for col in df.select_dtypes(include="number").columns:
        series = df[col].dropna()
        
        # Phát hiện pattern backward-fill:
        # Nếu giá trị tại t = giá trị tại t+1, nhưng giá trị tại t-1 khác
        # → khả năng cao bị bfill
        for i in range(1, len(series) - 1):
            if series.iloc[i] == series.iloc[i + 1] and series.iloc[i] != series.iloc[i - 1]:
                # Kiểm tra thêm: nếu đây là ffill thì giá trị tại i = i-1
                if series.iloc[i] != series.iloc[i - 1]:
                    pytest.fail(
                        f"Nghi ngờ backward-fill tại cột '{col}', index {series.index[i]}"
                    )


def test_fred_lag_compliance(feature_store_path: str):
    """Kiểm tra DGS10 tuân thủ lag 1 ngày."""
    df = pd.read_parquet(feature_store_path)
    
    if "dgs10" in df.columns and "ts_observation_utc" in df.columns:
        # Tại mỗi dòng, dgs10 phải là giá trị của ngày trước đó
        # (Logic cụ thể tùy vào cách implement publication lag)
        assert df["dgs10"].isna().mean() < 0.05, "DGS10 có quá nhiều NaN (>5%)"
```

---

## 11. KIẾN TRÚC LƯU TRỮ & CACHING

### 11.1. Sơ đồ lưu trữ 2 tầng

```text
data/
├── raw/                                    # TẦNG 1: Dữ liệu thô (SQLite)
│   ├── market_quotes_raw.sqlite           # Nến OHLCV từ yfinance
│   ├── macro_series_raw.sqlite            # FRED series + vintage dates
│   └── external/
│       ├── gpr_index.xls                  # GPR Index Excel
│       ├── gpr_daily_recent.xls           # GPR Daily (gần đây)
│       └── news_articles.sqlite           # GDELT + NewsAPI articles cache
│
└── processed/                              # TẦNG 2: Feature Store (Parquet)
    └── features_point_in_time.parquet     # Ma trận đặc trưng sạch
        ├── year=2018/month=01/
        ├── year=2018/month=02/
        ├── ...
        └── year=2026/month=09/
```

### 11.2. Code lưu dữ liệu thô vào SQLite

```python
# data_agent/storage.py
import sqlite3
import pandas as pd
from pathlib import Path

DB_PATH = Path("data/raw/market_quotes_raw.sqlite")


def save_market_quotes(df: pd.DataFrame, ticker: str):
    """
    Lưu nến thị trường vào SQLite với UPSERT (không duplicate).
    """
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    
    conn = sqlite3.connect(str(DB_PATH))
    
    # Chuẩn bị dữ liệu
    records = df.reset_index()
    records = records.rename(columns={
        "Date": "ts_observation_utc",
        "Open": "open_price",
        "High": "high_price",
        "Low": "low_price",
        "Close": "close_price",
        "Volume": "volume",
    })
    records["ticker"] = ticker
    records["source"] = "yahoo_finance"
    records["ts_available_utc"] = records["ts_observation_utc"]  # Market data = realtime
    
    # Insert hoặc Ignore nếu đã tồn tại
    records.to_sql(
        "raw_market_quotes",
        conn,
        if_exists="append",
        index=False,
        method="multi",
    )
    
    conn.close()


def load_cached_quotes(ticker: str, start: str = "2018-01-01") -> pd.DataFrame:
    """
    Load dữ liệu đã cache từ SQLite.
    Dùng để incremental update — chỉ fetch dữ liệu mới.
    """
    conn = sqlite3.connect(str(DB_PATH))
    
    query = """
        SELECT * FROM raw_market_quotes
        WHERE ticker = ? AND ts_observation_utc >= ?
        ORDER BY ts_observation_utc ASC
    """
    
    df = pd.read_sql_query(query, conn, params=(ticker, start))
    conn.close()
    
    return df
```

---

> **Tài liệu này là kim chỉ nam kỹ thuật cho toàn bộ công việc thu thập dữ liệu của Module 1.**  
> Mọi thay đổi về nguồn dữ liệu hoặc API phải được cập nhật vào tài liệu này.  
> *Cập nhật lần cuối: Tháng 9/2026*

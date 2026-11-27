# ĐẶC TẢ KỸ THUẬT VÀ HƯỚNG DẪN TRIỂN KHAI MODULE 1

> ⚠️ **Cập nhật 2026-11-27:** M1 đã **bỏ `news_evidence`** (GDELT DOC + FinBERT/lexicon), `get_top_news()`, intent tin tức của Agent và nút Event/Entity từ bài báo trong Knowledge Graph. Các mục bên dưới nói về bài báo, `russia_us_conflict_intensity`, `news_sentiment_mean`, `news_volume` là **lịch sử thiết kế, không còn hiệu lực**. Toàn bộ **Knowledge Graph** (`knowledge_graph/`, `kg_nodes`/`kg_edges`, tool KG) và Evidence Store cũng đã bỏ. Xem `docs/CHANGELOG_M1.md` (2026-11-27).

## Hạ tầng Dữ liệu, Data Collection Agent, Hệ thống AI Agent (LangGraph) & Giao diện Người dùng

> **Dành riêng cho:** Member 1 — Kỹ sư Dữ liệu & Hệ thống Agent (Data & Agent Platform Engineer)  
> **Trách nhiệm cốt lõi:** Quản trị toàn bộ dòng chảy dữ liệu từ thế giới bên ngoài vào hệ thống, đảm bảo tuyệt đối không rò rỉ dữ liệu (Zero Leakage), điều phối hệ thống Agent thông minh và cung cấp giao diện trực quan cho người dùng cuối.  
> **Branch Git làm việc:** `feat/module-1`

---

## MỤC LỤC

1. [TỔNG QUAN VAI TRÒ & PHẠM VI (MODULE 1 BLUEPRINT)](#1-tổng-quan-vai-trò--phạm-vi-module-1-blueprint)
2. [CẤU TRÚC THƯ MỤC MÃ NGUỒN CỦA MODULE 1](#2-cấu-trúc-thư-mục-mã-nguồn-của-module-1)
3. [HẠ TẦNG DỮ LIỆU & STORAGE SCHEMAS (DATA ENGINEERING)](#3-hạ-tầng-dữ-liệu--storage-schemas-data-engineering)
   - 3.1. Danh mục nguồn dữ liệu & Quản lý Publication Lag
   - 3.2. Lược đồ Cơ sở dữ liệu thô (Trạm 1: SQLite / PostgreSQL)
   - 3.3. Đặc tả Feature Store dạng cột (Trạm 2: Apache Parquet)
   - 3.4. Chốt chặn bảo đảm không rò rỉ dữ liệu (Zero Leakage & Quality Gate)
4. [XÂY DỰNG DATA COLLECTION AGENT (AUTOMATED WORKER)](#4-xây-dựng-data-collection-agent-automated-worker)
   - 4.1. Kiến trúc tác vụ nền bất đồng bộ (Background Scheduler)
   - 4.2. Vòng đời đối soát nhãn thực tế & Bàn giao sang Member 3
5. [HỆ THỐNG AI AGENT ĐIỀU PHỐI (LANGGRAPH ORCHESTRATION)](#5-hệ-thống-ai-agent-điều-phối-langgraph-orchestration)
   - 5.1. Định nghĩa trạng thái bộ nhớ Agent (`AgentState`)
   - 5.2. Danh mục 5 Tools cốt lõi của Agent
   - 5.3. Xây dựng đồ thị điều phối (LangGraph Workflow)
   - 5.4. Prompt Engineering & Rào chắn ảo giác (Guardrails)
6. [BACKEND API GATEWAY (FASTAPI) & GIAO DIỆN (STREAMLIT)](#6-backend-api-gateway-fastapi--giao-diện-streamlit)
   - 6.1. Cấu trúc FastAPI Gateway & Async Handlers
   - 6.2. Thiết kế giao diện Dashboard Streamlit trực quan
7. [HỢP ĐỒNG GIAO TIẾP VỚI MEMBER 2 VÀ MEMBER 3](#7-hợp-đồng-giao-tiếp-với-member-2-và-member-3)
8. [LỘ TRÌNH TRIỂN KHAI 8 TUẦN & CHECKLIST HOÀN THÀNH](#8-lộ-trình-triển-khai-8-tuần--checklist-hoàn-thành)

---

## 1. TỔNG QUAN VAI TRÒ & PHẠM VI (MODULE 1 BLUEPRINT)

Member 1 đóng vai trò là **"Kho chứa & Cửa sổ tương tác"** của toàn bộ đề tài tốt nghiệp. Khối lượng công việc được chia làm 2 giai đoạn nối tiếp nhau rõ ràng:

```text
┌────────────────────────────────────────────────────────────────────────┐
│ GIAI ĐOẠN 1 (Tuần 1 – Tuần 4): DATA PLATFORM                           │
│  - Thu thập đa nguồn: yfinance, fredapi, GDELT / NewsAPI               │
│  - Xử lý lệch phiên, căn chuẩn UTC, tính toán 25–35 features kỹ thuật   │
│  - Xây dựng Data Collection Agent chạy nền tự động                     │
│  - Xuất bản Feature Store chuẩn hóa dạng Parquet bàn giao cho M2 & M3   │
└───────────────────────────────────┬────────────────────────────────────┘
                                    │
                                    ▼
┌────────────────────────────────────────────────────────────────────────┐
│ GIAI ĐOẠN 2 (Tuần 5 – Tuần 7): AGENT ORCHESTRATION & FRONTEND          │
│  - Xây dựng đồ thị điều phối AI Agent bằng LangGraph                   │
│  - Tích hợp 5 tools nội bộ (Market Data, Prediction, XAI, Drift)       │
│  - Dựng FastAPI Gateway chuẩn hóa RESTful Pydantic v2                  │
│  - Xây dựng Streamlit Dashboard: Biểu đồ giá, Market Concepts, Chatbot │
└────────────────────────────────────────────────────────────────────────┘
```

### Nguyên tắc sống còn của Member 1:
1. **Tuyệt đối không Data Leakage:** Mọi feature tại mốc $t$ chỉ được dùng dữ liệu đã công bố (`ts_available_utc <= t`). Không dùng `bfill()`.
2. **LLM không được sinh số:** LLM trong Agent chỉ được phép dịch văn bản từ `explanation.json` do M2 cung cấp, không tự suy diễn số liệu tài chính.
3. **Decoupled Architecture:** Pipeline thu thập dữ liệu và API Gateway phải chạy độc lập, lỗi từ LLM không được làm sập pipeline dữ liệu.

---

## 2. CẤU TRÚC THƯ MỤC MÃ NGUỒN CỦA MODULE 1

Toàn bộ mã nguồn bạn sẽ trực tiếp khởi tạo và quản lý nằm trong các thư mục sau:

```text
DATN/
├── data/                                 # [M1 Quản lý lưu trữ]
│   ├── raw/
│   │   ├── market_quotes_raw.sqlite      # SQLite lưu giá nến thô
│   │   └── macro_series_raw.sqlite       # SQLite lưu chuỗi vĩ mô FRED
│   └── processed/
│       └── features_point_in_time.parquet# Parquet Feature Store chuẩn hóa
│
├── data_agent/                           # [M1 Code] Pipeline thu thập & worker
│   ├── __init__.py
│   ├── collector.py                      # Logic fetch API (Yahoo, FRED, News)
│   ├── scheduler.py                      # Background worker (APScheduler)
│   ├── cleaner.py                        # Xử lý múi giờ, ffill, alignment
│   ├── quality.py                        # Data quality gate & validation check
│   └── config.py                         # Cấu hình nguồn dữ liệu & publication lag
│
├── features/                             # [M1 Code] Feature Engineering
│   ├── __init__.py
│   ├── registry.py                       # Registry danh mục đặc trưng & metadata
│   ├── builder.py                        # Point-in-time Feature Matrix Builder
│   ├── gold_features.py                  # RSI, MACD, Returns, Volatility
│   ├── macro_features.py                 # Real Yield, DXY Momentum, Curve Slope
│   ├── sentiment_features.py             # GPR Index, Lexicon Intensity & GDELT Tone
│   └── evidence_store.py                 # SQLite News Evidence Store & get_top_news()
│
├── agent/                                # [M1 Code] LangGraph AI Agent
│   ├── __init__.py
│   ├── graph.py                          # Xây dựng đồ thị LangGraph (Nodes & Edges)
│   ├── state.py                          # Định nghĩa AgentState TypedDict
│   ├── tools.py                          # Tool bindings gọi API M1, M2, M3
│   └── prompts.py                        # System prompt template & guardrails
│
├── api/                                  # [M1 Code] FastAPI Gateway
│   ├── __init__.py
│   ├── main.py                           # FastAPI app, routers, middleware
│   ├── schemas.py                        # Pydantic request/response models
│   └── routers/
│       ├── market.py                     # API truy vấn dữ liệu giá & nến
│       └── chat.py                       # API tương tác với LangGraph Agent
│
├── frontend/                             # [M1 Code] Streamlit Web Dashboard
│   ├── app.py                            # Streamlit main entrypoint
│   ├── components/
│   │   ├── charts.py                     # Biểu đồ nến Plotly & Lợi suất trái phiếu
│   │   ├── context_view.py               # Bảng xếp hạng Market Concepts
│   │   └── chat_view.py                  # Khung chat hỏi đáp AI Agent
│   └── styles.css                        # Tùy biến giao diện CSS
│
└── tests/
    ├── test_leakage.py                   # Bộ kiểm thử chống rò rỉ dữ liệu tương lai
    ├── test_features.py                  # Kiểm thử công thức tính feature
    └── test_agent.py                     # Kiểm thử LangGraph tool execution
```

---

## 3. HẠ TẦNG DỮ LIỆU & STORAGE SCHEMAS (DATA ENGINEERING)

### 3.1. Danh mục nguồn dữ liệu & Quản lý Publication Lag

Mỗi nguồn dữ liệu có độ trễ công bố (Publication Lag) riêng. Member 1 phải cấu hình bảng này vào `data_agent/config.py`:

| Nhóm dữ liệu | Ký hiệu / Ticker | Thư viện / Nguồn | Tần suất | Publication Lag | Mục đích sử dụng |
|---|---|---|---|---|---|
| **Vàng (Target & Price)** | `GC=F`, `XAU/USD` | `yfinance` | 1h, 1d | ~0 phút | Tính toán Target return $y_t$, momentum, RSI, volatility |
| **Đồng USD** | DXY (`DX-Y.NYB`), EUR/USD | `yfinance` | 1d / 1h | ~0 phút | Đo lường sức mạnh đồng USD (Concept: *USD Weakness*) |
| **Lãi suất & Trái phiếu** | `DGS10`, `DFII10`, `T10YIE` | `fredapi` | 1d | **1 ngày ($t+1$)** | Chi phí cơ hội giữ vàng (Concept: *Real Yield Pressure*) |
| **Tâm lý Rủi ro** | VIX (`^VIX`), S&P 500 (`^GSPC`) | `yfinance` | 1d | ~0 phút | Trạng thái Risk-on/Risk-off (Concept: *Safe-Haven Demand*) |
| **Hàng hóa liên quan** | Crude Oil (`CL=F`), Silver (`SI=F`) | `yfinance` | 1d | ~0 phút | Tương quan hàng hóa (Concept: *Commodity Momentum*) |
| **Kinh tế vĩ mô** | CPI YoY (`CPIAUCSL`), Fed Funds (`FEDFUNDS`) | FRED ALFRED API | 1 tháng | **2 đến 6 tuần** | Chu kỳ kinh tế (Concept: *Monetary Policy & Inflation*) |
| **Tin tức / Địa chính trị** | GPR Index, Headlines | GDELT / NewsAPI | 1d | ~0 phút | Rủi ro chiến sự, bất ổn (Concept: *Safe-Haven Evidence*) |

> ⚠️ **Quy tắc vàng:** Dữ liệu FRED Interest Rate tại ngày $t$ chỉ được lấy của ngày $t-1$. Dữ liệu CPI chỉ được lấy số liệu phát hành lần đầu (First Vintage Date $\le t$), tuyệt đối không dùng số liệu đã qua chỉnh sửa hồi tố (revised series).

---

### 3.2. Lược đồ Cơ sở dữ liệu thô (Trạm 1: SQLite / PostgreSQL)

File: `data/raw/market_quotes_raw.sqlite`

```sql
-- 1. Bảng lưu trữ nến thị trường (Vàng, DXY, VIX, Oil, S&P 500)
CREATE TABLE IF NOT EXISTS raw_market_quotes (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ticker TEXT NOT NULL,
    ts_observation_utc TEXT NOT NULL,  -- Thời điểm đóng nến (ISO 8601: 2026-09-26T22:00:00Z)
    ts_available_utc TEXT NOT NULL,    -- Thời điểm dữ liệu có sẵn công khai
    open_price REAL NOT NULL,
    high_price REAL NOT NULL,
    low_price REAL NOT NULL,
    close_price REAL NOT NULL,
    volume REAL,
    source TEXT NOT NULL,
    created_at TEXT DEFAULT (datetime('now', 'utc')),
    CONSTRAINT uq_ticker_obs UNIQUE (ticker, ts_observation_utc)
);

CREATE INDEX IF NOT EXISTS idx_quotes_lookup ON raw_market_quotes (ticker, ts_available_utc);

-- 2. Bảng lưu trữ chỉ số vĩ mô FRED (Có Vintage Date)
CREATE TABLE IF NOT EXISTS raw_macro_series (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    series_id TEXT NOT NULL,           -- DGS10, CPIAUCSL, FEDFUNDS
    observation_date TEXT NOT NULL,    -- Kỳ số liệu tham chiếu (VD: 2026-08-01)
    vintage_date TEXT NOT NULL,        -- Ngày FRED công bố thực tế
    value REAL NOT NULL,
    source TEXT DEFAULT 'FRED',
    CONSTRAINT uq_series_vintage UNIQUE (series_id, observation_date, vintage_date)
);

-- 3. Bảng theo dõi các dự đoán chưa đáo hạn (Chờ kết quả t+24h)
CREATE TABLE IF NOT EXISTS unmatured_predictions (
    prediction_id TEXT PRIMARY KEY,
    model_version TEXT NOT NULL,
    ts_prediction_utc TEXT NOT NULL,
    ts_maturity_utc TEXT NOT NULL,     -- ts_prediction_utc + 24 hours
    price_at_t REAL NOT NULL,
    predicted_return REAL NOT NULL,
    predicted_direction INTEGER NOT NULL,
    is_matured INTEGER DEFAULT 0       -- 0: Chờ đáo hạn, 1: Đã đối soát
);
```

---

### 3.3. Đặc tả Feature Store dạng cột (Trạm 2: Apache Parquet)

Tệp đầu ra sạch: `data/processed/features_point_in_time.parquet`. Được partition theo `year=YYYY/month=MM` để tối ưu tốc độ đọc của M2 và M3.

```text
Cấu trúc 1 bản ghi Feature Vector:
├── Khóa thời gian:
│   └── ts_utc (Timestamp UTC)
│
├── Nhóm Market Momentum (Kỹ thuật vàng):
│   ├── gold_return_24h        : FLOAT64  -- (P[t-1] - P[t-2]) / P[t-2]
│   ├── gold_rsi_14            : FLOAT64  -- Relative Strength Index 14 kỳ (lag 1)
│   ├── gold_macd_diff         : FLOAT64  -- MACD Histogram (lag 1)
│   ├── gold_volatility_30d    : FLOAT64  -- Độ biến động lịch sử 30 ngày (lag 1)
│   └── gold_momentum_7d       : FLOAT64  -- Động lượng giá 7 ngày (lag 1)
│
├── Nhóm USD Weakness (Chỉ số Dollar):
│   ├── dxy_return_24h         : FLOAT64  -- Biến động DXY 24h qua
│   ├── dxy_momentum_7d        : FLOAT64  -- Động lượng 7 ngày DXY
│   └── dxy_volatility_14d     : FLOAT64  -- Biến động 14 ngày DXY
│
├── Nhóm Real Yield Pressure (Lợi suất & Trái phiếu):
│   ├── us10y_yield_change_24h : FLOAT64  -- Biến động lợi suất 10Y (lag 1 ngày)
│   ├── tips_real_yield        : FLOAT64  -- Lợi suất thực trái phiếu TIPS (lag 1 ngày)
│   └── yield_curve_slope      : FLOAT64  -- Độ dốc lợi suất (US10Y - US02Y)
│
├── Nhóm Safe-Haven Demand & Geopolitical:
│   ├── vix_change_24h                 : FLOAT64  -- Biến động chỉ số VIX 24h qua
│   ├── sp500_return_24h               : FLOAT64  -- Tỷ suất sinh lời S&P 500
│   ├── geopolitical_risk_score        : FLOAT64  -- Điểm số chuẩn hóa [0.0, 1.0] từ GPR Index (Caldara & Iacoviello - Fed)
│   ├── russia_us_conflict_intensity   : FLOAT64  -- Thang điểm xung đột siêu cường [0.0, 1.0] (Lexicon Rule-based)
│   └── news_sentiment_mean            : FLOAT64  -- Sắc thái tin tức tài chính bình quân ngày [-1.0, 1.0]
│
├── Nhóm Commodity Momentum (Hàng hóa tương quan):
│   ├── oil_return_24h         : FLOAT64  -- Tỷ suất sinh lời Dầu WTI
│   ├── silver_return_24h      : FLOAT64  -- Tỷ suất sinh lời Bạc
│   └── gold_silver_ratio      : FLOAT64  -- Tỷ số giá Vàng / Bạc
│
└── Nhóm Monetary Policy & Inflation:
    ├── cpi_yoy_latest         : FLOAT64  -- CPI YoY được công bố gần nhất trước mốc t
    └── fed_funds_rate         : FLOAT64  -- Lãi suất Fed thực tế tại mốc t
```

---

### 3.4. Chốt chặn bảo đảm không rò rỉ dữ liệu (Zero Leakage & Quality Gate)

M1 bắt buộc phải xây dựng bộ test tự động tại `tests/test_leakage.py` chạy qua `pytest`:

```mermaid
flowchart TD
    A[Feature Builder Pipeline] --> B[Shift Test: Dịch lùi Target 1 chu kỳ]
    B -->|Kết quả kiểm tra| C{Metric có tụt thảm hại?}
    C -->|Không| D[BÁO ĐỘNG: Rò rỉ thông tin tương lai!]
    C -->|Có| E[PASS: Target phản ứng chuẩn xác]
    
    A --> F[Future-Null Guard: Set dữ liệu sau t = NaN]
    F --> G{Feature tại mốc t tạo thành công?}
    G -->|Lỗi| H[BÁO ĐỘNG: Pipeline phụ thuộc dữ liệu tương lai!]
    G -->|Thành công| I[PASS: Point-in-Time độc lập]

    A --> J[Imputation Audit: Kiểm tra chiều ffill]
    J --> K{Có tồn tại bfill hoặc interpolate?}
    K -->|Có| L[FAIL: Vi phạm quy tắc thời gian!]
    K -->|Không| M[PASS: Dữ liệu sạch]
```

**Ngưỡng cảnh báo Data Quality Gate (Kiểm tra trước khi xuất file Parquet):**
- **Completeness:** Dữ liệu Vàng không được thiếu quá $0.5\%$ số cây nến lịch sử.
- **Freshness:** Cập nhật nến Daily phải hoàn tất trước 23:00 UTC hàng ngày.
- **Range Sanity Check:** $1000 \le \text{Gold (USD/oz)} \le 5000$; $5 \le \text{VIX} \le 150$; $-2.0\% \le \text{US10Y Yield} \le 15.0\%$.

---

### 3.5. Evidence Store & Interface phục vụ XAI / Agent (Grounding Truth)

Nhằm phục vụ tầng giải thích (XAI) của Member 2 và hỗ trợ Agent hội thoại của Member 1 trích dẫn sự kiện thực tế (chống hiện tượng LLM Hallucination), M1 thiết kế kho lưu trữ bằng chứng (Evidence Store) tinh gọn bằng SQLite:

#### 1. Cấu trúc bảng SQLite `news_evidence` (trong `data/raw/market_quotes_raw.sqlite`):
```sql
CREATE TABLE IF NOT EXISTS news_evidence (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    date TEXT NOT NULL,                  -- Định dạng YYYY-MM-DD
    headline TEXT NOT NULL,              -- Tiêu đề bài báo tài chính / địa chính trị
    topic TEXT DEFAULT 'geopolitics',    -- geopolitics, gold_market, fed_rate, inflation
    risk_score REAL DEFAULT 0.0,         -- Điểm rủi ro / sắc thái [0.0, 1.0]
    source TEXT,                         -- Nguồn tin: Reuters, Bloomberg, GDELT, Kitco
    url TEXT                             -- Link kiểm chứng thực tế
);
CREATE INDEX IF NOT EXISTS idx_news_evidence_date ON news_evidence(date);
CREATE INDEX IF NOT EXISTS idx_news_evidence_topic ON news_evidence(topic);
```

#### 2. Interface trích xuất bằng chứng (`features/evidence_store.py`):
```python
import sqlite3
from typing import List, Dict, Any

SQLITE_DB_PATH = "data/raw/market_quotes_raw.sqlite"

def get_top_news(date: str, topic: str = "geopolitics", limit: int = 3) -> List[Dict[str, Any]]:
    """
    Truy xuất các tiêu đề bài báo tiêu biểu trong ngày làm bằng chứng (grounded evidence)
    cho giải thích Context XAI (M2) và LangGraph Agent (M1).
    """
    with sqlite3.connect(SQLITE_DB_PATH) as conn:
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()
        query = """
            SELECT headline, risk_score, source, url 
            FROM news_evidence 
            WHERE date = ? AND topic = ? 
            ORDER BY risk_score DESC, id DESC 
            LIMIT ?
        """
        rows = cursor.execute(query, (date, topic, limit)).fetchall()
        return [dict(row) for row in rows]
```

### ~~3.5. Kiến trúc Đồ Thị Tri Thức Đa Tầng~~ — ĐÃ BỎ (2026-11-27)
> Package `knowledge_graph/`, bảng `kg_nodes`/`kg_edges`, tool `query_knowledge_graph`/`get_kg_visualization` đã bị loại khỏi M1. Nội dung dưới đây chỉ là lịch sử thiết kế.


Nhằm nâng cấp khả năng giải thích từ mức **"trích dẫn bài báo rời rạc"** lên **"suy luận đường đi nhân quả" (Causal Path Reasoning)** cho Agent và tầng Context XAI (Member 2), M1 triển khai module `knowledge_graph/` với mô hình Property Graph lưu trữ trực tiếp trên SQLite.

#### 1. Mô hình Đồ thị Tri thức 3 Tầng (3-Tier Semantic Graph Model)

```mermaid
graph LR
    Date["📅 Node: Date<br/>(date:YYYY-MM-DD)"]
    Event["📰 Node: Event/Article<br/>(event:hash)"]
    Entity["🏢 Node: Entity<br/>(Fed, Treasury, NATO, Oil)"]
    Concept["💡 Node: Concept<br/>(monetary_policy, geopolitics)"]
    Metric["📊 Node: MarketMetric<br/>(DXY, VIX, US10Y)"]
    Target["🎯 Node: Target Metric<br/>(gold_return_24h)"]

    Date -->|OCCURRED_ON| Event
    Date -->|RECORDED_METRIC| Metric
    Event -->|MENTIONS| Entity
    Event -->|CLASSIFIED_AS| Concept
    Entity -->|RELATES_TO| Concept
    Metric -->|RELATES_TO| Concept
    Concept -->|IMPACTS| Target
```

#### 2. Cấu trúc bảng SQLite Knowledge Graph (`kg_nodes`, `kg_edges`)

```sql
CREATE TABLE IF NOT EXISTS kg_nodes (
    id TEXT PRIMARY KEY,                 -- Ví dụ: date:2026-10-04, entity:fed, concept:monetary_policy
    label TEXT NOT NULL,                 -- Date, Event, Entity, Concept, MarketMetric
    name TEXT NOT NULL,                  -- Tên hiển thị của nút
    properties TEXT DEFAULT '{}'         -- Metadata JSON (tone, risk_score, source, url...)
);
CREATE INDEX IF NOT EXISTS idx_kg_nodes_label ON kg_nodes(label);

CREATE TABLE IF NOT EXISTS kg_edges (
    source_id TEXT NOT NULL,
    target_id TEXT NOT NULL,
    relation TEXT NOT NULL,              -- OCCURRED_ON, MENTIONS, CLASSIFIED_AS, RELATES_TO, RECORDED_METRIC, IMPACTS
    weight REAL DEFAULT 1.0,             -- Trọng số quan hệ [-1.0, 1.0]
    properties TEXT DEFAULT '{}',
    PRIMARY KEY (source_id, target_id, relation)
);
CREATE INDEX IF NOT EXISTS idx_kg_edges_source ON kg_edges(source_id, relation);
CREATE INDEX IF NOT EXISTS idx_kg_edges_target ON kg_edges(target_id, relation);
```

#### 3. Các thành phần chính trong package `knowledge_graph/`

| Tệp tin | Lớp / Hàm chính | Chức năng |
| :--- | :--- | :--- |
| `schema.py` | `NodeLabel`, `RelationType`, `KGNode`, `KGEdge`, `SubGraph` | Định nghĩa chuẩn kiểu dữ liệu đồ thị và các quan hệ ngữ nghĩa. |
| `graph_store.py` | `GraphStore` | Tầng truy cập CSDL SQLite: upsert nodes/edges, duyệt lân cận theo hướng (`in`/`out`), và thuật toán BFS trích xuất đồ thị con `find_subgraph()`. |
| `builder.py` | `KGBuilder` | Tự động bóc tách thực thể (`entity:fed`, `entity:middle_east`, `entity:us_treasury`...), thiết lập liên kết sự kiện với Concept kinh tế và gắn các chỉ số biến động thị trường trong ngày. |
| `query.py` | `KGQueryEngine` | Cung cấp hàm `explain_concept_for_date()` phục vụ Agent giải thích chuỗi nhân quả và hàm `get_visualization_data()` xuất JSON cho giao diện người dùng. |

#### 4. Cơ chế tích hợp vào Luồng Ingestion & Agent

1. **Khâu nạp dữ liệu (Ingestion Pipeline):** Mỗi khi `features/evidence_store.save_news_evidence()` hoặc `scripts/sync_knowledge_graph.py` chạy, hệ thống tự động bóc tách từ khóa để tạo liên kết đồ thị song song với việc lưu bảng thô.
2. **Khâu giải thích suy luận (Agent Inference):** Khi nhận được kết quả dự báo và Contexts từ M2 (ví dụ: *Safe-Haven Demand*), Agent gọi tool `query_knowledge_graph(date, concept)` để truy vấn chuỗi quan hệ:
   $$\text{Phiên } 2026\text{-}10\text{-}04 \longrightarrow \text{Tin bắn tên lửa} \longrightarrow \text{Thực thể NATO/Nga} \longrightarrow \text{Concept Địa chính trị} \longrightarrow \text{Thúc đẩy Vàng tăng}$$

---

## 4. XÂY DỰNG DATA COLLECTION AGENT (AUTOMATED WORKER)


### 4.1. Kiến trúc tác vụ nền bất đồng bộ theo phiên giao dịch (Trading Session Scheduler)

Tệp triển khai: `data_agent/scheduler.py`

#### 1. Quy luật 3 Phiên Giao dịch & Ranh giới Cuối phiên Mỹ (Gold Anchor)
Thị trường tài chính thế giới vận hành 24/5 liên tục qua 3 phiên lớn:
- **Phiên Á (Tokyo/Sydney):** `06:00 – 14:00 VN` (Thanh khoản vừa phải, giá tích lũy).
- **Phiên Âu (London):** `14:00 – 22:30 VN` (Trung tâm Vàng vật chất LBMA thế giới).
- **Phiên Mỹ (New York):** `19:30 – 04:00 sáng VN` (Sàn COMEX phái sinh & đón nhận toàn bộ tin tức kinh tế vĩ mô Mỹ).

**Lý do chọn mốc 17:30 EST (04:30 sáng VN, Thứ 2 - Thứ 6) làm mốc nạp chính:**
1. **Ranh giới ngày tự nhiên:** 17:00 EST là thời điểm thị trường toàn cầu khép lại phiên Mỹ trước khi phiên Á mở cửa chu kỳ mới.
2. **Đồng bộ hóa đa tài sản (Multi-asset Alignment):** Lợi suất trái phiếu US10Y (FRED), Chỉ số đồng USD (DXY), Chứng khoán S&P 500 và VIX chỉ có giá quyết toán chính thức (Settlement Price) 1 lần/ngày vào cuối phiên New York.
3. **Độ trễ an toàn 30 phút:** Chạy lúc 17:30 EST để sàn chốt sổ và API yfinance/FRED cập nhật số liệu ổn định.

#### 2. Sơ đồ Luồng Công Việc Tự Động Theo Phiên (End-of-Session Workflow)

```mermaid
sequenceDiagram
    autonumber
    participant Clock as Đồng Hồ Hệ Thống
    participant Scheduler as APScheduler (data_agent/scheduler.py)
    participant Collectors as Tầng Thu Thập (collector.py)
    participant Cleaner as Tầng Làm Sạch (cleaner.py)
    participant Builder as Feature Store (builder.py)
    participant LabelWorker as Đối Soát Nhãn (labels.py)
    participant M3 as API Member 3

    Note over Clock,Scheduler: Đúng 17:30 EST (04:30 sáng VN, Thứ 2 - Thứ 6)
    Clock->>Scheduler: Kích hoạt CronTrigger (Chốt phiên New York)
    
    rect rgb(240, 248, 255)
        Note right of Scheduler: BƯỚC 1: KÉO DỮ LIỆU ĐA NGUỒN CỦA PHIÊN
        Scheduler->>Collectors: 1. Nến ngày Vàng, DXY, VIX, Oil, S&P 500, Bạc (yfinance)
        Scheduler->>Collectors: 2. Chuỗi lợi suất 10Y, TIPS, Fed Funds mới nhất (FRED API)
        Scheduler->>Collectors: 3. Tin tức 24h qua và chấm điểm FinBERT (GDELT + FinBERT)
        Collectors->>Scheduler: Ghi vào CSDL SQLite (raw_market_quotes, raw_macro, news_evidence)
    end

    rect rgb(255, 250, 240)
        Note right of Scheduler: BƯỚC 2: TÍNH TOÁN ZERO LEAKAGE & CẬP NHẬT FEATURE STORE
        Scheduler->>Cleaner: Căn lịch nến Vàng (ffill tối đa 3 ngày nếu thị trường nghỉ lễ)
        Scheduler->>Builder: Tính toán RSI-14, MACD, Returns, GPR, FinBERT Tone...
        Builder->>Builder: Append thêm 1 dòng mới vào file features_point_in_time.parquet & .csv
    end

    rect rgb(245, 255, 250)
        Note right of Scheduler: BƯỚC 3: ĐỐI SOÁT NHÃN ĐÁO HẠN 24H VỚI M3
        Scheduler->>LabelWorker: Kiểm tra các dự đoán hôm qua (t - 24h) đã đáo hạn
        LabelWorker->>LabelWorker: Lấy giá vàng hôm nay so với hôm qua → tính y_true thực tế
        LabelWorker->>M3: POST /api/v1/continual/labels (gửi cặp y_pred vs y_true sang M3)
        M3-->>LabelWorker: Phản hồi MAE mới & Trạng thái Drift cảnh báo
    end
    
    Note over Scheduler: Hoàn tất phiên, Scheduler tự động ngủ chờ 17:30 ngày mai!
```

#### 3. Mã nguồn triển khai APScheduler với CronTrigger:

```python
# data_agent/scheduler.py
from apscheduler.schedulers.asyncio import AsyncIOScheduler
from apscheduler.triggers.cron import CronTrigger
from zoneinfo import ZoneInfo
import logging

from data_agent.collector import fetch_daily_market_batch, fetch_fred_daily, fetch_daily_gdelt_news
from data_agent.cleaner import align_and_clean_data
from features.builder import append_latest_feature_row
from features.evidence_store import save_news_evidence

logger = logging.getLogger(__name__)

async def session_eod_pipeline():
    """Tác vụ tự động chạy lúc 17:30 EST sau khi phiên Mỹ chốt nến ngày"""
    logger.info("🔔 Kích hoạt Pipeline nạp dữ liệu cuối phiên New York (17:30 EST)...")
    try:
        # 1. Kéo nến thị trường (Gold, DXY, VIX, Oil, S&P 500, Silver)
        quotes = fetch_daily_market_batch()
        if quotes is None:
            logger.warning("Thị trường nghỉ lễ (Holiday). Giữ nguyên trạng thái ffill.")
            return
            
        # 2. Kéo số liệu vĩ mô FRED (US10Y, TIPS, Fed Funds)
        rates = fetch_fred_daily()
        
        # 3. Kéo tin tức 24h qua và lưu Evidence Store
        news = fetch_daily_gdelt_news()
        save_news_evidence(news)
        
        # 4. Xử lý Zero Leakage & Cập nhật Feature Store Parquet
        new_row = append_latest_feature_row(quotes, rates, news)
        logger.info(f"✅ Đã ghi nhận Point-in-Time feature mới: {new_row['timestamp_utc']}")
        
        # 5. Đối soát nhãn 24h trước và gửi sang Member 3
        await process_matured_predictions(quotes['gold_close'])
        
    except Exception as e:
        logger.error(f"❌ Lỗi nạp dữ liệu phiên: {str(e)}", exc_info=True)


def init_scheduler() -> AsyncIOScheduler:
    scheduler = AsyncIOScheduler()
    ny_tz = ZoneInfo("America/New_York")
    
    # Kích hoạt lúc 17:30 EST từ Thứ 2 đến Thứ 6
    cron_trigger = CronTrigger(hour=17, minute=30, day_of_week="mon-fri", timezone=ny_tz)
    scheduler.add_job(session_eod_pipeline, trigger=cron_trigger, id="eod_gold_pipeline")
    
    return scheduler
```


---

### 4.2. Vòng đời đối soát nhãn thực tế & Bàn giao sang Member 3

Khi người dùng hoặc hệ thống sinh một dự đoán tại mốc $t$ với kỳ hạn $h = 24\text{h}$:
1. M1 ghi bản ghi vào bảng `unmatured_predictions`.
2. $24\text{h}$ sau, khi nến $t+24\text{h}$ được nạp vào kho, tác vụ nền sẽ:
   - Tính tỷ suất sinh lời thực tế: $y_t = \frac{\text{Price}_{t+24\text{h}} - \text{Price}_t}{\text{Price}_t}$.
   - Cập nhật trạng thái `is_matured = 1`.
   - Gửi yêu cầu HTTP bất đồng bộ sang API của Member 3:
     ```http
     POST /api/v1/continual/labels
     ```
   - Nhận phản hồi MAE mới nhất và trạng thái kích hoạt Retrain từ M3.

---

## 5. HỆ THỐNG AI AGENT ĐIỀU PHỐI (LANGGRAPH ORCHESTRATION)

### 5.1. Định nghĩa trạng thái bộ nhớ Agent (`AgentState`)

Tệp: `agent/state.py`  
Quản lý toàn bộ ngữ cảnh trao đổi giữa người dùng, LLM và các công cụ nội bộ:

```python
from typing import TypedDict, Annotated, List, Dict, Any, Optional
import operator

class AgentState(TypedDict):
    user_query: str                          # Câu hỏi gốc của người dùng
    chat_history: List[Dict[str, str]]       # Lịch sử hội thoại (role, content)
    market_snapshot: Optional[Dict[str, Any]]# Dữ liệu thị trường mới nhất (M1 cấp)
    prediction_result: Optional[Dict[str, Any]] # Dự đoán lợi suất (M2 cấp)
    explanation_object: Optional[Dict[str, Any]]# Cấu trúc JSON XAI (M2 cấp)
    evidence_news: Optional[List[Dict[str, Any]]]# Danh sách tin tức bằng chứng thực tế (M1 cấp)
    drift_metadata: Optional[Dict[str, Any]] # Trạng thái mô hình & Drift (M3 cấp)
    llm_synthesized_response: Optional[str]  # Văn bản tự nhiên cuối cùng do LLM dịch
    errors: Annotated[List[str], operator.add]
```

---

### 5.2. Danh mục 6 Tools cốt lõi của Agent

Tệp: `agent/tools.py`  
Sử dụng `httpx.AsyncClient` hoặc query local database để gọi các công cụ không gây nghẽn:

1. `get_latest_market_data()`: Truy vấn giá vàng, DXY, VIX, US10Y hiện hành từ database của M1.
2. `get_top_news(date, topic, limit)`: Truy vấn danh sách tin tức/tiêu đề thực tế từ SQLite Evidence Store của M1 làm bằng chứng kiểm chứng.
3. `get_gold_prediction()`: Gọi sang Model Serving của M2 lấy dự đoán lợi suất $24\text{h}$.
4. `get_xai_explanation()`: Gọi `POST /api/v1/xai/explain` của M2 lấy `explanation.json`.
5. `check_drift_status()`: Gọi `GET /api/v1/continual/drift-status` của M3 để kiểm tra độ trôi dữ liệu và phiên bản Champion.
6. `trigger_retrain_task()`: Gọi `POST /api/v1/continual/retrain` của M3 khi người dùng yêu cầu cập nhật mô hình.

---

### 5.3. Xây dựng đồ thị điều phối (LangGraph Workflow)

Tệp: `agent/graph.py`

```mermaid
flowchart TD
    START((Khởi đầu)) --> ROUTER[Phân tích ý định người dùng]
    
    ROUTER -->|Hỏi dự đoán & giải thích| FETCH_XAI[Gọi Tool: get_xai_explanation]
    ROUTER -->|Hỏi giá & số liệu hiện tại| FETCH_DATA[Gọi Tool: get_latest_market_data]
    ROUTER -->|Hỏi trạng thái mô hình & drift| FETCH_DRIFT[Gọi Tool: check_drift_status]
    
    FETCH_XAI --> SYNTHESIZE[LLM Synthesizer: Dịch JSON sang Tiếng Việt]
    FETCH_DATA --> SYNTHESIZE
    FETCH_DRIFT --> SYNTHESIZE
    
    SYNTHESIZE --> END((Trả lời người dùng))
```

```python
# Cấu trúc khởi tạo LangGraph trong agent/graph.py
from langgraph.graph import StateGraph, END
from agent.state import AgentState
from agent.nodes import analyze_intent, call_xai_tool, call_market_tool, synthesize_response

workflow = StateGraph(AgentState)

workflow.add_node("intent_analyzer", analyze_intent)
workflow.add_node("xai_fetcher", call_xai_tool)
workflow.add_node("market_fetcher", call_market_tool)
workflow.add_node("synthesizer", synthesize_response)

workflow.set_entry_point("intent_analyzer")

workflow.add_conditional_edges(
    "intent_analyzer",
    lambda state: state.get("next_action"),
    {
        "EXPLAIN_PREDICTION": "xai_fetcher",
        "MARKET_DATA": "market_fetcher",
        "SYNTHESIZE_DIRECT": "synthesizer"
    }
)

workflow.add_edge("xai_fetcher", "synthesizer")
workflow.add_edge("market_fetcher", "synthesizer")
workflow.add_edge("synthesizer", END)

agent_app = workflow.compile()
```

---

### 5.4. Prompt Engineering & Rào chắn ảo giác (Guardrails)

Tệp: `agent/prompts.py`

```python
SYSTEM_SYNTHESIZER_PROMPT = """
Bạn là Trợ lý AI Phân tích Thị trường Vàng chuyên nghiệp.
Nhiệm vụ của bạn là giải thích kết quả dự đoán cho người dùng DỰA HOÀN TOÀN vào dữ liệu JSON được cung cấp.

CÁC NGUYÊN TẮC BẮT BUỘC:
1. KHÔNG TỰ SINH SỐ LIỆU: Chỉ được trích dẫn các con số có mặt trong Explanation Object JSON. Tuyệt đối không tự suy đoán giá hoặc tỷ lệ %.
2. KHÔNG ĐƯA RA LỜI KHUYÊN ĐẦU TƯ: Không dùng các từ như "hãy mua", "nên bán", "chốt lời". Luôn kèm câu miễn trừ trách nhiệm.
3. PHÂN TÍCH TƯƠNG QUAN, KHÔNG KHẲNG ĐỊNH NHÂN QUẢ: Diễn đạt theo dạng "Mô hình dựa chủ yếu vào yếu tố X", không khẳng định "Chắc chắn vì X nên vàng tăng".
4. TRÌNH BÀY CÓ CẤU TRÚC:
   - Dự đoán chính (Tỷ suất sinh lời & Chiều hướng).
   - Các bối cảnh thị trường chính (Market Concepts) và độ mạnh (Mạnh/Vừa/Yếu).
   - Bằng chứng thực tế (Evidence) từ dữ liệu vĩ mô.
   - Mức độ bất định (Uncertainty) và Cảnh báo rủi ro.
"""
```

---

## 6. BACKEND API GATEWAY (FASTAPI) & GIAO DIỆN (STREAMLIT)

### 6.1. Cấu trúc FastAPI Gateway & Async Handlers

Tệp: `api/main.py`  
Khởi chạy dịch vụ API Backend phục vụ giao diện người dùng:

* `GET /api/v1/market/summary`: Lấy thông tin thị trường tóm tắt (Gold, DXY, VIX, US10Y).
* `GET /api/v1/market/history?days=30`: Dữ liệu chuỗi nến lịch sử phục vụ vẽ biểu đồ.
* `POST /api/v1/chat`: Gửi câu hỏi của người dùng vào LangGraph Agent và nhận phản hồi văn bản kèm metadata.

### 6.2. Thiết kế giao diện Dashboard Streamlit trực quan

Tệp: `frontend/app.py`  
Bố cục giao diện được chia thành **2 cột chính**:

```text
┌────────────────────────────────────────────────────────────────────────────────────────┐
│  HEADER: BẢNG ĐIỀU KHIỂN DỰ BÁO VÀNG VÀ PHÂN TÍCH NGỮ CẢNH VĨ MÔ                       │
├──────────────────────────────────────────┬─────────────────────────────────────────────┤
│ CỘT TRÁI (60%): DỮ LIỆU & PHÂN TÍCH       │ CỘT PHẢI (40%): AI AGENT CHATBOT            │
│                                          │                                             │
│ 1. Thẻ tóm tắt KPIs:                     │ 1. Khung hội thoại tương tác người dùng     │
│    - Giá vàng hiện tại ($2,680.50)       │    - User: "Tại sao dự đoán vàng tăng?"     │
│    - Dự báo 24h: +1.82% (Bullish)        │    - AI Agent: Diễn giải ngữ cảnh vĩ mô...  │
│    - Uncertainty Score: 0.32 (Trung bình)│                                             │
│                                          │ 2. Hiển thị nguồn trích dẫn bằng chứng      │
│ 2. Biểu đồ nến & Lợi suất 10Y (Plotly)   │    - DXY giảm 1.2%                          │
│                                          │    - VIX tăng 15.0%                         │
│ 3. Bảng xếp hạng Market Concepts:        │    - Tin tức địa chính trị căng thẳng       │
│    - USD Weakness: ████████ 85% (Mạnh)   │                                             │
│    - Safe Haven:   ███████░ 75% (Mạnh)   │ 3. Khung nhập liệu câu hỏi & Gợi ý prompt   │
│    - Real Yield:   ████░░░░ 40% (Vừa)    │    [ Hỏi về lãi suất Fed... ]               │
│                                          │                                             │
│ 4. Trạng thái Drift & Model Version:     │                                             │
│    - Version: xgb_v3.2 (Active)          │                                             │
│    - Drift Status: Normal (Không trôi)   │                                             │
└──────────────────────────────────────────┴─────────────────────────────────────────────┘
```

---

## 7. HỢP ĐỒNG GIAO TIẾP VỚI MEMBER 2 VÀ MEMBER 3

Để làm việc độc lập mà không bị gián đoạn, Member 1 chỉ cần tuân thủ đúng các hợp đồng sau:

```mermaid
flowchart LR
    subgraph M1_OWN[MODULE 1 SỞ HỮU]
        FS[(Feature Store Parquet)]
        AGENT[LangGraph Agent]
        UI[Streamlit UI]
    end

    subgraph M2_OWN[MODULE 2 PHỤC VỤ]
        EXP_API[POST /api/v1/xai/explain]
    end

    subgraph M3_OWN[MODULE 3 PHỤC VỤ]
        DRIFT_API[GET /api/v1/continual/drift-status]
        RETRAIN_API[POST /api/v1/continual/retrain]
        LABEL_API[POST /api/v1/continual/labels]
    end

    FS ==>|M1 cấp ma trận đặc trưng sạch| M2_OWN
    FS ==>|M1 cấp dữ liệu lịch sử| M3_OWN
    EXP_API -->|M2 trả Explanation JSON| AGENT
    DRIFT_API -->|M3 trả trạng thái trôi| AGENT
    AGENT -->|M1 kích hoạt huấn luyện lại| RETRAIN_API
    M1_OWN -->|M1 gửi label đáo hạn t+24h| LABEL_API
    AGENT --> UI
```

1. **Với Member 2:**
   - **Giao:** Tệp `features_point_in_time.parquet`.
   - **Nhận:** Payload JSON từ `POST /api/v1/xai/explain` (chứa prediction, contexts, scores, evidence).
2. **Với Member 3:**
   - **Giao:** Nhãn thực tế đáo hạn qua `POST /api/v1/continual/labels`.
   - **Nhận:** Sức khỏe mô hình từ `GET /api/v1/continual/drift-status` và tiến trình retrain từ `GET /api/v1/continual/retrain/{task_id}`.

---

## 8. LỘ TRÌNH TRIỂN KHAI 8 TUẦN & CHECKLIST HOÀN THÀNH

### Tuần 1 — Khảo sát & Thiết kế Kiến trúc Dữ liệu
- [ ] Tạo schema SQLite cho bảng `raw_market_quotes`, `raw_macro_series`, `unmatured_predictions`.
- [ ] Viết script prototype thu thập `yfinance` và FRED API.
- [ ] Thống nhất danh mục Feature Registry với Member 2.

### Tuần 2 — Thu thập Dữ liệu Lịch sử & Làm sạch
- [ ] Thu thập dữ liệu lịch sử từ 2018 đến nay (Gold, DXY, VIX, Oil, S&P 500, US10Y).
- [ ] Xử lý lệch múi giờ, căn chuẩn UTC, áp dụng forward-fill (`ffill`).
- [ ] Bàn giao `Dataset v1 (Historical)` cho Member 2 và Member 3.

### Tuần 3 — Feature Engineering & Feature Store Parquet
- [ ] Cài đặt công thức tính các chỉ số kỹ thuật (RSI, MACD, Returns, Volatility).
- [ ] Tích hợp tính điểm `geopolitical_risk_score` qua FinBERT.
- [ ] Xuất bản `data/processed/features_point_in_time.parquet` có partition theo tháng.
- [ ] Chạy pass toàn bộ bài test tại `tests/test_leakage.py`.

### Tuần 4 — Xây dựng Data Collection Agent chạy tự động
- [ ] Cài đặt background scheduler (`APScheduler`) chạy định kỳ 15 phút / 1 giờ.
- [ ] Xây dựng cơ chế retry exponential backoff và error logging.
- [ ] Hoàn thành worker quét và đối soát nhãn đáo hạn (`unmatured_predictions`).

### Tuần 5 — Xây dựng Khung AI Agent (LangGraph Skeleton)
- [ ] Định nghĩa `AgentState` TypedDict.
- [ ] Định nghĩa và kiểm thử 5 công cụ (Tools) với mock data từ M2/M3.
- [ ] Xây dựng StateGraph, Nodes, Edges và compile Agent.
- [ ] Thiết lập prompt synthesizer chống ảo giác số liệu.

### Tuần 6 — Tích hợp Hệ thống (FastAPI & Streamlit UI)
- [ ] Dựng FastAPI Gateway kết nối với LangGraph Agent.
- [ ] Dựng giao diện Streamlit: Bảng KPIs, biểu đồ nến Plotly, bảng xếp hạng Market Concepts.
- [ ] Kết nối khung chat Streamlit với API của Agent.
- [ ] Tích hợp API thật từ M2 (`/explain`) và M3 (`/drift-status`).

### Tuần 7 — Kiểm thử Toàn diện & Tối ưu Trải nghiệm (Polish)
- [ ] Chạy Leakage Audit và đo thời gian phản hồi (Latency) của Agent.
- [ ] Kiểm tra tính ổn định của Data Collection Agent chạy liên tục 48 giờ không gián đoạn.
- [ ] Hoàn thiện trải nghiệm người dùng (UX), định dạng tin nhắn markdown, hiển thị thanh đo rủi ro.

### Tuần 8 — Đóng gói Sản phẩm & Báo cáo Tốt nghiệp
- [ ] Đóng gói `requirements.txt` và viết tài liệu hướng dẫn chạy hệ thống.
- [ ] Chuẩn bị kịch bản Demo hoàn chỉnh: Đặt câu hỏi $\rightarrow$ Agent gọi Tool $\rightarrow$ Trích xuất Market Context $\rightarrow$ Trả lời bằng văn bản tự nhiên có căn cứ.
- [ ] Hoàn thiện chương Báo cáo Tốt nghiệp thuộc phần Dữ liệu và AI Agent.

# THIẾT KẾ KIẾN TRÚC HỆ THỐNG & ĐẶC TẢ DỮ LIỆU (DATA & SYSTEM ARCHITECTURE)
## Hệ thống AI Agent Dự đoán Biến động Giá Vàng với Continual Learning và Context-Level XAI

> **Tài liệu đặc tả kiến trúc (Architecture Blueprint) và lược đồ dữ liệu (Data Schemas & Contracts)**  
> Dành cho 3 Modules phát triển (Member 1, Member 2, Member 3).  
> *Tập trung thuần túy vào: Tài nguyên dữ liệu, Kiến trúc phân tầng, 5 Trạm lưu trữ dữ liệu, Data Schemas, Giao thức tương tác liên module và Quản trị trục thời gian (Point-in-Time).*

---

## MỤC LỤC

1. [TỔNG QUAN TÀI NGUYÊN DỮ LIỆU (RESOURCE DATA)](#1-tổng-quan-tài-nguyên-dữ-liệu-resource-data)
   - 1.1. Danh mục các nguồn dữ liệu & Tần suất thu thập
   - 1.2. Phân loại độ trễ công bố (Publication Lag)
   - 1.3. Trục thời gian Point-in-Time Timeline
   - 1.4. SLA và Quản trị chất lượng dữ liệu (Data Quality Gate)
2. [HẠ TẦNG LƯU TRỮ & VÒNG ĐỜI DỮ LIỆU (5 TRẠM LƯU TRỮ)](#2-hạ-tầng-lưu-trữ--vòng-đời-dữ-liệu-5-trạm-lưu-trữ)
   - 2.1. Bản đồ luân chuyển qua 5 trạm lưu trữ
   - 2.2. Bảng phân định công nghệ lưu trữ & quyền sở hữu
3. [CẤU TRÚC VÀ LƯỢC ĐỒ DỮ LIỆU (DATA SCHEMAS & CONTRACTS)](#3-cấu-trúc-và-lược-đồ-dữ-liệu-data-schemas--contracts)
   - 3.1. Lược đồ Dữ liệu thô (Raw Data Layer - SQL Schema)
   - 3.2. Lược đồ Feature Store dạng cột (`features.parquet`)
   - 3.3. Lược đồ Biến mục tiêu (Target Variable Schema)
   - 3.4. Hợp đồng dữ liệu Giải thích XAI (`explanation.json`)
   - 3.5. Lược đồ Giám sát Drift & Nhật ký Model Registry
4. [KIẾN TRÚC PHÂN TẦNG VÀ RANH GIỚI 3 MODULES](#4-kiến-trúc-phân-tầng-và-ranh-giới-3-modules)
   - 4.1. Sơ đồ kiến trúc 6 tầng (6-Layer Decoupled Architecture)
   - 4.2. Ranh giới vật lý & Logic phân định giữa 3 Modules
5. [CƠ CHẾ GIAO TIẾP VÀ TRUYỀN DẪN DỮ LIỆU GIỮA 3 MODULES](#5-cơ-chế-giao-tiếp-và-truyền-dẫn-dữ-liệu-giữa-3-modules)
   - 5.1. Bản đồ luồng dữ liệu liên module (Data Flow Matrix)
   - 5.2. Đặc tả các REST API Endpoints (Pydantic Data Contracts)
   - 5.3. Cấu trúc lưu trữ tệp tin trên đĩa (Directory Layout)
   - 5.4. Lược đồ trạng thái bộ nhớ điều phối Agent (LangGraph State)
6. [CÔNG NGHỆ SỬ DỤNG GIỮA 3 MODULES](#6-công-nghệ-sử-dụng-giữa-3-modules)
7. [CHỐT CHẶN BẢO ĐẢM KHÔNG RÒ RỈ DỮ LIỆU (ZERO-LEAKAGE AUDIT)](#7-chốt-chặn-bảo-đảm-không-rò-rỉ-dữ-liệu-zero-leakage-audit)

---

## 1. TỔNG QUAN TÀI NGUYÊN DỮ LIỆU (RESOURCE DATA)

### 1.1. Danh mục các nguồn dữ liệu & Tần suất thu thập

Toàn bộ dữ liệu trong hệ thống được chuẩn hóa về múi giờ chuẩn **UTC** và gắn kèm 2 mốc thời gian:
- `ts_observation_utc`: Thời điểm mở/đóng của cây nến hoặc kỳ dữ liệu tham chiếu.
- `ts_available_utc`: Thời điểm dữ liệu chính thức được công bố ra công chúng và Agent được phép truy cập.

| Nhóm dữ liệu | Ký hiệu / Ticker | Nguồn dữ liệu | Tần suất | Publication Lag | Mục đích sử dụng |
|---|---|---|---|---|---|
| **Vàng (Target & Price)** | `XAU/USD`, `GC=F` | Yahoo Finance (`yfinance`) / OANDA API | 1h, 1d | ~0 phút | Tính toán Target return $y_t$, momentum, RSI, volatility |
| **Đồng USD** | DXY (`DX-Y.NYB`), EUR/USD | Yahoo Finance | 1d / 1h | ~0 phút | Đo lường sức mạnh đồng USD (Concept: *USD Weakness*) |
| **Lãi suất & Trái phiếu** | `DGS10` (10Y Yield), `DFII10` (Real Yield), `T10YIE` (Breakeven) | FRED (Federal Reserve Bank of St. Louis) | 1d | 1 ngày giao dịch ($t+1$) | Chi phí cơ hội giữ vàng (Concept: *Real Yield Pressure*) |
| **Tâm lý Rủi ro** | VIX (`^VIX`), S&P 500 (`^GSPC`) | Yahoo Finance | 1d | ~0 phút | Trạng thái Risk-on/Risk-off (Concept: *Safe-Haven Demand*) |
| **Hàng hóa liên quan** | Crude Oil (`CL=F`), Silver (`SI=F`), Tỷ lệ Gold/Silver | Yahoo Finance | 1d | ~0 phút | Tương quan hàng hóa, áp lực chi phí (Concept: *Commodity Momentum*) |
| **Kinh tế vĩ mô** | CPI YoY (`CPIAUCSL`), Thất nghiệp (`UNRATE`), Lãi suất Fed (`FEDFUNDS`) | FRED ALFRED (Vintage Data) | 1 tháng | **2 đến 6 tuần** | Chu kỳ kinh tế, chính sách tiền tệ (Concept: *Monetary Policy*, *Inflation*) |
| **Tin tức & Tâm lý** | Sentiment Score, Geopolitical Risk Index | GDELT / NewsAPI / Financial News RSS | 1d | ~0 phút | Sự kiện địa chính trị, tâm lý thị trường (Evidence & Context) |

---

### 1.2. Phân loại độ trễ công bố (Publication Lag)

1. **Dữ liệu Không trễ (Zero Lag - Market Quotes):**
   - Giá Vàng, DXY, VIX, S&P 500, Dầu, Bạc.
   - Nến ngày đóng cửa lúc 17:00 New York (22:00 UTC) $\rightarrow$ `ts_available_utc = ts_observation_utc + 15m`.
2. **Dữ liệu Trễ 1 ngày (Next-Day Lag - FRED Interest Rates):**
   - Lợi suất trái phiếu chính phủ Mỹ (`DGS10`, `DFII10`). FRED tổng hợp và công bố vào cuối ngày làm việc tiếp theo.
   - Tại ngày $t$, chỉ được phép dùng lợi suất của ngày $t-1$.
3. **Dữ liệu Trễ dài hạn (2–6 tuần - Macro Indicators):**
   - Chỉ số lạm phát CPI, tỷ lệ thất nghiệp.
   - Bắt buộc dùng **FRED ALFRED Vintages API** để truy xuất số liệu được phát hành lần đầu tại mốc $t$, không dùng số liệu đã qua điều chỉnh hồi tố (revised series).

---

### 1.3. Trục thời gian Point-in-Time Timeline

```text
Trục thời gian UTC:
─────────────────────────────────────────────────────────────────────────────►
     t - 14 ngày                         t (Thời điểm hiện tại)      t + 24 giờ
          │                                        │                      │
          ▼                                        ▼                      ▼
Số liệu CPI tháng trước                    M1 tính Feature         Giá vàng thực tế
vừa được FRED công bố                      (chỉ đọc dữ liệu        xuất hiện
(ts_available = t - 14d)                   có ts_available <= t)   (M3 lấy làm ground-truth)
          │                                        │                      │
          └────────────────────────────────────────┘                      │
                     M2 dự đoán tại mốc t                                 │
                     dùng CPI đã công bố                                  │
                               │                                          │
                               └──────────────────────────────────────────┘
                                      M3 đối soát sai số tại t + 24h
```

---

### 1.4. SLA và Quản trị chất lượng dữ liệu (Data Quality Gate)

M1 chịu trách nhiệm thiết lập các bài kiểm tra tự động trước khi ghi dữ liệu vào kho:
- **Completeness:** Không khuyết thiếu quá 0.5% số nến của Gold trong tập dữ liệu lịch sử.
- **Freshness:** Pipeline cập nhật nến Daily phải hoàn tất trước 23:00 UTC hàng ngày.
- **Range Sanity Check:**
  - $1000 \le \text{Gold (USD/oz)} \le 5000$
  - $5 \le \text{VIX} \le 150$
  - $-2.0\% \le \text{US10Y Yield} \le 15.0\%$
- **No Lookahead Imputation:** Chỉ cho phép `ffill()` tối đa 3 bars liên tiếp cho ngày nghỉ lễ; cấm tuyệt đối `bfill()` hoặc nội suy hai chiều.

---

## 2. HẠ TẦNG LƯU TRỮ & VÒNG ĐỜI DỮ LIỆU (5 TRẠM LƯU TRỮ)

### 2.1. Bản đồ luân chuyển qua 5 trạm lưu trữ

```mermaid
flowchart LR
    EXT[Nguồn ngoài<br>Yahoo, FRED] -->|Data Collector| S1[(Trạm 1: Raw DB<br>SQLite / Postgres)]
    S1 -->|Point-in-Time Builder| S2[(Trạm 2: Feature Store<br>Apache Parquet)]
    S2 -->|Batch Read| S3[Trạm 3: Model Registry<br>MLflow Artifacts]
    S3 -->|Explanation JSON| S4[Trạm 4: Agent & UI<br>Client State]
    
    EXT -.->|Ground-truth sau t+h| S5[(Trạm 5: Drift & Replay<br>DB & Parquet Store)]
    S5 -.->|Trigger Retrain| S3
```

### 2.2. Bảng phân định công nghệ lưu trữ & quyền sở hữu

| Trạm lưu trữ | Công nghệ vật lý | Vai trò trong hệ thống | Quyền sở hữu & Truy cập |
|---|---|---|---|
| **Trạm 1: Raw Storage** | SQLite / PostgreSQL | Chứa chuỗi thời gian giá thị trường và chỉ số vĩ mô nguyên bản | **M1** ghi định kỳ; **M1** đọc để trích xuất đặc trưng |
| **Trạm 2: Feature Store** | Apache Parquet (Partitioned) | Lưu trữ ma trận đặc trưng chuẩn hóa dạng bảng (Point-in-Time) | **M1** ghi; **M2** và **M3** đọc để train/predict/monitor |
| **Trạm 3: Model Registry** | MLflow Artifacts + Metadata SQLite | Lưu trữ file trọng số mô hình (`.xgb`, `.lgb`), tham số và phiên bản | **M2** ghi Candidate; **M3** promote Champion; **M1** gọi serving |
| **Trạm 4: Replay Buffer Store** | Apache Parquet | Lưu trữ các mẫu đặc trưng đại diện của các chế độ thị trường cũ (Bull/Bear/Crisis/Sideways) | **M3** quản lý, duy trì và cập nhật |
| **Trạm 5: Drift & Audit Store** | SQLite / PostgreSQL | Lưu trữ chuỗi sai số prediction thực tế ($e_t$), lịch sử drift và log audit | **M3** ghi; **M1** đọc để hiển thị dashboard giám sát |

---

## 3. CẤU TRÚC VÀ LƯỢC ĐỒ DỮ LIỆU (DATA SCHEMAS & CONTRACTS)

### 3.1. Lược đồ Dữ liệu thô (Raw Data Layer - SQL Schema)

```sql
-- Bảng lưu trữ giá thị trường nguyên bản
CREATE TABLE raw_market_quotes (
    id BIGSERIAL PRIMARY KEY,
    ticker VARCHAR(20) NOT NULL,
    ts_observation_utc TIMESTAMP WITH TIME ZONE NOT NULL,
    ts_available_utc TIMESTAMP WITH TIME ZONE NOT NULL,
    open_price NUMERIC(12, 4) NOT NULL,
    high_price NUMERIC(12, 4) NOT NULL,
    low_price NUMERIC(12, 4) NOT NULL,
    close_price NUMERIC(12, 4) NOT NULL,
    volume NUMERIC(18, 2),
    source VARCHAR(50) NOT NULL,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP,
    CONSTRAINT uq_ticker_obs UNIQUE (ticker, ts_observation_utc)
);

CREATE INDEX idx_raw_quotes_lookup ON raw_market_quotes (ticker, ts_available_utc);

-- Bảng lưu trữ chỉ số kinh tế vĩ mô có publication lag
CREATE TABLE raw_macro_series (
    id BIGSERIAL PRIMARY KEY,
    series_id VARCHAR(50) NOT NULL,
    observation_date DATE NOT NULL,
    vintage_date DATE NOT NULL, -- Ngày số liệu được công bố thực tế (Point-in-Time)
    value NUMERIC(12, 4) NOT NULL,
    source VARCHAR(50) DEFAULT 'FRED',
    CONSTRAINT uq_series_obs_vintage UNIQUE (series_id, observation_date, vintage_date)
);
```

---

### 3.2. Lược đồ Feature Store dạng cột (`features.parquet`)

Tập tin Parquet lưu trữ vector đặc trưng tại mỗi thời điểm $t$, phân nhóm theo 6 khái niệm vĩ mô:

```text
Cấu trúc 1 bản ghi Feature Vector:
├── [Khóa thời gian]: ts_utc (Timestamp UTC)
│
├── [Nhóm 1 - Động lượng & Kỹ thuật Vàng] -> Concept: Market Momentum
│   ├── gold_return_24h        : FLOAT  -- Tỷ suất sinh lời kỳ trước: (P[t-1] - P[t-2]) / P[t-2]
│   ├── gold_rsi_14            : FLOAT  -- Chỉ số RSI 14 ngày (lag 1)
│   ├── gold_macd_diff         : FLOAT  -- MACD Histogram (lag 1)
│   ├── gold_volatility_30d    -- Độ biến động lịch sử 30 ngày (lag 1)
│   └── gold_momentum_7d       : FLOAT  -- Động lượng giá 7 ngày (lag 1)
│
├── [Nhóm 2 - Đồng USD] -> Concept: USD Weakness
│   ├── dxy_return_24h         : FLOAT  -- Biến động chỉ số DXY 24h qua
│   ├── dxy_momentum_7d        : FLOAT  -- Động lượng xu hướng 7 ngày của DXY
│   └── dxy_volatility_14d     : FLOAT  -- Độ biến động chỉ số DXY
│
├── [Nhóm 3 - Lãi suất & Trái phiếu] -> Concept: Real Yield Pressure
│   ├── us10y_yield_change_24h : FLOAT  -- Biến động lợi suất 10 năm (Lag 1 ngày)
│   ├── tips_real_yield        : FLOAT  -- Lợi suất thực trái phiếu TIPS (Lag 1 ngày)
│   └── yield_curve_slope      : FLOAT  -- Độ dốc đường cong lợi suất (US10Y - US02Y)
│
├── [Nhóm 4 - Tâm lý Rủi ro] -> Concept: Safe-Haven Demand
│   ├── vix_change_24h         : FLOAT  -- Biến động chỉ số sợ hãi VIX 24h qua
│   └── sp500_return_24h       : FLOAT  -- Tỷ suất sinh lời chỉ số S&P 500
│
├── [Nhóm 5 - Hàng hóa Liên quan] -> Concept: Commodity Momentum
│   ├── oil_return_24h         : FLOAT  -- Tỷ suất sinh lời dầu WTI Crude
│   ├── silver_return_24h      : FLOAT  -- Tỷ suất sinh lời của Bạc
│   └── gold_silver_ratio      : FLOAT  -- Tỷ số giá Vàng / Bạc
│
└── [Nhóm 6 - Kinh tế Vĩ mô] -> Concept: Monetary Policy & Inflation
    ├── cpi_yoy_latest_released   : FLOAT  -- CPI YoY được công bố gần nhất trước mốc t
    └── fed_funds_rate_effective  : FLOAT  -- Lãi suất Fed thực tế tại mốc t
```

---

### 3.3. Lược đồ Biến mục tiêu (Target Variable Schema)

Mô hình dự đoán tỷ suất sinh lời dạng log-return trong khoảng thời gian $h$, tuyệt đối không dự đoán giá tuyệt đối:

```text
TABLE target_records:
  ├── ts_t: TIMESTAMP                    -- Thời điểm bắt đầu quan sát dự đoán
  ├── ts_maturity: TIMESTAMP             -- Thời điểm đáo hạn dự đoán (ts_t + 24h)
  ├── horizon_bars: INT                  -- 1 bar (Daily) hoặc 24 bars (Hourly)
  ├── price_at_t: FLOAT                  -- Giá đóng cửa vàng tại mốc t
  ├── price_at_maturity: FLOAT           -- Giá đóng cửa vàng tại mốc t + horizon
  ├── target_log_return: FLOAT           -- ln(price_at_maturity) - ln(price_at_t)
  └── target_direction: INT              -- +1 (Bullish) hoặc -1 (Bearish)
```

---

### 3.4. Hợp đồng dữ liệu Giải thích XAI (`explanation.json`)

Hợp đồng dữ liệu JSON chuẩn giữa **Module 2 (XAI)** và **Module 1 (AI Agent)**:

```json
{
  "contract_version": "1.0",
  "prediction_id": "pred_20260926_220000_xgb_v3",
  "timestamp_utc": "2026-09-26T22:00:00Z",
  "prediction": {
    "horizon": "24h",
    "expected_log_return": 0.0182,
    "direction": "bullish",
    "confidence_interval_95": [0.0041, 0.0323],
    "model_version": "xgb_v3.2",
    "algorithm": "XGBoostRegressor"
  },
  "contexts": [
    {
      "name": "USD Weakness",
      "score": 0.0102,
      "strength": "strong",
      "contributing_features": [
        {"name": "dxy_return_24h", "value": -0.0120, "shap_value": 0.0072},
        {"name": "dxy_momentum_7d", "value": -0.0085, "shap_value": 0.0030}
      ],
      "evidence": [
        "Chỉ số USD Index (DXY) giảm 1.2% trong 24 giờ qua",
        "Đà suy yếu của DXY duy trì liên tiếp 7 ngày qua"
      ]
    },
    {
      "name": "Safe-Haven Demand",
      "score": 0.0091,
      "strength": "strong",
      "contributing_features": [
        {"name": "vix_change_24h", "value": 0.1500, "shap_value": 0.0061},
        {"name": "sp500_return_24h", "value": -0.0180, "shap_value": 0.0030}
      ],
      "evidence": [
        "Chỉ số biến động thị trường VIX tăng vọt 15.0%",
        "Chỉ số S&P 500 sụt giảm 1.8% trong tâm lý phòng thủ"
      ]
    },
    {
      "name": "Real Yield Pressure",
      "score": 0.0042,
      "strength": "moderate",
      "contributing_features": [
        {"name": "us10y_yield_change_24h", "value": -0.0500, "shap_value": 0.0042}
      ],
      "evidence": [
        "Lợi suất trái phiếu chính phủ Mỹ kỳ hạn 10 năm giảm 5 điểm cơ bản"
      ]
    },
    {
      "name": "Market Momentum",
      "score": 0.0028,
      "strength": "weak",
      "contributing_features": [
        {"name": "gold_rsi_14", "value": 58.2, "shap_value": 0.0011},
        {"name": "gold_momentum_7d", "value": 0.021, "shap_value": 0.0017}
      ],
      "evidence": [
        "Chỉ số RSI 14 đạt 58.2 (vùng trung lập tích cực)",
        "Động lượng giá vàng 7 ngày duy trì mức tăng +2.1%"
      ]
    }
  ],
  "market_regime": "risk_off_usd_depreciation",
  "uncertainty": 0.32,
  "drift_status": {
    "data_drift_detected": false,
    "concept_drift_detected": false,
    "explanation_drift_detected": true,
    "explanation_drift_note": "Safe-Haven Demand contribution tăng 15% so với cửa sổ 30 ngày trước"
  },
  "disclaimer": "Kết quả thể hiện các yếu tố giải thích mô hình ML dựa trên dữ liệu quá khứ, không phải lời khuyên đầu tư tài chính."
}
```

---

### 3.5. Lược đồ Giám sát Drift & Nhật ký Model Registry (Trạm 5 & MLflow)

```sql
-- Nhật ký các sự kiện phát hiện Drift
CREATE TABLE drift_monitoring_events (
    event_id UUID PRIMARY KEY,
    timestamp_utc TIMESTAMP WITH TIME ZONE NOT NULL,
    drift_type VARCHAR(30) NOT NULL, -- 'DATA_DRIFT', 'CONCEPT_DRIFT', 'EXPLANATION_DRIFT'
    metric_name VARCHAR(50) NOT NULL, -- 'ADWIN_error', 'KS_p_value', 'JS_divergence'
    detected_value NUMERIC(10, 6) NOT NULL,
    threshold NUMERIC(10, 6) NOT NULL,
    trigger_retrain BOOLEAN DEFAULT FALSE,
    affected_features_or_concepts JSONB,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
);

-- Bảng theo dõi phả hệ và phiên bản mô hình trong Registry
CREATE TABLE model_registry_lineage (
    model_version VARCHAR(50) PRIMARY KEY, -- Ví dụ: 'xgb_v3.2'
    algorithm VARCHAR(50) NOT NULL,
    stage VARCHAR(20) NOT NULL, -- 'CHAMPION', 'CANDIDATE', 'ARCHIVED'
    trained_from_utc TIMESTAMP WITH TIME ZONE NOT NULL,
    trained_to_utc TIMESTAMP WITH TIME ZONE NOT NULL,
    walk_forward_rmse NUMERIC(10, 6) NOT NULL,
    directional_accuracy NUMERIC(6, 4) NOT NULL,
    backward_transfer_score NUMERIC(6, 4), -- Đo mức độ quên kiến thức cũ
    hyperparameters JSONB NOT NULL,
    artifact_uri VARCHAR(255) NOT NULL,
    promoted_at TIMESTAMP WITH TIME ZONE
);
```

---

## 4. KIẾN TRÚC PHÂN TẦNG VÀ RANH GIỚI 3 MODULES

### 4.1. Sơ đồ kiến trúc 6 tầng (Decoupled Architecture)

```mermaid
flowchart TB
    subgraph L6["LAYER 6: PRESENTATION & NARRATIVE (Member 1)"]
        UI["Streamlit Frontend (Dashboard & Chatbot)"]
        AGENT["AI Agent Orchestrator (LangGraph)"]
        LLM["Language Synthesizer (OpenAI API / Local LLM)"]
        FASTAPI["FastAPI Gateway (api/main.py)"]
        UI <--> FASTAPI
        FASTAPI <--> AGENT
        AGENT <--> LLM
    end

    subgraph L5["LAYER 5: CONTEXT EXPLANATION ENGINE (Member 2)"]
        TREE_SHAP["SHAP TreeExplainer"]
        CTX_ENG["Context Engine (6-8 Market Concepts)"]
        EVID_BLD["Evidence & Uncertainty Builder"]
        TREE_SHAP --> CTX_ENG --> EVID_BLD
    end

    subgraph L4["LAYER 4: CONTINUAL LEARNING & MONITORING (Member 3)"]
        DRIFT_DET["Drift Detector (D1: Evidently, D2: ADWIN, D4: JS-Div)"]
        RETRAIN_TRIG["Retraining Trigger & Controller"]
        REPLAY_BUF["Replay Buffer (Regime Samples)"]
        EVAL_CHAMP["Candidate vs Champion Evaluator"]
        MLFLOW_REG["MLflow Model Registry"]
        
        DRIFT_DET --> RETRAIN_TRIG
        RETRAIN_TRIG --> REPLAY_BUF
        RETRAIN_TRIG --> EVAL_CHAMP
        EVAL_CHAMP --> MLFLOW_REG
    end

    subgraph L3["LAYER 3: PREDICTION ENGINE (Member 2 & Member 3)"]
        OFFLINE_MODELS["Offline Batch Models (XGBoost Champion, LightGBM, RF)"]
        ONLINE_MODELS["Online Incremental Regressor (River / CapyMOA)"]
    end

    subgraph L2["LAYER 2: POINT-IN-TIME FEATURE STORE (Member 1)"]
        REGISTRY["Feature Registry & Concept Spec"]
        PT_BUILDER["Point-in-Time Builder (Zero Leakage)"]
        STORAGE_PQ["Parquet Partitioned Store"]
        REGISTRY --> PT_BUILDER --> STORAGE_PQ
    end

    subgraph L1["LAYER 1: DATA INGESTION & DATA AGENT (Member 1)"]
        COLLECTOR["Data Collection Agent (APIs & Scrapers)"]
        SCHEDULER["APScheduler (Daily / Hourly Cron)"]
        RAW_DB[("PostgreSQL / SQLite Database")]
        SCHEDULER --> COLLECTOR --> RAW_DB
    end

    %% Liên kết giữa các Layers
    RAW_DB ==> PT_BUILDER
    STORAGE_PQ ==> OFFLINE_MODELS
    STORAGE_PQ ==> ONLINE_MODELS
    OFFLINE_MODELS ==> TREE_SHAP
    OFFLINE_MODELS ==> DRIFT_DET
    EVID_BLD ==>|explanation.json| AGENT
    MLFLOW_REG ==>|Load Champion Model| OFFLINE_MODELS
    MLFLOW_REG -.->|Drift & Version API| FASTAPI
```

---

### 4.2. Ranh giới vật lý & Logic phân định giữa 3 Modules

```text
┌────────────────────────────────────────────────────────────────────────────────────────┐
│ MODULE 1: "KHO CHỨA & CỬA SỔ TƯƠNG TÁC" (Member 1)                                     │
│  - Phạm vi sở hữu: Ingestion Pipeline, Raw DB, Feature Store Parquet, FastAPI Gateway, │
│                     LangGraph Agent và Streamlit Frontend.                             │
│  - Trách nhiệm: Đảm bảo dữ liệu sạch, không rò rỉ thời gian và hiển thị trực quan.     │
└────────────────────────────────────────────────────────────────────────────────────────┘

┌────────────────────────────────────────────────────────────────────────────────────────┐
│ MODULE 2: "BỘ NÃO PHÂN TÍCH & GIẢI THÍCH NGỮ CẢNH" (Member 2)                          │
│  - Phạm vi sở hữu: Mô hình Offline (XGBoost, LightGBM, RF, Ridge), TreeSHAP Explainer, │
│                     Context Engine và JSON Explanation Builder.                         │
│  - Trách nhiệm: Tạo ra dự đoán tỷ suất sinh lời và đóng gói cấu trúc explanation.json. │
└────────────────────────────────────────────────────────────────────────────────────────┘

┌────────────────────────────────────────────────────────────────────────────────────────┐
│ MODULE 3: "CẢNH SÁT GIÁM SÁT & HUẤN LUYỆN LIÊN TỤC" (Member 3)                         │
│  - Phạm vi sở hữu: Bộ phát hiện Drift (D1-D4), Replay Buffer Store, Champion/Candidate│
│                     Evaluator, MLflow Model Registry và Online Incremental Streamer.   │
│  - Trách nhiệm: Theo dõi độ suy thoái mô hình và tự động thăng hạng mô hình mới.       │
└────────────────────────────────────────────────────────────────────────────────────────┘
```

---

## 5. CƠ CHẾ GIAO TIẾP VÀ TRUYỀN DẪN DỮ LIỆU GIỮA 3 MODULES

### 5.1. Bản đồ luồng dữ liệu liên module (Data Flow Matrix)

```text
       ┌──────────────┐
       │   MODULE 1   │ (Data Pipeline & Agent/UI)
       └──────┬───────┘
              │  ▲
(1) Parquet   │  │ (2) REST API:
Feature Store │  │     explanation.json
              ▼  │
       ┌──────────────┐           (3) Log SHAP & Metrics         ┌──────────────┐
       │   MODULE 2   │ ───────────────────────────────────────► │   MODULE 3   │
       │ (ML & XAI)   │ ◄─────────────────────────────────────── │ (Continual)  │
       └──────────────┘           (4) Signal Promote Candidate   └──────────────┘
              ▲                                                          │
              │                                                          │
              └──────────────── (5) Ground-Truth Label Stream ───────────┘
                                    & REST API: drift-status
```

| Chiều tương tác | Giao thức truyền thông | Dạng dữ liệu trao đổi | Mục đích |
|---|---|---|---|
| **M1 $\rightarrow$ M2** | File System (Parquet) | Ma trận đặc trưng `X_train`, `X_inference` | M1 cung cấp dữ liệu sạch cho M2 train và chạy inference |
| **M2 $\rightarrow$ M1** | Internal REST API | Payload `explanation.json` | M2 trả về cấu trúc giải thích cho Agent của M1 dịch ra văn bản |
| **M1 $\rightarrow$ M3** | Queue / REST API | Label thực tế $y_t$ sau khi đáo hạn $t+h$ | M1 gửi kết quả thực tế để M3 tính sai số thực nghiệm |
| **M2 $\rightarrow$ M3** | MLflow Protocol | File Artifacts, ma trận SHAP values | M3 theo dõi phân phối SHAP để đo lường Explanation Drift |
| **M3 $\rightarrow$ M2** | Registry Alias Signal | Tín hiệu `Champion_Updated` | M3 thông báo M2 tải phiên bản mô hình mới vào Serving Engine |
| **M3 $\rightarrow$ M1** | Internal REST API | Payload `drift_status.json` | M1 lấy thông tin phiên bản và cảnh báo drift hiển thị lên UI |

---

### 5.2. Đặc tả các REST API Endpoints (Pydantic Data Contracts)

#### Endpoint 1: Trích xuất Giải thích Dự đoán (M2 phục vụ M1)
- **Route:** `POST /api/v1/xai/explain`
- **Request Body:**
```json
{
  "horizon": "24h",
  "as_of_time": "2026-09-26T22:00:00Z",
  "include_evidence": true
}
```
- **Response (200 OK):** Trả về `ExplanationObject` chuẩn hóa tại [Mục 3.4](#34-hợp-đồng-dữ-liệu-giải-thích-xai-explanationjson).

#### Endpoint 2: Truy vấn Trạng thái Giám sát & Drift (M3 phục vụ M1)
- **Route:** `GET /api/v1/continual/drift-status`
- **Response (200 OK):**
```json
{
  "active_model_version": "xgb_v3.2",
  "last_retrained_at": "2026-09-20T10:00:00Z",
  "drift_summary": {
    "feature_drift": {"detected": false, "drifted_features_count": 0},
    "concept_drift": {"detected": false, "recent_mae": 0.0078, "baseline_mae": 0.0075},
    "explanation_drift": {
      "detected": true,
      "js_divergence": 0.184,
      "threshold": 0.150,
      "dominating_concept": "Safe-Haven Demand"
    }
  }
}
```

#### Endpoint 3: Kích hoạt Retrain Thủ công / Theo lịch (M3 trigger M2)
- **Route:** `POST /api/v1/continual/retrain`
- **Request Body:**
```json
{
  "trigger_reason": "EXPLANATION_DRIFT_EXCEEDED",
  "lookback_window_days": 180,
  "use_replay_buffer": true
}
```
- **Response (202 Accepted):** `{"task_id": "retrain_task_98f12a", "status": "IN_PROGRESS"}`

---

### 5.3. Cấu trúc lưu trữ tệp tin trên đĩa (Directory Layout)

```text
DATN/
├── data/
│   ├── raw/
│   │   ├── market_quotes_raw.sqlite       # M1 sở hữu (Dữ liệu giá nến)
│   │   └── macro_series_raw.sqlite        # M1 sở hữu (Dữ liệu vĩ mô FRED)
│   └── processed/
│       ├── features_point_in_time.parquet # M1 sinh, M2 & M3 đọc
│       └── replay_buffer.parquet          # M3 quản lý (Mẫu các chế độ thị trường)
└── mlruns/                                # MLflow Model Registry
    ├── models/champion/model.xgb          # Mô hình đang phục vụ dự đoán
    └── models/candidate/model.xgb         # Mô hình ứng viên đang đối đầu
```

---

### 5.4. Lược đồ trạng thái bộ nhớ điều phối Agent (LangGraph State)

```python
from typing import TypedDict, Annotated, List, Dict, Any
import operator

class AgentState(TypedDict):
    user_query: str
    chat_history: List[Dict[str, str]]
    market_snapshot: Dict[str, Any]       # Dữ liệu lấy từ Data Ingestion (M1)
    prediction_result: Dict[str, Any]     # Kết quả dự đoán từ Model Engine (M2)
    explanation_object: Dict[str, Any]    # Bản ghi JSON lấy từ XAI Engine (M2)
    drift_metadata: Dict[str, Any]        # Thông tin lấy từ Drift Monitor (M3)
    llm_synthesized_response: str         # Câu trả lời tự nhiên do LLM phiên dịch
    errors: Annotated[List[str], operator.add]
```

---

## 6. CÔNG NGHỆ SỬ DỤNG GIỮA 3 MODULES

| Phân hệ kiến trúc | Công nghệ & Thư viện | Module phụ trách |
|---|---|---|
| **Thu thập & Lưu trữ thô** | `yfinance`, FRED API Client, `sqlite3`, PostgreSQL | Module 1 |
| **Lưu trữ Feature Store dạng cột** | Apache Parquet, `pyarrow`, `pandas` | Module 1 |
| **API Gateway & Data Validation** | FastAPI, `uvicorn`, Pydantic v2 | Module 1 |
| **Điều phối Agent & Narrative** | LangGraph, LangChain-Core, OpenAI SDK | Module 1 |
| **Giao diện người dùng** | Streamlit, Plotly, Streamlit-Chat | Module 1 |
| **Mô hình học máy Offline** | XGBoost, LightGBM, Scikit-learn (Random Forest, Ridge) | Module 2 |
| **Tối ưu siêu tham số** | Optuna | Module 2 |
| **Explainable AI (XAI)** | SHAP (`TreeExplainer`) | Module 2 |
| **Giám sát Drift & Phân phối** | Evidently AI, SciPy (Jensen-Shannon Divergence, KS-Test) | Module 3 |
| **Học trực tuyến (Online Learning)**| River (hoặc CapyMOA Streaming Regressor) | Module 3 |
| **Quản lý Vòng đời & Model Registry**| MLflow (Tracking, Artifacts, Model Registry) | Module 3 |
| **Kiểm thử tự động & Chốt chặn** | Pytest (Kiểm tra Data Leakage và Schema) | Cả 3 Modules |

---

## 7. CHỐT CHẶN BẢO ĐẢM KHÔNG RÒ RỈ DỮ LIỆU (ZERO-LEAKAGE AUDIT)

Hệ thống thiết lập bộ chốt chặn kiến trúc tự động (`tests/test_leakage.py`) để ngăn chặn việc sử dụng dữ liệu tương lai:

```mermaid
flowchart LR
    A[Feature Store Parquet] --> B{Shift Test}
    B -->|Dịch Target lùi 1 bar| C[Metrics tụt giảm nghiêm trọng]
    
    A --> D{Future-Null Test}
    D -->|Set Data sau t = NaN| E[Feature tại t tạo thành công 100%]
    
    A --> F{Purge & Embargo Check}
    F -->|Assert Train/Test gap| G["max(train_ts) + h <= min(test_ts)"]
    
    A --> H{Metric Guard}
    H -->|Directional Acc > 65%| I[FAILED: Cảnh báo rò rỉ dữ liệu tương lai]
```

1. **Shift Test:** Dịch target $y$ lùi 1 chu kỳ ($t-1$). Nếu mô hình vẫn đạt kết quả tốt $\rightarrow$ Lập tức ngắt build vì chắc chắn có rò rỉ dữ liệu tương lai.
2. **Future-Null Guard:** Đặt toàn bộ dữ liệu từ $t+1$ thành `NaN`. Pipeline Feature tại thời điểm $t$ vẫn phải tạo ra dữ liệu bình thường.
3. **Purge & Embargo Assertion:** Khoảng cách thời gian giữa tập Train và tập Test luôn phải $\ge h$ bars.
4. **Metric Threshold Guard:** Nếu Directional Accuracy $> 65\%$ hoặc $R^2 > 0.3$ trên tập test, hệ thống tự động đánh dấu cảnh báo điều tra rò rỉ dữ liệu.

# XÂY DỰNG AI AGENT DỰ ĐOÁN GIÁ VÀNG VỚI CONTINUAL LEARNING VÀ CONTEXT-LEVEL EXPLAINABLE AI

---

## 1. Tổng quan đề tài

### 1.1. Mục tiêu

Xây dựng một AI Agent có khả năng:

1. Thu thập và tổng hợp dữ liệu liên quan đến thị trường vàng.
2. Dự đoán biến động giá vàng trong một khoảng thời gian xác định.
3. Giải thích prediction ở cấp **context**, thay vì chỉ hiển thị feature importance.
4. Liên kết prediction với các market concepts có ý nghĩa với con người.
5. Tiếp tục cập nhật mô hình khi dữ liệu thị trường mới xuất hiện.
6. Phát hiện khi thị trường thay đổi regime/data distribution.
7. Sinh ra câu trả lời tự nhiên cho người dùng thông qua AI Agent.

### 1.2. Ví dụ output mong muốn

Thay vì chỉ trả:

> Gold price prediction: +1.8%

hệ thống phải có khả năng trả:

> **Prediction:** Giá vàng dự kiến tăng 1.8% trong 24 giờ tới.
>
> **Context:** Thị trường hiện tại đang có xu hướng hỗ trợ giá vàng.
>
> **Các yếu tố chính:**
>
> * USD weakness: mạnh
> * Falling real yields: vừa
> * Safe-haven demand: mạnh
> * Momentum: vừa
>
> **Evidence:**
>
> * DXY đang giảm.
> * Real yield giảm.
> * VIX tăng.
> * Gold momentum đang tích cực.
>
> **Model explanation:** Các tín hiệu trên là những yếu tố đóng góp lớn nhất vào prediction hiện tại.
>
> **Uncertainty:** Prediction có độ tin cậy trung bình vì thị trường đang biến động mạnh.
>
> **Warning:** Explanation thể hiện cách model sử dụng các tín hiệu để dự đoán, không phải bằng chứng về quan hệ nhân quả.

---

## 2. Phạm vi hệ thống

Hệ thống được chia thành 6 layer:

```text
┌───────────────────────────────────────────────────────┐
│                    AI AGENT / LLM                     │
│        Natural-language reasoning & interaction       │
└──────────────────────────┬────────────────────────────┘
                           │
┌──────────────────────────▼────────────────────────────┐
│                 EXPLANATION ENGINE                    │
│  Context explanation + evidence + uncertainty        │
└──────────────────────────┬────────────────────────────┘
                           │
┌──────────────────────────▼────────────────────────────┐
│                  CONTEXT ENGINE                       │
│                                                       │
│ USD Weakness | Real Yield | Safe Haven | Momentum    │
│ Inflation    | Monetary Policy | Risk Sentiment      │
└──────────────────────────┬────────────────────────────┘
                           │
┌──────────────────────────▼────────────────────────────┐
│                 PREDICTION MODEL                      │
│        XGBoost / LightGBM / baseline models           │
│                                                       │
│          Gold return / direction prediction           │
└──────────────────────────┬────────────────────────────┘
                           │
              ┌────────────┴────────────┐
              │                         │
┌─────────────▼─────────────┐ ┌─────────▼──────────────┐
│     MARKET DATA           │ │     NEWS / MACRO DATA  │
│ Gold / DXY / Yield / VIX │ │ Fed / CPI / News etc.  │
└───────────────────────────┘ └────────────────────────┘

                           ▲
                           │
                CONTINUAL LEARNING
                           │
                 New data / feedback
                           │
                 Drift detection
                           │
                 Model retraining
```

---

## 3. Ý tưởng XAI chính: Context-level Explanation

### 3.1. Vấn đề của feature-level XAI

SHAP có thể cho:

```text
DXY              -0.31
Real Yield       -0.25
VIX              +0.21
Momentum         +0.17
Oil              +0.08
```

Nhưng người dùng khó hiểu:

> "Vậy thị trường đang ở trạng thái gì?"

Do đó hệ thống bổ sung một lớp **Context Engine**.

---

## 4. Context Engine

Context Engine ánh xạ nhiều features thành các market concepts.

Ví dụ:

```text
                    FEATURES
                       │
        ┌──────────────┼──────────────┐
        │              │              │
       DXY          Real Yield       VIX
        │              │              │
        ▼              ▼              ▼
  USD Weakness    Yield Pressure   Risk Sentiment
        │              │              │
        └──────────────┼──────────────┘
                       ▼
                MARKET CONTEXT
                       │
              Safe Haven Demand
                       │
                       ▼
                 Gold Forecast
```

### 4.1. Bộ concepts đề xuất

Trong phiên bản đầu tiên chỉ cần 6–8 concepts:

| Concept             | Ý nghĩa                                             |
| ------------------- | --------------------------------------------------- |
| USD Weakness        | USD suy yếu, thường hỗ trợ giá vàng                 |
| Real Yield Pressure | Thay đổi real yield và opportunity cost của vàng    |
| Safe-Haven Demand   | Nhu cầu trú ẩn khi risk-off                         |
| Inflation Pressure  | Áp lực lạm phát                                     |
| Monetary Policy     | Kỳ vọng về chính sách tiền tệ/Fed                   |
| Market Momentum     | Xu hướng và động lượng của vàng                     |
| Risk Sentiment      | Risk-on/risk-off của thị trường                     |
| Central Bank Demand | Tín hiệu liên quan đến nhu cầu ngân hàng trung ương |

Không nhất thiết phải có dữ liệu trực tiếp cho từng concept.

### 4.2. Ví dụ tính điểm Context

```text
USD Weakness
    =
DXY trend
+ DXY momentum
+ EUR/USD
+ USD volatility
```

hoặc:

```text
Safe-Haven Demand
    =
VIX
+ equity drawdown
+ Treasury demand
+ geopolitical-news score
```

Các công thức ban đầu có thể là rule-based hoặc weighted scoring. Sau đó nhóm có thể thử học trọng số từ historical data.

---

## 5. Kiến trúc XAI & Minh họa luồng dữ liệu

XAI không để LLM tự suy luận explanation. Luồng chính sẽ đi từ dữ liệu thô qua Model, qua SHAP, rồi gom nhóm tại Context Engine trước khi giao cho LLM.

### 5.1. Luồng chính

```text
Raw Data
   ↓
Feature Engineering
   ↓
Prediction Model
   ↓
SHAP
   ↓
Feature Contributions
   ↓
Context Engine
   ↓
Market Concepts
   ↓
Evidence Retrieval
   ↓
Explanation Object
   ↓
LLM
   ↓
Natural Language Explanation
```

### 5.2. Minh họa luồng dữ liệu (Data & Code Example)

**Bước 1: Input dạng bảng đưa vào mô hình & SHAP**

Dữ liệu đầu vào cho Feature XAI (SHAP) phải là ma trận số dạng bảng 2 chiều chuẩn hóa.

```python
import pandas as pd

# Mẫu dữ liệu quan sát tại thời điểm t
X_sample = pd.DataFrame([{
    "dxy_return_24h": -0.012,     # USD giảm 1.2%
    "us10y_yield_change": -0.05,  # Lợi suất trái phiếu giảm
    "vix_change": 0.15,           # Chỉ số biến động VIX tăng 15%
    "gold_rsi_14": 58.0,          # RSI vàng
    "oil_return_24h": 0.008       # Giá dầu tăng nhẹ
}])
```

**Bước 2: SHAP tính toán Feature Attribution**

SHAP xuất ra giá trị đóng góp của từng cột vào dự đoán:

```python
shap_values_output = {
    "dxy_return_24h": 0.007,      # Đóng góp +0.7% vào đà tăng của vàng
    "vix_change": 0.006,          # Đóng góp +0.6%
    "us10y_yield_change": 0.004,  # Đóng góp +0.4%
    "gold_rsi_14": 0.001
}
```

**Bước 3: Context Engine tổng hợp thành Market Context Object**

Các feature liên quan được gom vào các khái niệm vĩ mô và chuyển đổi thành dạng JSON để LLM diễn giải tự nhiên.

Ví dụ Explanation Object:

```json
{
  "prediction": {
    "horizon": "24h",
    "expected_return": 0.018
  },

  "contexts": [
    {
      "name": "USD Weakness",
      "score": 0.78,
      "strength": "strong",
      "evidence": [
        "DXY -1.2%",
        "DXY momentum negative"
      ]
    },

    {
      "name": "Safe-Haven Demand",
      "score": 0.71,
      "strength": "strong",
      "evidence": [
        "VIX +15%",
        "Equity market declining"
      ]
    },

    {
      "name": "Real Yield Pressure",
      "score": 0.56,
      "strength": "moderate",
      "evidence": [
        "10Y real yield declining"
      ]
    }
  ],

  "uncertainty": 0.32
}
```

LLM chỉ chuyển object này thành ngôn ngữ tự nhiên, giúp giảm thiểu nguy cơ LLM tự bịa (hallucinate) nguyên nhân cho prediction.

---

## 6. Prediction Model

### 6.0. Có bắt buộc phải train model không?

**Có, bắt buộc phải train.** Bài toán Tabular ML trên dữ liệu tài chính không có mô hình pre-trained tải về là dùng ngay được. Thư viện XGBoost chỉ cung cấp khung thuật toán, nếu không gọi `model.fit(X_train, y_train)` thì model hoàn toàn rỗng. Hơn nữa, thư viện SHAP (`TreeExplainer`) bắt buộc phải đọc cây quyết định từ một model đã được fit dữ liệu thì mới tính toán được mức độ đóng góp (feature attribution).

### 6.1. Target

Không nên bắt đầu bằng việc dự đoán trực tiếp giá tuyệt đối:

```text
Gold price tomorrow = $xxxx
```

Nên ưu tiên dự đoán tỷ suất sinh lời:

```text
Target = Gold return over next 24h
```

Ví dụ:

```text
y(t) = [Gold(t+24h) - Gold(t)] / Gold(t)
```

Sau đó có thể mở rộng:

```text
1h return
24h return
3-day return
7-day return
```

### 6.2. Baseline & Candidate Models

"Candidate model" đại diện cho các mô hình ứng viên được thử nghiệm hoặc huấn luyện lại.

Bắt đầu với:

* **Linear Regression:** Baseline đơn giản nhất.
* **Random Forest:** Tree-based baseline.
* **XGBoost hoặc LightGBM:** Mô hình chính có hiệu năng tốt nhất.

Sau đó chọn XGBoost hoặc LightGBM làm model chính nếu validation cho kết quả tốt.

Trong quá trình Continual Learning (Week 6–7), khi phát hiện data drift, hệ thống tự động train một phiên bản mô hình mới bằng dữ liệu gần nhất. Phiên bản này gọi là **Candidate Model**, sẽ đối đầu với mô hình đang chạy thực tế (**Champion Model**).

Không nên dành phần lớn 2 tháng để thử quá nhiều deep-learning architecture.

---

## 7. Feature Engineering

Các nhóm feature:

### Gold

* price
* return
* rolling return
* volatility
* RSI
* MACD
* moving average
* momentum

### USD

* DXY
* DXY return
* DXY volatility
* DXY momentum

### Interest Rate

* US 10Y yield
* real yield nếu lấy được
* yield change

### Risk

* VIX
* S&P 500 return
* equity volatility

### Commodities

* Oil
* Silver

### Macro

* CPI
* unemployment
* Fed rate
* Fed expectation

### News

* news sentiment
* event category
* geopolitical-risk score

Trong phạm vi 2 tháng, news nên được dùng ở mức vừa phải. Có thể bắt đầu bằng sentiment/event score thay vì xây một hệ thống NLP quá phức tạp.

---

## 8. Continual Learning

### 8.1. Mục tiêu

Model phải có khả năng thích nghi với dữ liệu mới.

```text
New Market Data
       ↓
Prediction
       ↓
Actual Outcome
       ↓
Calculate Error
       ↓
Store Experience
       ↓
Drift Detection
       ↓
Retraining Decision
       ↓
Candidate Model
       ↓
Validation
       ↓
Model Registry
       ↓
Deploy
```

### 8.2. Không retrain sau mỗi prediction

Không nên liên tục train → replace model mỗi khi có dữ liệu mới.

Không nên:

```text
new data
  ↓
train
  ↓
replace model
```

Nên áp dụng cơ chế Trigger:

```text
new data
   ↓
drift?
   ├── No → continue current model (Champion)
   │
   └── Yes
        ↓
    retrain candidate
        ↓
    evaluate
        ↓
    compare with champion
        ↓
    deploy only if validation passes
```

### 8.3. Model versioning

Sử dụng MLflow lưu lại từng phiên bản:

```text
Model v1
Model v2
Model v3
...
```

Mỗi version lưu:

* training period
* features
* hyperparameters
* validation metrics
* explanation statistics
* drift statistics

---

## 9. Explanation Drift

Đây là phần mở rộng rất đáng giá của project.

Không chỉ monitor:

> Model accuracy có giảm không?

mà monitor:

> **Model đang sử dụng context khác trước không?**

Ví dụ:

### Tháng 1

```text
USD Weakness       45%
Real Yield          30%
Momentum             15%
Safe Haven           10%
```

### Tháng 2

```text
Safe Haven           38%
USD Weakness         25%
Central Bank Demand  20%
Real Yield           12%
Momentum              5%
```

Hệ thống có thể báo:

```text
Explanation Drift Detected

Safe-Haven contribution increased significantly.

Possible regime change.
```

Đây là một điểm khác biệt quan trọng so với một project chỉ dùng SHAP.

---

## 10. Vai trò của AI Agent

AI Agent không phải là mô hình ML trực tiếp dự đoán giá, mà nằm ở tầng trên cùng (Orchestration & Reasoning Layer), đứng giữa người dùng và toàn bộ hệ thống ML/XAI.

Nó đóng vai trò orchestration:

**Nhiệm vụ điều phối:** Gọi các API/tools nội bộ (ví dụ: `get_prediction()`, `get_xai_explanation()`, `get_market_context()`, `retrieve_relevant_news()`).

**Nhiệm vụ diễn giải (Language Synthesizer):** Nhận JSON từ XAI Engine rồi dùng LLM chuyển đổi thành câu trả lời tự nhiên có bằng chứng, đảm bảo không tự bịa số liệu.

```text
User
 │
 │ "Why do you predict gold will rise?"
 ▼
AI Agent
 │
 ├── get_latest_market_data()
 │
 ├── get_prediction()
 │
 ├── get_xai_explanation()
 │
 ├── get_market_context()
 │
 ├── retrieve_relevant_news()
 │
 └── generate_answer()
 │
 ▼
Explanation
```

Ví dụ user hỏi:

> "Tại sao vàng tăng?"

Agent trả lời dựa trên:

1. Prediction model.
2. SHAP contribution.
3. Context Engine.
4. Current market evidence.
5. News/macro evidence.

Không cho LLM tự tạo numerical prediction.

---

## 11. Phân chia nhóm 3 người

### Member 1 — Thu thập & Xử lý Dữ liệu + Data Agent + AI Agent & Frontend

**Responsibilities:**

**Phần Data (Week 1–4):**

* Xác định danh sách features cần thiết (Gold, DXY, US10Y Yield, VIX, Oil, Silver, S&P 500, CPI, Fed Rate...)
* Thu thập dữ liệu lịch sử (historical data) — càng gần hiện tại càng tốt
* Data cleaning, timestamp alignment, missing-value handling
* Feature engineering (RSI, MACD, rolling returns, volatility, momentum...)
* **Xây dựng Data Collection Agent** — một agent/service tự động thu thập dữ liệu mới theo lịch trình (scheduled scraping/API polling)
* Xây dựng data pipeline: raw → processed → feature store
* Thiết kế schema database (PostgreSQL/SQLite)

**Phần AI Agent & Frontend (Week 5–7):**

* **AI Agent orchestration** — xây dựng luồng điều phối bằng LangGraph
* Tool integration: kết nối Agent với các API nội bộ (`get_prediction()`, `get_xai_explanation()`, `get_market_data()`, `retrieve_news()`)
* **LLM integration** — tích hợp LLM (OpenAI API hoặc tương đương) để Agent dùng làm Language Synthesizer
* Frontend/Dashboard UI (Streamlit hoặc React)
* API backend (FastAPI) — data serving + orchestration endpoint
* User interaction & visualization

**Deliverables:**

* `data_pipeline/` — pipeline thu thập & xử lý dữ liệu
* `data_agent/` — agent tự động thu thập dữ liệu trực tuyến
* `features/` — feature engineering module
* `agent/` — LangGraph agent orchestration, tools, prompts
* `api/` — FastAPI backend
* `frontend/` — Streamlit/React UI
* Dataset lịch sử đầy đủ & cơ chế cập nhật liên tục

**Độ khó: ⭐⭐⭐⭐ (Khá)**

Hai phase (Data → Agent) diễn ra tuần tự, không chồng chéo. Data Collection Agent cần scheduling, error handling, rate limiting. AI Agent cần hiểu rõ output từ Member 2 (Explanation Object).

---

### Member 2 — Model Offline + XAI + LLM Explanation

**Responsibilities:**

* Xây dựng & so sánh nhiều thuật toán ML:
  * Linear Regression (baseline)
  * Random Forest (baseline)
  * **Gradient Boosting** (sklearn)
  * **AdaBoost** (sklearn)
  * **XGBoost**
  * **LightGBM**
* Hyperparameter tuning (GridSearch / Optuna)
* Evaluation framework: MAE, RMSE, MAPE, Directional Accuracy
* Backtesting trên các giai đoạn thời gian khác nhau
* **SHAP integration** (TreeExplainer cho tree-based models)
* **Context Engine** — gom nhóm SHAP values thành Market Concepts
* Feature → Concept mapping & scoring
* Explanation Object generation (JSON structured output)
* **Dùng LLM diễn giải Explanation Object thành ngôn ngữ tự nhiên cho người dùng**

**Deliverables:**

* `models/` — tất cả model implementations & comparison
* `xai/` — SHAP explainer, context engine, concept mapper, LLM explanation generator
* Experiment notebook so sánh thuật toán
* Model selection report
* Explanation API (trả JSON + natural language explanation)

**Độ khó: ⭐⭐⭐⭐ (Khá - Khó)**

Phải train, tune & so sánh nhiều model. Context Engine + LLM Explanation là **điểm nhấn học thuật** của project.

Đây là phần nghiên cứu chính của project.

---

### Chi tiết: Context Engine + LLM Explanation hoạt động như thế nào?

Đây là phần cốt lõi XAI của hệ thống. Luồng hoạt động gồm **4 bước**:

```text
Bước 1          Bước 2              Bước 3              Bước 4
─────────       ──────────          ──────────           ──────────
Raw Features    SHAP Values         Context Scores       LLM Explanation
(số liệu)      (đóng góp từng      (điểm theo           (diễn giải
                 feature)            market concept)      tự nhiên)
```

**Bước 1 — Input: Dữ liệu dạng bảng đưa vào model**

```python
X_sample = {
    "dxy_return_24h": -0.012,     # USD giảm 1.2%
    "dxy_momentum_7d": -0.008,    # DXY đà giảm 7 ngày
    "us10y_yield_change": -0.05,  # Yield trái phiếu giảm
    "vix_change": 0.15,           # VIX tăng 15%
    "sp500_return_24h": -0.018,   # S&P giảm 1.8%
    "gold_rsi_14": 58.0,          # RSI vàng
    "gold_momentum_7d": 0.02,     # Momentum vàng tích cực
    "oil_return_24h": 0.008       # Giá dầu tăng nhẹ
}
```

**Bước 2 — SHAP tính Feature Attribution**

```python
shap_values = {
    "dxy_return_24h":      +0.007,   # DXY giảm → đẩy gold lên +0.7%
    "dxy_momentum_7d":     +0.003,   # DXY đà giảm → +0.3%
    "us10y_yield_change":  +0.004,   # Yield giảm → +0.4%
    "vix_change":          +0.006,   # VIX tăng → +0.6%
    "sp500_return_24h":    +0.003,   # S&P giảm → +0.3%
    "gold_rsi_14":         +0.001,   # RSI → +0.1%
    "gold_momentum_7d":    +0.002,   # Momentum → +0.2%
    "oil_return_24h":      -0.001    # Oil → -0.1%
}
```

**Bước 3 — Context Engine: Gom nhóm features → Market Concepts**

```python
CONCEPT_MAPPING = {
    "USD Weakness": {
        "features": ["dxy_return_24h", "dxy_momentum_7d"],
        "description": "USD suy yếu → hỗ trợ giá vàng"
    },
    "Real Yield Pressure": {
        "features": ["us10y_yield_change"],
        "description": "Lợi suất thực giảm → giảm opportunity cost giữ vàng"
    },
    "Safe-Haven Demand": {
        "features": ["vix_change", "sp500_return_24h"],
        "description": "Thị trường risk-off → nhu cầu trú ẩn vào vàng tăng"
    },
    "Market Momentum": {
        "features": ["gold_rsi_14", "gold_momentum_7d"],
        "description": "Xu hướng và động lượng kỹ thuật của vàng"
    }
}
```

Với mỗi concept, cộng tổng SHAP values của các features thuộc concept:

```python
context_scores = {
    "USD Weakness":        0.010,  # strong
    "Safe-Haven Demand":   0.009,  # strong
    "Real Yield Pressure": 0.004,  # moderate
    "Market Momentum":     0.003,  # weak
}
```

Kết quả đóng gói thành Explanation Object (JSON):

```json
{
  "prediction": {
    "horizon": "24h",
    "expected_return": 0.018,
    "direction": "bullish",
    "model_version": "v3",
    "algorithm": "XGBoost"
  },
  "contexts": [
    {
      "name": "USD Weakness",
      "score": 0.010,
      "strength": "strong",
      "contributing_features": [
        {"name": "dxy_return_24h", "value": -0.012, "shap": 0.007},
        {"name": "dxy_momentum_7d", "value": -0.008, "shap": 0.003}
      ],
      "evidence": ["DXY giảm 1.2% trong 24h", "DXY momentum 7 ngày âm"]
    },
    {
      "name": "Safe-Haven Demand",
      "score": 0.009,
      "strength": "strong",
      "contributing_features": [
        {"name": "vix_change", "value": 0.15, "shap": 0.006},
        {"name": "sp500_return_24h", "value": -0.018, "shap": 0.003}
      ],
      "evidence": ["VIX tăng 15%", "S&P 500 giảm 1.8%"]
    },
    {
      "name": "Real Yield Pressure",
      "score": 0.004,
      "strength": "moderate",
      "contributing_features": [
        {"name": "us10y_yield_change", "value": -0.05, "shap": 0.004}
      ],
      "evidence": ["Lợi suất trái phiếu 10Y giảm 5 bps"]
    },
    {
      "name": "Market Momentum",
      "score": 0.003,
      "strength": "weak",
      "contributing_features": [
        {"name": "gold_rsi_14", "value": 58.0, "shap": 0.001},
        {"name": "gold_momentum_7d", "value": 0.02, "shap": 0.002}
      ],
      "evidence": ["RSI 14 ngày = 58 (trung tính)", "Momentum 7 ngày +2%"]
    }
  ],
  "uncertainty": 0.32,
  "drift_status": "no_drift_detected"
}
```

**Bước 4 — LLM diễn giải thành ngôn ngữ tự nhiên**

Explanation Object (JSON) được gửi cho LLM kèm system prompt có cấu trúc. LLM **chỉ được phép diễn giải dữ liệu có sẵn trong JSON**, không được tự bịa số liệu:

```python
SYSTEM_PROMPT = """
Bạn là một chuyên gia phân tích thị trường vàng. 
Dựa HOÀN TOÀN vào Explanation Object bên dưới, hãy viết một bản giải thích 
ngắn gọn, dễ hiểu cho người dùng.

Quy tắc:
- KHÔNG tự thêm số liệu không có trong dữ liệu
- KHÔNG đưa ra lời khuyên đầu tư
- Phải đề cập uncertainty / độ tin cậy
- Phải phân biệt rõ "model explanation" vs "investment advice"
- Trình bày theo thứ tự: Prediction → Context chính → Evidence → Uncertainty → Disclaimer
"""
```

Ví dụ output LLM cho người dùng:

> **Dự đoán:** Giá vàng dự kiến tăng khoảng 1.8% trong 24 giờ tới (mô hình XGBoost v3).
>
> **Bối cảnh thị trường:**
>
> 1. **Đồng USD suy yếu (mạnh):** DXY giảm 1.2% trong 24h, đà giảm kéo dài 7 ngày.
> 2. **Nhu cầu trú ẩn an toàn (mạnh):** VIX tăng 15%, S&P 500 giảm 1.8%.
> 3. **Áp lực lợi suất thực (vừa phải):** Lợi suất trái phiếu 10Y giảm 5 bps.
>
> **Độ tin cậy:** Trung bình (uncertainty = 0.32).
>
> ⚠️ *Đây là giải thích cách model sử dụng các tín hiệu thị trường, không phải lời khuyên đầu tư.*

Phân ranh giới M1 vs M2 ở bước 4: M2 thiết kế prompt template, quy tắc diễn giải, và test chất lượng output LLM → xuất ra Explanation API. M1 tích hợp Explanation API vào AI Agent (LangGraph) để trả kết quả cho người dùng qua UI.

```text
┌─────────────────┐    ┌──────────────────┐    ┌──────────────────────┐    ┌─────────────────────┐
│   Raw Features   │    │   SHAP Values    │    │   Context Engine     │    │    LLM Synthesizer  │
│                  │    │                  │    │                      │    │                     │
│ dxy: -0.012      │──▶│ dxy: +0.007      │──▶│ USD Weakness: 0.010  │──▶│ "Đồng USD suy yếu   │
│ vix: +0.15       │    │ vix: +0.006      │    │ Safe Haven:   0.009  │    │  đang hỗ trợ giá    │
│ yield: -0.05     │    │ yield: +0.004    │    │ Real Yield:   0.004  │    │  vàng tăng..."      │
│ ...              │    │ ...              │    │ Momentum:     0.003  │    │                     │
│                  │    │                  │    │                      │    │ + Evidence           │
│ Prediction Model │    │   TreeExplainer  │    │ JSON Explanation Obj │    │ + Uncertainty        │
│ (XGBoost)        │    │                  │    │                      │    │ + Disclaimer         │
└─────────────────┘    └──────────────────┘    └──────────────────────┘    └─────────────────────┘
     Bước 1                 Bước 2                   Bước 3                     Bước 4
   (M2: Model)           (M2: SHAP)            (M2: Context Engine)        (M2 tạo template,
                                                                            M1 tích hợp vào Agent)
```

---

### Member 3 — Online Learning + Continual Learning

**Responsibilities:**

* Thiết kế pipeline Continual Learning:
  * Drift detection (Evidently AI) — data drift & prediction drift
  * **Explanation drift** — theo dõi thay đổi context contribution theo thời gian
  * Retraining trigger (khi nào cần train lại)
  * Champion-Challenger framework (candidate model vs current model)
* **Online Learning** experiments:
  * River framework cho incremental learning
  * So sánh online model vs offline retrained model
* Model versioning & registry (MLflow)
* Evaluation: Static Model vs Continual Learning Model qua nhiều periods
* Stability analysis — đảm bảo retrain không gây instability

**Deliverables:**

* `continual_learning/` — drift detection, retraining pipeline, evaluator
* `online_learning/` — River-based incremental models
* `model_registry/` — MLflow integration
* Drift dashboard (visualization)
* Experiment report: Static vs Continual vs Online

**Độ khó: ⭐⭐⭐⭐⭐ (Khó)**

Online learning trên dữ liệu tài chính là bài toán phức tạp. Drift detection cần chọn đúng metrics & thresholds. Explanation drift là concept mới, ít tài liệu tham khảo.

---

## 12. Timeline — 8 tuần

### Week 1 — Research + Setup + Architecture

**Cả nhóm:**

* Chốt problem definition, prediction horizon (1h / 24h / 3d / 7d).
* Chốt danh sách data sources & features.
* Thiết kế system architecture.
* Định nghĩa market concepts (6–8 concepts).
* Setup Git/GitHub, môi trường Python, MLflow.
* Thiết kế database schema.

**Member 1:** Khảo sát & chọn data APIs (yfinance, Alpha Vantage, FRED...), prototype thu thập 1–2 nguồn.

**Member 2:** Đọc tài liệu SHAP, Concept-based XAI; thiết kế feature → concept mapping draft.

**Member 3:** Đọc tài liệu River, Evidently, MLflow; thiết kế continual learning pipeline draft.

**Deliverable:**

```text
Architecture v1
Dataset specification
Concept specification
Project repository
```

---

### Week 2 — Data Pipeline + Baseline Exploration

**Member 1:** Thu thập historical data đầy đủ (Gold, DXY, Yield, VIX, Oil, S&P 500...). Cleaning, alignment, missing-value handling. Bắt đầu feature engineering cơ bản.

**Member 2:** Xây Linear Regression & Random Forest baselines trên Dataset v1. Setup evaluation framework (MAE, RMSE, Direction Acc).

**Member 3:** Setup MLflow tracking server. Prototype drift detection pipeline với Evidently trên synthetic/sample data.

**Deliverable:** Dataset v1 + Baseline results notebook + MLflow prototype.

---

### Week 3 — Feature Engineering + Multi-Model Training

**Member 1:** Feature engineering đầy đủ: RSI, MACD, momentum, rolling returns, volatility, cross-asset features. Bắt đầu thiết kế Data Collection Agent.

**Member 2:** Train & compare: Gradient Boosting, AdaBoost, XGBoost, LightGBM. Hyperparameter tuning (Optuna). Bắt đầu tích hợp SHAP.

**Member 3:** Prototype online learning với River (SGDRegressor, HoeffdingTree...) trên gold return data.

**Deliverable:** Feature store v1 + Model comparison report + Online learning prototype.

---

### Week 4 — XAI + Context Engine + Data Agent

**Member 1:** Hoàn thành Data Collection Agent (scheduled data fetching, error handling, auto-update database). Test agent chạy liên tục.

**Member 2 — trọng tâm:** Xây Context Engine: SHAP → Concept Mapper → Context Score → Explanation Object (JSON). Bắt đầu LLM explanation prompt design.

**Member 3:** Tích hợp drift detection thực tế trên data từ M1. Kết nối MLflow model logging từ M2.

**Deliverable:** Data Agent v1 + Context-level XAI v1 + Drift detection v1.

---

### Week 5 — Agent Skeleton + Continual Learning + LLM Explanation

**Member 1 — bắt đầu Agent:** Cải thiện data agent v2. Bắt đầu xây AI Agent skeleton (LangGraph, tool definitions). Thiết kế API contract.

**Member 2:** Hoàn thiện LLM explanation (prompt template, quy tắc, test output). Improve Context Engine: evidence retrieval, uncertainty estimation.

**Member 3 — trọng tâm:** Xây full Continual Learning pipeline: Drift → Trigger → Retrain Candidate → Evaluate → Champion/Challenger → MLflow Registry. Bắt đầu Explanation Drift tracking.

**Deliverable:** Data Agent v2 + Agent skeleton + XAI v2 + LLM Explanation v1 + Continual Learning MVP.

---

### Week 6 — Integration

**Member 1 — trọng tâm:** Tích hợp AI Agent hoàn chỉnh: LangGraph + tool bindings (gọi Prediction API, XAI API, Data API). Xây basic Streamlit UI. FastAPI backend.

**Member 2:** Xây Explanation API (FastAPI endpoint). Hỗ trợ M1 tích hợp XAI vào Agent.

**Member 3:** Tích hợp Continual Learning vào pipeline chung. Drift dashboard.

Week 6 là tuần tích hợp quan trọng — tất cả modules phải kết nối được. Ưu tiên pipeline hoạt động end-to-end trước khi polish UI.

**Deliverable:** Agent MVP + UI v1 + XAI API + CL integration.

---

### Week 7 — Evaluation + Polish

**Cả nhóm tập trung đánh giá:**

**Prediction (M2):**

* MAE, RMSE, MAPE, Directional Accuracy (so sánh 6 algorithms)

**XAI (M2):**

* explanation consistency
* faithfulness
* concept correctness
* human evaluation

**Continual Learning (M3):**

* Static vs Continual performance
* drift response
* model stability

**Explanation Drift (M3):**

* Context contribution over time
* regime change detection

**Data Pipeline (M1):**

* coverage, freshness, reliability, agent uptime

**Agent & UI (M1):**

* factuality, evidence grounding, response correctness, UX

Hoàn thiện AI Agent + UI. Fix bugs, improve UX.

---

### Week 8 — Finalization

**Cả nhóm:**

* Bug fixing & UI polish.
* Documentation hoàn chỉnh.
* Experiment tables & charts.
* Architecture diagrams.
* Demo scenarios.
* Final report.
* Presentation.

**Final demo:**

User hỏi:

> "Tại sao dự đoán vàng tăng?"

```text
Data Agent (M1) ──► Fresh Market Data
        │
        ▼
Prediction Model (M2: XGBoost v3)
        │
        ▼
SHAP → Context Engine (M2)
        │
        ▼
Explanation Object (JSON)
        │
        ▼
LLM Explanation (M2 prompt → M1 Agent)
        │
        ▼
AI Agent (M1: LangGraph)
        │
        ▼
Natural Language Answer
+ Context scores + Evidence
+ Uncertainty + Model version
+ Drift status (M3)
```


---

## 13. Công nghệ và thư viện

### Core

```text
Python
Pandas
NumPy
scikit-learn
```

### Prediction

```text
XGBoost
LightGBM
```

Chọn một model chính, không cần triển khai tất cả trong production.

### XAI

```text
SHAP
```

SHAP có `TreeExplainer` dành cho các tree ensemble như XGBoost, LightGBM, CatBoost và các tree model tương thích; SHAP cũng hỗ trợ interaction values để xem tương tác giữa các feature.

### Continual Learning

```text
River
```

River phù hợp để nghiên cứu online/incremental learning. Nếu việc tích hợp River với model chính quá tốn thời gian, có thể triển khai continual learning bằng rolling-window retraining/custom pipeline và giữ River như phần mở rộng.

### Drift Detection

```text
Evidently
```

Evidently có các cơ chế so sánh reference dataset với current dataset để phát hiện data drift; có thể áp dụng cho feature distributions và prediction-related monitoring.

### Model Tracking

```text
MLflow
```

MLflow Model Registry hỗ trợ versioning, lineage, aliases và metadata cho model versions, phù hợp để quản lý quá trình candidate → validation → deployed model.

### Agent

Một trong:

```text
LangGraph
```

hoặc framework agent tương đương.

Không nên phụ thuộc quá nhiều vào framework. Core prediction/XAI phải có thể chạy độc lập.

### LLM

Có thể dùng:

```text
OpenAI API
```

hoặc model tương đương.

LLM chỉ nên thực hiện:

* natural language generation
* tool orchestration
* summarization
* question answering

Không để LLM tự quyết định prediction numerical.

### Backend

```text
FastAPI
Pydantic
```

### Frontend

Một trong:

```text
Streamlit
```

hoặc:

```text
React
```

Trong 2 tháng, Streamlit giúp nhóm tập trung vào ML/XAI hơn.

### Database

```text
PostgreSQL
```

hoặc SQLite cho prototype.

---

## 14. Repository structure

Đề xuất:

```text
gold-ai-agent/
│
├── data/                        # M1
│   ├── raw/
│   ├── processed/
│   └── external/
│
├── data_agent/                  # M1 — Data Collection Agent
│   ├── collector.py
│   ├── scheduler.py
│   └── config.py
│
├── features/                    # M1
│   ├── gold_features.py
│   ├── macro_features.py
│   └── sentiment_features.py
│
├── models/                      # M2
│   ├── baseline.py
│   ├── gradient_boosting.py
│   ├── adaboost_model.py
│   ├── xgboost_model.py
│   ├── lightgbm_model.py
│   ├── train.py
│   └── predict.py
│
├── xai/                         # M2
│   ├── shap_explainer.py
│   ├── context_engine.py
│   ├── concept_mapper.py
│   ├── evidence.py
│   ├── explanation.py
│   └── llm_explanation.py
│
├── continual_learning/          # M3
│   ├── drift.py
│   ├── retraining.py
│   ├── evaluator.py
│   └── model_registry.py
│
├── online_learning/             # M3 — River-based models
│   ├── river_models.py
│   └── online_evaluator.py
│
├── agent/                       # M1
│   ├── graph.py
│   ├── tools.py
│   ├── prompts.py
│   └── rag.py
│
├── api/                         # M1 + M2
│   └── main.py
│
├── frontend/                    # M1
│   └── app.py
│
├── experiments/
│
├── tests/
│
├── notebooks/
│
├── requirements.txt
└── README.md
```

---

## 15. Evaluation Framework

Không chỉ đánh giá prediction.

### 15.1. Prediction

```text
MAE
RMSE
MAPE
Directional Accuracy
```

### 15.2. Context XAI

Đánh giá:

**Consistency:** Cùng một context → explanation có ổn định không?

**Faithfulness:** Khi loại bỏ một nhóm feature quan trọng, prediction/context có thay đổi tương ứng không?

**Concept correctness:** Feature có thực sự phản ánh concept mà hệ thống gán cho nó không?

**Human evaluation:**

Cho người dùng xem:

```text
Explanation A
Explanation B
```

và đánh giá:

* dễ hiểu
* hợp lý
* đủ evidence
* có giúp hiểu prediction không

---

## 16. Continual Learning Evaluation

So sánh:

```text
Static Model
        vs
Continual Learning Model
```

Trên các giai đoạn thời gian khác nhau.

Ví dụ:

```text
Period 1
Period 2
Period 3
Period 4
```

Đánh giá:

```text
                Static      Continual
RMSE            0.XX         0.XX
Direction Acc   XX%          XX%
Drift response  -            Yes
```

Quan trọng là **không chỉ chứng minh model continual learning tốt hơn**, mà phải báo cáo cả trường hợp nó không cải thiện hoặc gây instability.

---

## 17. Explanation Drift Evaluation

Đây là experiment chính nên có trong báo cáo.

Theo dõi:

```text
Context contribution over time
```

Ví dụ:

```text
                 Week 1   Week 2   Week 3   Week 4

USD Weakness       42%      38%      29%      24%
Safe Haven         12%      20%      31%      37%
Real Yield          31%      28%      24%      21%
Momentum             15%      14%      16%      18%
```

Sau đó phân tích:

> Khi market regime thay đổi, model có thay đổi context contribution hay không?

Đây có thể trở thành một trong những kết quả quan trọng nhất của project.

---

## 18. Research Questions

Project có thể xoay quanh 3 câu hỏi:

### RQ1

**Can context-level explanations make gold-price predictions more understandable than feature-level explanations?**

### RQ2

**Can continual learning maintain prediction performance under changing market conditions?**

### RQ3

**How do the explanations and market-context contributions change when the underlying market distribution changes?**

RQ3 đặc biệt phù hợp để kết nối **XAI + Continual Learning**.

---

## 19. Các tài liệu nghiên cứu chính

### Explainable AI

**SHAP:**

Lundberg & Lee — *A Unified Approach to Interpreting Model Predictions.*

Dùng để xây dựng feature-level explanation.

**Tree SHAP:**

Dùng cho XGBoost/LightGBM và các tree ensemble.

---

### Concept-based Explainability

**Concept Bottleneck Models:**

Koh et al., ICML 2020.

Ý tưởng chính là đưa một lớp các concept có ý nghĩa với con người vào giữa input và prediction. CBM còn cho phép can thiệp vào concept và quan sát prediction thay đổi như thế nào.

**Probabilistic Concept Bottleneck Models:**

Kim et al., ICML 2023.

Hữu ích để tham khảo cách biểu diễn uncertainty của concept thay vì coi concept prediction là hoàn toàn chắc chắn.

**Learning to Intervene on Concept Bottlenecks:**

Steinmann et al., ICML 2024.

Có thể tham khảo nếu nhóm muốn mở rộng từ explanation sang concept intervention.

**Concept Bottleneck Model with Zero Performance Loss:**

Wang et al., 2025.

Là tài liệu mới hơn về việc kết hợp concept-based explanation với black-box model mà không nhất thiết phải đánh đổi prediction performance. Đây nên là tài liệu đọc thêm, không cần triển khai trong MVP 2 tháng.

---

## 20. Tài liệu kỹ thuật cần đọc

### SHAP

Đọc:

* SHAP Explainer
* TreeExplainer
* SHAP interaction values
* Feature attribution

SHAP documentation mô tả TreeExplainer là phương pháp Tree SHAP cho tree ensembles và hỗ trợ các model như XGBoost, LightGBM và CatBoost.

### Evidently

Đọc:

* Data drift
* Prediction drift
* Monitoring
* Evaluation

Evidently so sánh current data với reference data để phát hiện thay đổi trong phân phối của feature/dataset.

### MLflow

Đọc:

* Experiment tracking
* Model Registry
* Model version
* Model alias
* Model lifecycle

MLflow Model Registry cung cấp versioning, lineage, metadata và aliases cho model versions.

---

## 21. Scope control — những thứ KHÔNG nên làm

Với thời gian 2 tháng, không nên triển khai đồng thời:

* LSTM
* Transformer
* Reinforcement Learning
* Multi-agent system phức tạp
* Fine-tune LLM
* Knowledge Graph lớn
* Concept Bottleneck Model đầy đủ
* Real-time high-frequency trading
* nhiều nguồn news phức tạp
* automated trading

Các phần trên có thể khiến project mất trọng tâm.

---

## 22. MVP bắt buộc

Nếu đến cuối tuần 6 mà tiến độ chậm, ưu tiên hoàn thành:

```text
1. Gold prediction
        ↓
2. SHAP
        ↓
3. Context Engine
        ↓
4. Evidence
        ↓
5. AI Agent
        ↓
6. Drift detection
        ↓
7. Model versioning
```

Continual learning có thể ở dạng:

```text
detect drift
    ↓
trigger retraining
    ↓
evaluate candidate
    ↓
register new model
```

Không nhất thiết phải có online learning hoàn toàn tự động.

---

## 23. Stretch Goal

Nếu hoàn thành sớm, có thể bổ sung:

### A. Counterfactual context

Ví dụ:

> Nếu USD không giảm mà tăng 1%, prediction sẽ thay đổi như thế nào?

```text
Current:
Gold +1.8%

Counterfactual:
DXY +1%
→ Gold +0.6%
```

### B. Concept intervention

```text
Safe Haven = HIGH
        ↓
prediction = +1.8%

Safe Haven = LOW
        ↓
prediction = +0.9%
```

### C. Explanation drift dashboard

Hiển thị:

```text
Prediction Drift
Feature Drift
Context Drift
Explanation Drift
```

### D. Historical-context retrieval

Tìm các historical periods có context tương tự:

```text
Current Context
      ↓
Similarity Search
      ↓
Historical Cases
      ↓
Outcome Distribution
```

Ví dụ:

> Có 43 historical periods tương tự; 31 trường hợp có positive 24h gold return.

Phần này phải được trình bày như **historical evidence**, không phải bảo đảm cho prediction tương lai.

---

## 24. Kết quả cuối cùng cần đạt

Sau 2 tháng, nhóm nên có một hệ thống demo hoàn chỉnh:

```text
                    USER
                      │
                      ▼
                 AI AGENT
                      │
          ┌───────────┼────────────┐
          ▼           ▼            ▼
      Prediction     XAI         News
          │           │            │
          │       Context          │
          │       Engine            │
          │           │             │
          └───────────┼─────────────┘
                      ▼
                 Explanation
                      │
                      ▼
                 Final Answer
                      │
                      ▼
              Continual Learning
                      │
            ┌─────────┴─────────┐
            ▼                   ▼
        Drift Check         New Model
                                │
                                ▼
                           MLflow Registry
```

### Core contribution của project

Không phải:

> "Một chatbot dự đoán giá vàng."

Mà là:

> **Một AI Agent dự đoán biến động giá vàng, có khả năng giải thích prediction thông qua các market contexts có ý nghĩa với con người, đồng thời theo dõi sự thay đổi của market distribution và cập nhật model theo thời gian.**

Đây nên là thông điệp chính xuyên suốt báo cáo và presentation.

### Kiến trúc nghiên cứu đề xuất

```text
                 MARKET OBSERVATIONS
                         │
                         ▼
                 FEATURE ENGINEERING
                         │
                         ▼
                 PREDICTION MODEL
                         │
              ┌──────────┴──────────┐
              │                     │
              ▼                     ▼
           PREDICTION              SHAP
                                    │
                                    ▼
                           CONTEXT ENGINE
                                    │
                     ┌──────────────┼──────────────┐
                     ▼              ▼              ▼
                 USD Weakness   Safe Haven   Real Yield
                     │              │              │
                     └──────────────┼──────────────┘
                                    ▼
                             MARKET CONTEXT
                                    │
                                    ▼
                              EVIDENCE LAYER
                                    │
                                    ▼
                               AI AGENT
                                    │
                                    ▼
                           HUMAN EXPLANATION

       NEW DATA ───────► DRIFT DETECTION
                              │
                              ▼
                         RETRAINING
                              │
                              ▼
                         MODEL EVAL
                              │
                              ▼
                         MODEL REGISTRY
                              │
                              ▼
                         NEW MODEL
```

Đây là scope phù hợp để **3 người hoàn thành trong 8 tuần**, đồng thời phần **Context XAI + Explanation Drift** đủ rõ để trở thành điểm nhấn nghiên cứu thay vì chỉ ghép SHAP vào một chatbot.

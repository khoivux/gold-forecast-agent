# Phân công lại vai trò & Timeline — 3 Members × 8 Weeks

## Bối cảnh thay đổi

Phân công cũ (Member 1: Data+Prediction, Member 2: XAI+Continual Learning, Member 3: Agent+App) được thay thế bằng 3 vai trò mới:

| | Vai trò cũ | Vai trò mới |
|---|---|---|
| **Member 1** | Data + Prediction Model | **Thu thập & Xử lý dữ liệu** + Data Agent + **AI Agent & Frontend** |
| **Member 2** | XAI + Continual Learning | **Xây dựng Model Offline** (multi-algorithm) + **XAI + LLM Explanation** |
| **Member 3** | AI Agent + Application | **Online Learning + Continual Learning** |

---

## Open Question

> [!IMPORTANT]
> ### News/Sentiment data thuộc Member 1 hay tách riêng?
> Data Collection Agent cần thu thập cả market data (Gold, DXY, VIX...) lẫn news/sentiment. Việc xây dựng NLP pipeline cho news sentiment có thể phức tạp. Bạn muốn Member 1 cover luôn hay chỉ giới hạn ở dữ liệu số (numerical market data)?

---

## Phân công mới chi tiết

### 🟢 Member 1 — Thu thập & Xử lý Dữ liệu + Data Agent + AI Agent & Frontend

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
* Khối lượng lớn nhưng hai phase (Data → Agent) diễn ra tuần tự, không chồng chéo.
* Data Collection Agent: cần scheduling, error handling, rate limiting.
* AI Agent: LangGraph + tool binding + LLM prompt engineering — đòi hỏi hiểu rõ output từ M2 (Explanation Object).

---

### 🔵 Member 2 — Model Offline + XAI + LLM Explanation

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
* **Context Engine** — gom nhóm SHAP values thành Market Concepts (chi tiết bên dưới)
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
* Phải train, tune & so sánh nhiều model — tốn thời gian thực nghiệm.
* Context Engine + LLM Explanation là **điểm nhấn học thuật** của project.

---

#### 🔬 Chi tiết: Context Engine + LLM Explanation hoạt động như thế nào?

Đây là phần cốt lõi XAI của hệ thống. Luồng hoạt động gồm **4 bước**:

```text
Bước 1          Bước 2              Bước 3              Bước 4
─────────       ──────────          ──────────           ──────────
Raw Features    SHAP Values         Context Scores       LLM Explanation
(số liệu)      (đóng góp từng      (điểm theo           (diễn giải
                 feature)            market concept)      tự nhiên)
```

**Bước 1 — Input: Dữ liệu dạng bảng đưa vào model**

Model nhận vector features tại thời điểm `t`:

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

**Bước 2 — SHAP tính Feature Attribution (đóng góp từng feature)**

SHAP TreeExplainer phân tích model và trả về mức đóng góp của **từng feature riêng lẻ** vào prediction:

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
# Tổng SHAP ≈ prediction output = +1.8% (tương đối)
```

> [!NOTE]
> Đến đây, nếu dừng lại thì chỉ là feature-level XAI thông thường. Người dùng thấy 8 con số khó hiểu. **Context Engine ở bước 3 là phần tạo ra giá trị khác biệt.**

**Bước 3 — Context Engine: Gom nhóm features → Market Concepts**

Context Engine định nghĩa một **bảng mapping** từ features sang các market concepts có ý nghĩa kinh tế:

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

Với mỗi concept, Context Engine **cộng tổng SHAP values** của các features thuộc concept đó và tính điểm:

```python
context_scores = {
    "USD Weakness":        sum([0.007, 0.003]) = 0.010  → strength: "strong"
    "Safe-Haven Demand":   sum([0.006, 0.003]) = 0.009  → strength: "strong"
    "Real Yield Pressure": sum([0.004])         = 0.004  → strength: "moderate"
    "Market Momentum":     sum([0.001, 0.002]) = 0.003  → strength: "weak"
}
```

Kết quả được đóng gói thành **Explanation Object** (JSON):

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

Explanation Object (JSON) ở trên được gửi cho LLM kèm **system prompt** có cấu trúc. LLM **chỉ được phép diễn giải dữ liệu có sẵn trong JSON**, không được tự bịa số liệu hay thêm nguyên nhân ngoài dữ liệu:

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

USER_PROMPT = f"""
Explanation Object:
{explanation_object_json}

Hãy diễn giải kết quả dự đoán trên cho người dùng.
"""
```

**Output LLM cho người dùng:**

> **Dự đoán:** Giá vàng dự kiến tăng khoảng 1.8% trong 24 giờ tới (mô hình XGBoost v3).
>
> **Bối cảnh thị trường:**
> Hiện tại có hai yếu tố chính đang hỗ trợ mạnh giá vàng:
>
> 1. **Đồng USD suy yếu (mạnh):** Chỉ số DXY đã giảm 1.2% trong 24 giờ qua và đà giảm kéo dài trong 7 ngày. Khi USD yếu đi, vàng — được định giá bằng USD — thường được hưởng lợi.
>
> 2. **Nhu cầu trú ẩn an toàn (mạnh):** Chỉ số VIX (biến động) tăng 15% trong khi S&P 500 giảm 1.8%, cho thấy thị trường đang ở trạng thái "risk-off" — nhà đầu tư có xu hướng chuyển sang tài sản trú ẩn như vàng.
>
> Ngoài ra, **áp lực lợi suất thực (vừa phải)** cũng đóng góp: lợi suất trái phiếu 10 năm giảm 5 bps, làm giảm chi phí cơ hội của việc nắm giữ vàng.
>
> **Độ tin cậy:** Trung bình (uncertainty = 0.32). Thị trường đang biến động mạnh nên dự đoán có độ không chắc chắn nhất định.
>
> ⚠️ *Đây là giải thích cách mô hình sử dụng các tín hiệu thị trường, không phải lời khuyên đầu tư hay bằng chứng nhân quả.*

> [!TIP]
> **Tại sao cần LLM ở bước 4?** JSON Explanation Object đã đầy đủ thông tin nhưng người dùng không phải ai cũng đọc được JSON. LLM đóng vai trò **"phiên dịch"** — chuyển dữ liệu có cấu trúc thành đoạn văn mạch lạc, tự nhiên, dễ hiểu. Điểm quan trọng: LLM **không tạo ra insight mới** — nó chỉ diễn đạt lại những gì Context Engine đã tính toán.

**Tóm tắt luồng 4 bước:**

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

> [!IMPORTANT]
> **Phân ranh giới M1 vs M2 ở bước 4:**
> - **M2** thiết kế prompt template, quy tắc diễn giải, và test chất lượng output LLM → xuất ra dạng Explanation API.
> - **M1** tích hợp Explanation API vào AI Agent (LangGraph) để Agent gọi và trả kết quả cho người dùng qua UI.

---

### 🟠 Member 3 — Online Learning + Continual Learning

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
* Online learning trên dữ liệu tài chính là bài toán phức tạp — River models có thể không match được performance của batch XGBoost.
* Drift detection cần chọn đúng metrics & thresholds.
* Explanation drift là concept mới, ít tài liệu tham khảo.
* Phải chứng minh được giá trị thực tế của continual learning (không chỉ "model mới hơn" mà phải "model tốt hơn").

---

## Timeline mới — 8 Weeks

### Week 1 — Research + Setup + Architecture

**Cả nhóm:**
* Chốt problem definition, prediction horizon (1h / 24h / 3d / 7d)
* Chốt danh sách data sources & features
* Thiết kế system architecture
* Định nghĩa market concepts (6–8 concepts)
* Setup Git/GitHub, môi trường Python, MLflow
* Thiết kế database schema

| Member | Công việc riêng |
|--------|----------------|
| M1 | Khảo sát & chọn data APIs (yfinance, Alpha Vantage, FRED...), prototype thu thập 1–2 nguồn |
| M2 | Đọc tài liệu SHAP, Concept-based XAI; thiết kế feature → concept mapping draft |
| M3 | Đọc tài liệu River, Evidently, MLflow; thiết kế continual learning pipeline draft |

**Deliverable:** Architecture v1, Dataset spec, Concept spec, Repository

---

### Week 2 — Data Pipeline + Baseline Exploration

| Member | Công việc | Deliverable |
|--------|-----------|-------------|
| **M1** | Thu thập historical data đầy đủ (Gold, DXY, Yield, VIX, Oil, S&P 500...). Cleaning, alignment, missing-value handling. Bắt đầu feature engineering cơ bản. | Dataset v1 (historical) |
| **M2** | Xây Linear Regression & Random Forest baselines trên Dataset v1. Setup evaluation framework (MAE, RMSE, Direction Acc). | Baseline results notebook |
| **M3** | Setup MLflow tracking server. Prototype drift detection pipeline với Evidently trên synthetic/sample data. | MLflow + Evidently prototype |

---

### Week 3 — Feature Engineering + Multi-Model Training

| Member | Công việc | Deliverable |
|--------|-----------|-------------|
| **M1** | Feature engineering đầy đủ: RSI, MACD, momentum, rolling returns, volatility, cross-asset features. Bắt đầu thiết kế Data Collection Agent. | Feature store v1 |
| **M2** | Train & compare: Gradient Boosting, AdaBoost, XGBoost, LightGBM. Hyperparameter tuning (Optuna). Bắt đầu tích hợp SHAP. | Model comparison report |
| **M3** | Prototype online learning với River (SGDRegressor, HoeffdingTree...) trên gold return data. | Online learning prototype |

---

### Week 4 — XAI + Context Engine + Data Agent

| Member | Công việc | Deliverable |
|--------|-----------|-------------|
| **M1** | Hoàn thành Data Collection Agent (scheduled data fetching, error handling, auto-update database). Test agent chạy liên tục. | Data Agent v1 |
| **M2** ⭐ **Trọng tâm** | Xây Context Engine: SHAP → Concept Mapper → Context Score → Explanation Object (JSON). Bắt đầu LLM explanation prompt design. | Context-level XAI v1 |
| **M3** | Tích hợp drift detection thực tế trên data từ M1. Kết nối MLflow model logging từ M2. | Drift detection v1 |

---

### Week 5 — Agent Skeleton + Continual Learning + LLM Explanation

| Member | Công việc | Deliverable |
|--------|-----------|-------------|
| **M1** ⭐ **Bắt đầu Agent** | Cải thiện data agent v2. Bắt đầu xây AI Agent skeleton (LangGraph, tool definitions). Thiết kế API contract. | Data Agent v2 + Agent skeleton |
| **M2** | Hoàn thiện LLM explanation (prompt template, quy tắc, test output). Improve Context Engine: evidence retrieval, uncertainty estimation. | XAI v2 + LLM Explanation v1 |
| **M3** ⭐ **Trọng tâm** | Xây full Continual Learning pipeline: Drift → Trigger → Retrain Candidate → Evaluate → Champion/Challenger → MLflow Registry. Bắt đầu Explanation Drift tracking. | Continual Learning MVP |

---

### Week 6 — Integration

| Member | Công việc | Deliverable |
|--------|-----------|-------------|
| **M1** ⭐ **Trọng tâm** | Tích hợp AI Agent hoàn chỉnh: LangGraph + tool bindings (gọi Prediction API, XAI API, Data API). Xây basic Streamlit UI. FastAPI backend. | Agent MVP + UI v1 |
| **M2** | Xây Explanation API (FastAPI endpoint). Hỗ trợ M1 tích hợp XAI vào Agent. | XAI API |
| **M3** | Tích hợp Continual Learning vào pipeline chung. Drift dashboard. | CL integration |

> [!NOTE]
> Week 6 là tuần **tích hợp quan trọng** — tất cả modules phải kết nối được. Ưu tiên pipeline hoạt động end-to-end trước khi polish UI.

---

### Week 7 — Evaluation + Polish

**Cả nhóm tập trung đánh giá:**

| Khía cạnh | Metrics | Phụ trách |
|-----------|---------|-----------|
| **Prediction** | MAE, RMSE, MAPE, Directional Accuracy (so sánh 6 algorithms) | M2 |
| **XAI** | Explanation consistency, faithfulness, concept correctness, human eval | M2 |
| **Continual Learning** | Static vs Continual performance, drift response, model stability | M3 |
| **Explanation Drift** | Context contribution over time, regime change detection | M3 |
| **Data Pipeline** | Coverage, freshness, reliability, agent uptime | M1 |
| **Agent & UI** | Factuality, evidence grounding, response correctness, UX | M1 |

* Hoàn thiện AI Agent + UI
* Fix bugs, improve UX

---

### Week 8 — Finalization + Demo

**Cả nhóm:**

* Bug fixing & UI polish
* Documentation hoàn chỉnh
* Experiment tables & charts
* Architecture diagrams
* Demo scenarios
* **Final report**
* **Presentation**

**Final demo flow:**

```text
User: "Tại sao dự đoán vàng tăng?"
          │
          ▼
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

## So sánh mức độ khó & Khối lượng công việc

| Member | Vai trò | Độ khó | Khối lượng | Rủi ro chính |
|--------|---------|--------|------------|---------------|
| **M1** | Data + Agent + UI | ⭐⭐⭐⭐ | Lớn | Hai phase tuần tự (Data W1-4 → Agent W5-7). Agent phụ thuộc API từ M2 & M3 sẵn sàng |
| **M2** | Model + XAI + LLM | ⭐⭐⭐⭐ | Lớn | Train/compare nhiều model + Context Engine + LLM prompt engineering — là phần **nghiên cứu chính** |
| **M3** | Online + Continual | ⭐⭐⭐⭐⭐ | Lớn | Online learning có thể không improve; drift threshold khó chọn; explanation drift ít tài liệu |

> [!TIP]
> So với phân công trước, **M3 đã được giảm tải** (không còn kiêm Agent/UI). Khối lượng 3 members giờ **cân bằng hơn**: M1 và M2 đều ở mức ⭐⭐⭐⭐, M3 ở mức ⭐⭐⭐⭐⭐ do tính chất nghiên cứu của online/continual learning.

---

## Dependency giữa các Members

```mermaid
graph TD
    M1_Data["M1: Data Pipeline (W1-4)"] -->|Dataset & Features| M2["M2: Model + XAI"]
    M1_Data -->|Streaming Data| M3["M3: Online + Continual"]
    M2 -->|Trained Model + SHAP| M3
    M2 -->|Explanation API| M1_Agent["M1: Agent + UI (W5-7)"]
    M3 -->|Drift API + Registry| M1_Agent
    M1_Data -->|Data API| M1_Agent
```

**Điểm nghẽn (Bottleneck):**
- M2 và M3 **phụ thuộc vào M1** hoàn thành Dataset v1 sớm (Week 2).
- M3 **phụ thuộc vào M2** có model đã train để test drift detection & continual learning (Week 3–4).
- M1 Agent (Week 5–6) **phụ thuộc vào M2** có Explanation API sẵn sàng.
- Integration Week 6 cần **cả 3 modules** hoạt động ổn định.

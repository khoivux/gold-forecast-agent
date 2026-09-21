# XÂY DỰNG AI AGENT DỰ ĐOÁN GIÁ VÀNG VỚI CONTINUAL LEARNING VÀ CONTEXT-LEVEL EXPLAINABLE AI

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

# 2. Phạm vi hệ thống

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

# 3. Ý tưởng XAI chính: Context-level Explanation

## 3.1. Vấn đề của feature-level XAI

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

# 4. Context Engine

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

## 4.1. Bộ concepts đề xuất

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

Ví dụ:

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

# 5. Kiến trúc XAI

XAI không để LLM tự suy luận explanation.

Luồng chính:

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

LLM chỉ chuyển object này thành ngôn ngữ tự nhiên.

Điều này giúp giảm nguy cơ LLM tự bịa nguyên nhân cho prediction.

---

# 6. Prediction Model

## 6.1. Target

Không nên bắt đầu bằng việc dự đoán trực tiếp:

```text
Gold price tomorrow = $xxxx
```

Nên ưu tiên:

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

## 6.2. Baseline

Bắt đầu với:

* Linear Regression
* Random Forest
* XGBoost

Sau đó chọn XGBoost hoặc LightGBM làm model chính nếu validation cho kết quả tốt.

Không nên dành phần lớn 2 tháng để thử quá nhiều deep-learning architecture.

---

# 7. Feature Engineering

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

# 8. Continual Learning

## 8.1. Mục tiêu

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

## 8.2. Không retrain sau mỗi prediction

Không nên:

```text
new data
  ↓
train
  ↓
replace model
```

Nên:

```text
new data
   ↓
drift?
   ├── No → continue current model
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

## 8.3. Model versioning

Sử dụng MLflow:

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

# 9. Explanation Drift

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

# 10. Vai trò của AI Agent

AI Agent không trực tiếp thay thế ML model.

Nó đóng vai trò orchestration:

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

# 11. Phân chia nhóm 3 người

## Member 1 — Data + Prediction

### Responsibilities

* Data collection
* Data cleaning
* Feature engineering
* Dataset construction
* Baseline models
* XGBoost/LightGBM
* Backtesting
* Evaluation

### Deliverables

* `data_pipeline/`
* `features/`
* `models/`
* prediction API
* evaluation notebook

---

## Member 2 — XAI + Continual Learning

### Responsibilities

* SHAP
* Context Engine
* Market concept definition
* Feature → Concept mapping
* Explanation object
* Drift detection
* Continual learning pipeline
* Model versioning

### Deliverables

* `xai/`
* `context_engine/`
* `continual_learning/`
* explanation API
* drift dashboard

Đây là phần nghiên cứu chính của project.

---

## Member 3 — AI Agent + Application

### Responsibilities

* Agent orchestration
* LLM integration
* RAG/news retrieval
* API integration
* Frontend
* Visualization
* User interaction

### Deliverables

* `agent/`
* `api/`
* `frontend/`
* chatbot/dashboard
* final demo

---

# 12. Timeline — 8 tuần

## Week 1 — Research + Architecture

### Cả nhóm

* Chốt problem definition.
* Chốt prediction horizon.
* Chọn data sources.
* Thiết kế architecture.
* Định nghĩa concepts.
* Thiết kế database/schema.
* Setup Git/GitHub.
* Setup MLflow.

### Deliverable

```text
Architecture v1
Dataset specification
Concept specification
Project repository
```

---

# Week 2 — Data Pipeline

### Member 1

* Thu thập historical gold data.
* Thu thập DXY, yield, VIX, oil...
* Cleaning.
* Timestamp alignment.
* Missing-value handling.

### Member 2

* Xây concept specification.
* Thiết kế feature → concept mapping.
* Chuẩn bị SHAP pipeline.

### Member 3

* Thiết kế Agent interface.
* Thiết kế API contract.
* Prototype UI.

### Deliverable

Dataset v1.

---

# Week 3 — Prediction Baseline

### Member 1

Xây:

```text
Baseline
    ↓
Linear Regression
    ↓
Random Forest
    ↓
XGBoost
```

Đánh giá:

* MAE
* RMSE
* Directional Accuracy
* correlation
* return prediction error

### Member 2

Tích hợp SHAP.

### Member 3

Tạo Agent skeleton.

### Deliverable

Prediction model v1 + SHAP prototype.

---

# Week 4 — Context XAI

### Member 2 — trọng tâm

Xây:

```text
Feature
   ↓
SHAP
   ↓
Concept Mapper
   ↓
Context Score
   ↓
Explanation
```

Ví dụ:

```text
DXY ↓
   +
Real Yield ↓
   +
VIX ↑
   ↓
Market Context
   ↓
Bullish Gold Environment
```

### Member 1

Improve model/features.

### Member 3

Hiển thị context trên UI.

### Deliverable

Context-level XAI v1.

---

# Week 5 — AI Agent

### Member 3 — trọng tâm

Tích hợp:

```text
User
 ↓
Agent
 ↓
Prediction API
 ↓
XAI API
 ↓
News/RAG
 ↓
LLM
 ↓
Answer
```

Agent phải phân biệt:

```text
MODEL EVIDENCE
```

và:

```text
EXTERNAL EVIDENCE
```

### Deliverable

Agent MVP.

---

# Week 6 — Continual Learning

### Member 2 — trọng tâm

Xây:

```text
New Data
 ↓
Drift Detection
 ↓
Retraining Trigger
 ↓
Candidate Model
 ↓
Evaluation
 ↓
Model Registry
```

Sử dụng:

* River hoặc custom incremental pipeline.
* Evidently cho drift.
* MLflow cho model versioning.

### Deliverable

Continual learning MVP.

---

# Week 7 — Integration + Evaluation

### Cả nhóm

Tích hợp:

```text
Data
 ↓
Prediction
 ↓
SHAP
 ↓
Context
 ↓
Continual Learning
 ↓
Agent
 ↓
UI
```

Đánh giá 4 khía cạnh:

### Prediction

* MAE
* RMSE
* Directional Accuracy

### XAI

* explanation consistency
* concept consistency
* feature-to-concept correctness
* human evaluation

### Continual Learning

* performance before/after update
* drift detection
* model stability

### Agent

* factuality
* evidence grounding
* response correctness

---

# Week 8 — Finalization

### Cả nhóm

* Bug fixing.
* UI polish.
* Documentation.
* Experiment tables.
* Architecture diagram.
* Demo scenarios.
* Final report.
* Presentation.

### Final demo

User hỏi:

> "Will gold increase tomorrow?"

Agent:

```text
Prediction
    ↓
+1.8%

Context
    ↓
USD Weakness      Strong
Safe Haven        Strong
Real Yield        Moderate

Evidence
    ↓
DXY ↓
VIX ↑
Real Yield ↓

Model confidence
    ↓
Medium

Explanation
    ↓
Natural language

Model version
    ↓
v3

Last update
    ↓
recent market data
```

---

# 13. Công nghệ và thư viện

## Core

```text
Python
Pandas
NumPy
scikit-learn
```

## Prediction

```text
XGBoost
LightGBM
```

Chọn một model chính, không cần triển khai tất cả trong production.

## XAI

```text
SHAP
```

SHAP có `TreeExplainer` dành cho các tree ensemble như XGBoost, LightGBM, CatBoost và các tree model tương thích; SHAP cũng hỗ trợ interaction values để xem tương tác giữa các feature.

## Continual Learning

```text
River
```

River phù hợp để nghiên cứu online/incremental learning. Nếu việc tích hợp River với model chính quá tốn thời gian, có thể triển khai continual learning bằng rolling-window retraining/custom pipeline và giữ River như phần mở rộng.

## Drift Detection

```text
Evidently
```

Evidently có các cơ chế so sánh reference dataset với current dataset để phát hiện data drift; có thể áp dụng cho feature distributions và prediction-related monitoring.

## Model Tracking

```text
MLflow
```

MLflow Model Registry hỗ trợ versioning, lineage, aliases và metadata cho model versions, phù hợp để quản lý quá trình candidate → validation → deployed model.

## Agent

Một trong:

```text
LangGraph
```

hoặc framework agent tương đương.

Không nên phụ thuộc quá nhiều vào framework. Core prediction/XAI phải có thể chạy độc lập.

## LLM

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

## Backend

```text
FastAPI
Pydantic
```

## Frontend

Một trong:

```text
Streamlit
```

hoặc:

```text
React
```

Trong 2 tháng, Streamlit giúp nhóm tập trung vào ML/XAI hơn.

## Database

```text
PostgreSQL
```

hoặc SQLite cho prototype.

---

# 14. Repository structure

Đề xuất:

```text
gold-ai-agent/
│
├── data/
│   ├── raw/
│   ├── processed/
│   └── external/
│
├── features/
│   ├── gold_features.py
│   ├── macro_features.py
│   └── sentiment_features.py
│
├── models/
│   ├── baseline.py
│   ├── xgboost_model.py
│   ├── train.py
│   └── predict.py
│
├── xai/
│   ├── shap_explainer.py
│   ├── context_engine.py
│   ├── concept_mapper.py
│   ├── evidence.py
│   └── explanation.py
│
├── continual_learning/
│   ├── drift.py
│   ├── retraining.py
│   ├── evaluator.py
│   └── model_registry.py
│
├── agent/
│   ├── graph.py
│   ├── tools.py
│   ├── prompts.py
│   └── rag.py
│
├── api/
│   └── main.py
│
├── frontend/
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

# 15. Evaluation Framework

Không chỉ đánh giá prediction.

## 15.1. Prediction

```text
MAE
RMSE
MAPE
Directional Accuracy
```

## 15.2. Context XAI

Đánh giá:

### Consistency

Cùng một context → explanation có ổn định không?

### Faithfulness

Khi loại bỏ một nhóm feature quan trọng, prediction/context có thay đổi tương ứng không?

### Concept correctness

Feature có thực sự phản ánh concept mà hệ thống gán cho nó không?

### Human evaluation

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

# 16. Continual Learning Evaluation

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

# 17. Explanation Drift Evaluation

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

# 18. Research Questions

Project có thể xoay quanh 3 câu hỏi:

### RQ1

**Can context-level explanations make gold-price predictions more understandable than feature-level explanations?**

### RQ2

**Can continual learning maintain prediction performance under changing market conditions?**

### RQ3

**How do the explanations and market-context contributions change when the underlying market distribution changes?**

RQ3 đặc biệt phù hợp để kết nối **XAI + Continual Learning**.

---

# 19. Các tài liệu nghiên cứu chính

## Explainable AI

### SHAP

Lundberg & Lee — *A Unified Approach to Interpreting Model Predictions.*

Dùng để xây dựng feature-level explanation.

### Tree SHAP

Dùng cho XGBoost/LightGBM và các tree ensemble.

---

## Concept-based Explainability

### Concept Bottleneck Models

Koh et al., ICML 2020.

Ý tưởng chính là đưa một lớp các concept có ý nghĩa với con người vào giữa input và prediction. CBM còn cho phép can thiệp vào concept và quan sát prediction thay đổi như thế nào.

### Probabilistic Concept Bottleneck Models

Kim et al., ICML 2023.

Hữu ích để tham khảo cách biểu diễn uncertainty của concept thay vì coi concept prediction là hoàn toàn chắc chắn.

### Learning to Intervene on Concept Bottlenecks

Steinmann et al., ICML 2024.

Có thể tham khảo nếu nhóm muốn mở rộng từ explanation sang concept intervention.

### Concept Bottleneck Model with Zero Performance Loss

Wang et al., 2025.

Là tài liệu mới hơn về việc kết hợp concept-based explanation với black-box model mà không nhất thiết phải đánh đổi prediction performance. Đây nên là tài liệu đọc thêm, không cần triển khai trong MVP 2 tháng.

---

# 20. Tài liệu kỹ thuật cần đọc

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

# 21. Scope control — những thứ KHÔNG nên làm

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

# 22. MVP bắt buộc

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

# 23. Stretch Goal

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

# 24. Kết quả cuối cùng cần đạt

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

## Core contribution của project

Không phải:

> "Một chatbot dự đoán giá vàng."

Mà là:

> **Một AI Agent dự đoán biến động giá vàng, có khả năng giải thích prediction thông qua các market contexts có ý nghĩa với con người, đồng thời theo dõi sự thay đổi của market distribution và cập nhật model theo thời gian.**

Đây nên là thông điệp chính xuyên suốt báo cáo và presentation.

## Kiến trúc nghiên cứu đề xuất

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

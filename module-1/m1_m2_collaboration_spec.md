# PHÂN CÔNG NHIỆM VỤ CHI TIẾT & HỢP ĐỒNG GIAO TIẾP LIÊN MODULE
## Tương tác toàn diện giữa Member 1 (Data & Agent), Member 2 (ML & XAI) và Member 3 (Continual Learning)

> **Tài liệu phối hợp kiến trúc & Hợp đồng dữ liệu đa module (Cross-Module Specification)**  
> Quy định ranh giới trách nhiệm, luồng dữ liệu, các điểm chạm (contract interfaces), giao thức bất đồng bộ (async), nguyên tắc kỹ thuật dữ liệu (data engineering) và quy trình MLOps giữa **Member 1**, **Member 2** và **Member 3**.

---

## 1. BẢNG ĐỐI SÁNH TỔNG THỂ TRÁCH NHIỆM 3 THÀNH VIÊN

| Tiêu chí | Member 1 (Kỹ sư Dữ liệu & Hệ thống Agent) | Member 2 (Kỹ sư ML & Nghiên cứu XAI) | Member 3 (Kỹ sư MLOps & Continual Learning) |
|---|---|---|---|
| **Vai trò chính** | Hạ tầng dữ liệu, Data Agent, Orchestration & Frontend | Xây dựng mô hình dự đoán, SHAP, Context Engine & XAI | Giám sát phân phối dữ liệu (Drift), Online & Continual Learning, Model Registry |
| **Trọng tâm kỹ thuật** | Thu thập đa tài sản, xử lý chuỗi thời gian, LangGraph, FastAPI, Streamlit | Walk-forward validation, TreeExplainer, Concept Mapping, Prompt Engineering | Evidently AI, ADWIN, Page-Hinkley, Jensen-Shannon Div, River, MLflow |
| **Đầu vào xử lý** | Raw APIs (Yahoo Finance, FRED, News/GPR Index) | Ma trận đặc trưng sạch (`.parquet`) từ Member 1 | Chuỗi lỗi thực nghiệm $e_t$ từ M1, ma trận SHAP từ M2, Model Artifacts |
| **Đầu ra bàn giao** | Feature Store Parquet, API Gateway, Dashboard UI | Checkpoint Model (`.xgb`, `.lgb`), JSON Explanation Object | Drift Status API, Replay Buffer, Candidate Model retrained & Promotion |

---

## 2. BẢN ĐỒ LUỒNG DỮ LIỆU TOÀN HỆ THỐNG (DATA FLOW MATRIX)

```text
       ┌────────────────────────────────────────────────────────┐
       │     MEMBER 1: DATA PIPELINE & AGENT ORCHESTRATION      │
       └──────────────┬───────────────────────────▲─────────────┘
                      │                           │
         (1) Parquet  │                           │ (4) REST API:
        Feature Store │                           │   drift-status & retrain task
                      ▼                           │
       ┌──────────────────────────────┐           │           ┌──────────────────────────────┐
       │   MEMBER 2: ML & XAI         │ (3) SHAP  │           │   MEMBER 3: CONTINUAL        │
       │                              │  Matrix   │           │   LEARNING & MONITORING      │
       │ - Offline Models (XGB/LGB)   ├───────────┼─────────► │                              │
       │ - Tree-SHAP Explainer        │           │           │ - Drift Detectors (D1-D4)    │
       │ - Context Engine             │           │           │ - Replay Buffer Store        │
       │ - JSON Explanation Object    │           │           │ - Candidate Retraining DAG   │
       └──────────────┬───────────────┘           │           │ - MLflow Model Registry      │
                      │                           │           └──────────────▲───────────────┘
                      │ (2) REST API:             │                          │
                      │   explanation.json        └──────────────────────────┘
                      │                             (5) Async Label Queue:
                      ▼                                 y_t sau đáo hạn t+h
               [LangGraph Agent]
                      │
                      ▼
               [Streamlit UI]
```

---

## 3. CHI TIẾT PHÂN CÔNG VÀ TRÁCH NHIỆM TỪNG THÀNH VIÊN

### 3.1. Member 1 — Data Pipeline, Data Agent, AI Agent & UI Frontend
* **Giai đoạn 1 — Dữ liệu & Hạ tầng (Tuần 1 – Tuần 4):**
  * Tích hợp đa nguồn: Thị trường (`yfinance` gom batch Gold, DXY, VIX, Oil, S&P 500); Vĩ mô (`fredapi` lấy US10Y Yield, Real Yield, Fed Funds, CPI Vintages); Tin tức/Địa chính trị (GDELT, NewsAPI, GPR Index).
  * Chuẩn hóa múi giờ quốc tế UTC, đồng bộ lịch giao dịch (lệch phiên Vàng 24/5 vs Chứng khoán Mỹ và Trái phiếu).
  * Chống rò rỉ dữ liệu (Zero Leakage): Áp dụng strictly forward-fill (`ffill`) tối đa 3 bars cho ngày lễ; **tuyệt đối không backward-fill (`bfill`)**; quản lý publication lag (CPI trễ 2–6 tuần, US10Y trễ 1 ngày).
  * Feature Engineering: RSI-14, MACD, Rolling Returns ($1\text{h}, 24\text{h}, 7\text{d}$), Rolling Volatility; tính `geopolitical_risk_score` chuẩn hóa từ GPR Index (Caldara & Iacoviello), `russia_us_conflict_intensity` qua Lexicon rule-based, và `news_sentiment_mean` từ GDELT tone; lưu bài báo vào SQLite Evidence Store (`news_evidence`) phục vụ trích dẫn bằng chứng thực tế cho M2 (Context Engine) và M1/M3 (Agent).
  * Xuất bản Feature Store chuẩn hóa dạng cột: `data/processed/features_point_in_time.parquet` được partition theo thời gian (`year=YYYY/month=MM`).
  * Xây dựng **Data Collection Agent** chạy nền (APScheduler/Cron) định kỳ $15\text{m}$ hoặc $1\text{h}$, có retry exponential backoff và lưu nhật ký vào SQLite/PostgreSQL.
* **Giai đoạn 2 — Điều phối Agent & UI (Tuần 5 – Tuần 7):**
  * Xây dựng **LangGraph Agent**: Quản lý `AgentState`, điều phối các công cụ (Tool calling): `get_latest_market_data()`, `get_gold_prediction()`, `get_xai_explanation()`, `check_drift_status()`, `trigger_retrain_task()`.
  * Dựng **FastAPI Gateway**: Cung cấp REST endpoints, tích hợp bảo mật, rate limiting, Pydantic validation và xử lý bất đồng bộ.
  * Phát triển **Streamlit Dashboard**: Hiển thị biểu đồ nến & lợi suất, bảng xếp hạng Market Concepts, thanh đo độ bất định (Uncertainty), bảng giám sát Drift cảnh báo sớm và khung chat tương tác với AI Agent.

### 3.2. Member 2 — Mô hình Offline, Tree-SHAP & Context Engine (XAI Core)
* **Huấn luyện & Đánh giá Đa mô hình (Tuần 2 – Tuần 3):**
  * Target: Tỷ suất sinh lời tương lai $y(t) = \frac{\text{Gold}_{t+24\text{h}} - \text{Gold}_t}{\text{Gold}_t}$ (hoặc log-return).
  * So sánh 6 thuật toán: Linear Regression, Random Forest, Gradient Boosting, AdaBoost, XGBoost, LightGBM.
  * Đánh giá qua `TimeSeriesSplit` / Walk-Forward Validation kèm Purge & Embargo $\ge 24\text{h}$; tối ưu siêu tham số bằng **Optuna**; đo MAE, RMSE, MAPE, Directional Accuracy.
* **Tích hợp SHAP & Xây dựng Context Engine (Tuần 3 – Tuần 5):**
  * Sử dụng `shap.TreeExplainer` để bóc tách đóng góp biên của từng đặc trưng.
  * Thiết kế bản đồ ánh xạ (Concept Mapping) thành 6–8 khái niệm kinh tế: `USD Weakness`, `Safe-Haven Demand`, `Real Yield Pressure`, `Market Momentum`, `Commodity Momentum`, `Monetary Policy & Inflation`.
  * Thuật toán tính `Context Score`: Cộng gộp SHAP nội bộ theo concept và chuẩn hóa thành các mức `Strong`, `Moderate`, `Weak`.
  * Trích xuất bằng chứng (Evidence Mapping) gắn số liệu biến động thực tế vào từng concept.
  * Ước tính độ bất định (Uncertainty Estimation) qua phương sai cây quyết định trong ensemble.
* **Chuẩn hóa Output & Prompt Template (Tuần 5 – Tuần 6):**
  * Đóng gói kết quả ra schema JSON chuẩn hóa (`Explanation Object`).
  * Thiết kế Prompt định hướng LLM chặt chẽ, ngăn chặn ảo giác (hallucination) số liệu.
  * Cung cấp service/API `POST /api/v1/xai/explain` cho Member 1.

### 3.3. Member 3 — Giám sát Drift, Continual Learning & Model Registry
* **Giám sát Phân phối Dữ liệu & Drift Detection (Tuần 2 – Tuần 4):**
  * **D1 — Feature Drift:** Sử dụng Evidently AI và KS-test/ADWIN theo dõi từng cột đặc trưng.
  * **D2 — Concept Drift (Prediction Error):** Theo dõi chuỗi sai số tuyệt đối $|e_t| = |\hat{y}_t - y_t|$ qua ADWIN và Page-Hinkley.
  * **D3 — Correlation Drift:** Giám sát rolling correlation giữa Vàng và DXY/Yield qua CUSUM.
  * **D4 — Explanation Drift (Nghiên cứu mới):** Đo lường sự dịch chuyển phân phối đóng góp của các Market Concepts bằng khoảng cách **Jensen-Shannon Divergence** ($D_{JS}$) giữa cửa sổ hiện tại và cửa sổ tham chiếu.
* **Kiến trúc Continual Learning & Replay Buffer (Tuần 4 – Tuần 6):**
  * Quản lý Replay Buffer Store (`data/processed/replay_buffer.parquet`) lưu mẫu đại diện của các chế độ thị trường cũ (Bull/Bear/Crisis/Sideways) chống Catastrophic Forgetting.
  * Thiết kế pipeline Retraining tự động: Khi phát hiện Drift $\rightarrow$ Kích hoạt huấn luyện mô hình **Candidate** trên (Dữ liệu mới $\cup$ Replay Buffer).
  * Cơ chế đánh giá Champion vs Challenger: Candidate chỉ được thăng hạng nếu vượt qua Champion trên dữ liệu mới và không suy thoái quá ngưỡng $\epsilon$ trên holdout replay buffer (đo lường Backward Transfer).
* **Quản trị Vòng đời Mô hình với MLflow Registry (Tuần 2 – Tuần 7):**
  * Quản lý artifacts trọng số (`.xgb`, `.lgb`), tham số và metrics.
  * Quản lý alias `Champion`, `Candidate`, `Archived`.
  * Nghiên cứu mở rộng mô hình học trực tuyến (River Streaming Regressor).

---

## 4. HỢP ĐỒNG GIAO TIẾP VÀ ĐIỂM CHẠM M1 $\leftrightarrow$ M2

### GIAO DIỆN 1: Dữ liệu Đào tạo & Suy luận (M1 bàn giao cho M2)
* **Phương thức:** File Apache Parquet `data/processed/features_point_in_time.parquet`.
* **Cấu trúc dữ liệu:**
```text
| timestamp_utc       | gold_return_24h | dxy_return_24h | vix_change_24h | us10y_yield_change | geopolitical_risk_score | russia_us_conflict_intensity | news_sentiment_mean | gold_rsi_14 | ... |
|---------------------|-----------------|----------------|----------------|--------------------|-------------------------|------------------------------|---------------------|-------------|-----|
| 2026-09-26 22:00:00 | +0.0052         | -0.0120        | +0.1500        | -0.0500            | 0.6800                  | 0.4000                       | -0.3200             | 58.2        | ... |
```

### GIAO DIỆN 2: Explanation Object (M2 bàn giao cho M1)
* **Phương thức:** REST API `POST /api/v1/xai/explain` (hoặc Python call).
* **JSON Schema chuẩn hóa:**
```json
{
  "contract_version": "1.0",
  "prediction_id": "pred_20260926_220000_xgb_v3",
  "timestamp_utc": "2026-09-26T22:00:00Z",
  "prediction": {
    "horizon": "24h",
    "expected_return": 0.0182,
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
        {"name": "dxy_return_24h", "value": -0.0120, "shap": 0.0072},
        {"name": "dxy_momentum_7d", "value": -0.0085, "shap": 0.0030}
      ],
      "evidence": ["DXY giảm 1.2% trong 24h qua", "Đà suy yếu DXY kéo dài 7 ngày"]
    },
    {
      "name": "Safe-Haven Demand",
      "score": 0.0091,
      "strength": "strong",
      "contributing_features": [
        {"name": "vix_change_24h", "value": 0.1500, "shap": 0.0061},
        {"name": "geopolitical_risk_score", "value": 0.6800, "shap": 0.0045},
        {"name": "russia_us_conflict_intensity", "value": 0.4000, "shap": 0.0032}
      ],
      "evidence": [
        "VIX tăng vọt 15%",
        "Chỉ số rủi ro địa chính trị GPR đạt 0.68",
        "Tiêu đề: Căng thẳng leo thang: Mỹ công bố lệnh trừng phạt mới và điều động lực lượng"
      ]
    }
  ],
  "uncertainty": 0.32,
  "disclaimer": "Giải thích thể hiện cách mô hình sử dụng các tín hiệu thị trường, không phải lời khuyên đầu tư."
}
```

### GIAO DIỆN 3: Evidence Store & Grounded Text Evidence (M1 cung cấp cho M2 & M3 & Agent)
* **Phương thức:** Python Interface `features/evidence_store.py` hoặc truy vấn trực tiếp bảng SQLite `news_evidence` tại `data/raw/market_quotes_raw.sqlite`.
* **Mục đích:** Cung cấp các tiêu đề tin tức thực tế (grounded evidence) để M2 chèn vào mảng `"evidence"` của Context Object, đồng thời hỗ trợ LangGraph Agent (M1) trích dẫn nguồn báo chí khi hội thoại với người dùng, loại bỏ hoàn toàn hiện tượng ảo giác (hallucination).
* **Đặc tả hàm truy xuất:**
```python
def get_top_news(date: str, topic: str = "geopolitics", limit: int = 3) -> list[dict]:
    """
    Args:
        date (str): Ngày cần lấy tin định dạng 'YYYY-MM-DD'
        topic (str): 'geopolitics' | 'gold_market' | 'monetary_policy' | 'all'
        limit (int): Số lượng bài báo trích dẫn tối đa (mặc định 3)
    Returns:
        list[dict]: Danh sách [{'headline': ..., 'risk_score': ..., 'source': ..., 'url': ...}]
    """
```

---

## 5. HỢP ĐỒNG GIAO TIẾP VÀ ĐIỂM CHẠM M1 $\leftrightarrow$ M3
*(Ứng dụng Data Engineering, Async Python Patterns, API Design Principles và ML Pipeline Workflow)*

Mối quan hệ giữa **M1 (Kỹ sư Dữ liệu & Agent)** và **M3 (Giám sát Continual Learning & MLOps)** tạo nên vòng lặp kín (feedback loop): M1 cung cấp dữ liệu kiểm chứng thực tế và tiêu thụ thông tin giám sát, trong khi M3 vận hành bộ não tự thích ứng và quản trị chất lượng mô hình phục vụ suy luận.

```text
┌─────────────────────────┐                            ┌─────────────────────────┐
│        MEMBER 1         │                            │        MEMBER 3         │
│ (Data & Agent Platform) │                            │  (Continual & MLOps)    │
└────────────┬────────────┘                            └────────────┬────────────┘
             │                                                      │
             │ (A) POST /api/v1/continual/labels (Batch đáo hạn)    │
             │─────────────────────────────────────────────────────►│ Prequential Eval
             │                                                      │ & Error Stream
             │                                                      │
             │ (B) GET /api/v1/continual/drift-status               │
             │◄─────────────────────────────────────────────────────│ Trả về D1/D2/D4 &
             │                                                      │ Model Version
             │                                                      │
             │ (C) POST /api/v1/continual/retrain (Async Trigger)   │
             │─────────────────────────────────────────────────────►│ 202 Accepted +
             │                                                      │ task_id
             │                                                      │
             │ (D) GET /api/v1/continual/retrain/{task_id} (Poll)   │
             │─────────────────────────────────────────────────────►│ Status: RUNNING
             │◄─────────────────────────────────────────────────────│         SUCCESS
             │                                                      │
             │ (E) MLflow Registry: Load Champion Model             │
             │◄─────────────────────────────────────────────────────│ Promote Alias
             │                                                      │ 'Champion'
```

---

### 5.1. GIAO DIỆN 3: Dòng chảy Ground-Truth Label & Prequential Evaluation Queue
* **Nguyên lý Kỹ thuật Dữ liệu (Data Engineering):**
  * Dự đoán phát ra tại thời điểm $t$ với kỳ hạn $h = 24\text{h}$ chỉ có thể đối soát sau khi nến tại $t+24\text{h}$ đóng cửa.
  * M1 quản lý bảng SQLite `unmatured_predictions` lưu lại các dự đoán đang chờ kết quả.
  * Khi Data Collection Agent của M1 nạp nến mới đóng cửa vào bảng `raw_market_quotes`, một tác vụ nền sẽ đối soát để tính giá trị thực tế $y_t = \frac{P_{t+24\text{h}} - P_t}{P_t}$ và đóng gói thành batch gửi sang M3.
* **Nguyên lý Xử lý Bất đồng bộ (Async Python Patterns):**
  * M1 gửi dữ liệu qua HTTP client bất đồng bộ (`httpx.AsyncClient`) mà không chặn chu kỳ thu thập dữ liệu chính.
  * M3 tiếp nhận request qua FastAPI background tasks hoặc hàng đợi bất đồng bộ (`asyncio.Queue`), tính toán sai số $e_t = \hat{y}_t - y_t$ và truyền vào stream cho ADWIN/Page-Hinkley detector.
* **Đặc tả REST API Endpoint:**
  * **Route:** `POST /api/v1/continual/labels`
  * **Request Body (Pydantic v2 Schema):**
```json
{
  "batch_id": "batch_lbl_20260927_220000",
  "records_count": 1,
  "labels": [
    {
      "prediction_id": "pred_20260926_220000_xgb_v3",
      "model_version": "xgb_v3.2",
      "ts_prediction_utc": "2026-09-26T22:00:00Z",
      "ts_maturity_utc": "2026-09-27T22:00:00Z",
      "price_at_t": 2650.50,
      "price_at_maturity": 2698.80,
      "actual_return": 0.01822,
      "actual_direction": 1
    }
  ]
}
```
  * **Response (200 OK):**
```json
{
  "status": "ACCEPTED",
  "processed_count": 1,
  "latest_mae_window_30": 0.0076,
  "drift_alert_triggered": false
}
```

---

### 5.2. GIAO DIỆN 4: API Truy vấn Trạng thái Giám sát & Drift Status
* **Nguyên lý Thiết kế API (API Design Principles):**
  * Endpoint cung cấp thông tin toàn diện về sức khỏe hệ thống: phiên bản mô hình Champion đang chạy, ngày retrain gần nhất, tình trạng của 3 loại drift (Feature Drift, Concept Drift, Explanation Drift).
  * Chuẩn hóa schema rõ ràng, kiểu dữ liệu chặt chẽ, dễ dàng hiển thị trực quan lên Streamlit Dashboard và cung cấp metadata cho LangGraph Agent tool `check_drift_status()`.
* **Đặc tả REST API Endpoint:**
  * **Route:** `GET /api/v1/continual/drift-status`
  * **Query Parameters (tùy chọn):** `include_feature_details=true&window_days=30`
  * **Response (200 OK - Pydantic Model `DriftStatusResponse`):**
```json
{
  "timestamp_utc": "2026-09-27T22:30:00Z",
  "active_model": {
    "version": "xgb_v3.2",
    "algorithm": "XGBoostRegressor",
    "promoted_at": "2026-09-20T10:00:00Z",
    "days_in_service": 7
  },
  "performance_metrics": {
    "recent_mae_30d": 0.0078,
    "baseline_mae": 0.0075,
    "directional_accuracy_30d": 0.585
  },
  "drift_summary": {
    "overall_status": "WARNING",
    "requires_retraining": true,
    "feature_drift": {
      "detected": false,
      "drifted_features": [],
      "p_value_threshold": 0.05
    },
    "concept_drift": {
      "detected": false,
      "metric": "ADWIN_error_rate",
      "current_error_level": 0.0081
    },
    "explanation_drift": {
      "detected": true,
      "js_divergence": 0.184,
      "threshold": 0.150,
      "dominating_concept": "Safe-Haven Demand",
      "shift_description": "Tỷ trọng đóng góp của Safe-Haven Demand tăng 15.2% do căng thẳng địa chính trị"
    }
  }
}
```

---

### 5.3. GIAO DIỆN 5: API Kích hoạt Huấn luyện lại Bất đồng bộ (Async Retrain Trigger & Polling)
* **Nguyên lý Bất đồng bộ & MLOps (Async Python & ML Pipeline Workflow):**
  * Quá trình huấn luyện lại mô hình Candidate (đọc dữ liệu mới $\cup$ Replay Buffer, huấn luyện cây, walk-forward validation và kiểm định phả hệ) tiêu tốn tài nguyên và thời gian (từ 30 giây đến vài phút).
  * **Tuyệt đối không chạy đồng bộ (synchronous blocking)** vì sẽ gây lỗi gateway timeout (504) trên Web UI.
  * M3 áp dụng mô hình **Asynchronous Task Pattern (202 Accepted + Polling URL)**:
    1. Client gửi yêu cầu retrain $\rightarrow$ Server khởi tạo task nền (dùng FastAPI `BackgroundTasks` hoặc hàng đợi), trả về ngay mã trạng thái `202 Accepted` kèm theo `task_id` và URL kiểm tra tiến trình.
    2. Client (UI hoặc Cron script của M1) thực hiện polling `GET /api/v1/continual/retrain/{task_id}` để cập nhật thanh tiến trình (progress bar).
* **Đặc tả REST API Endpoint 1: Kích hoạt Retrain:**
  * **Route:** `POST /api/v1/continual/retrain`
  * **Request Body:**
```json
{
  "trigger_reason": "EXPLANATION_DRIFT_EXCEEDED",
  "lookback_window_days": 180,
  "use_replay_buffer": true,
  "candidate_algorithm": "XGBoost"
}
```
  * **Response (202 Accepted):**
```json
{
  "task_id": "task_retrain_20260927_889a1c",
  "status": "QUEUED",
  "poll_url": "/api/v1/continual/retrain/task_retrain_20260927_889a1c",
  "estimated_duration_seconds": 60,
  "created_at": "2026-09-27T22:31:00Z"
}
```
  * **Trường hợp đã có tác vụ đang chạy (Error Envelope - 409 Conflict):**
```json
{
  "error": {
    "code": "RETRAIN_ALREADY_IN_PROGRESS",
    "message": "A retraining pipeline task is already active.",
    "details": {
      "active_task_id": "task_retrain_20260927_889a1c",
      "running_since": "2026-09-27T22:30:15Z"
    }
  }
}
```

* **Đặc tả REST API Endpoint 2: Kiểm tra Tiến trình Retrain (Polling):**
  * **Route:** `GET /api/v1/continual/retrain/{task_id}`
  * **Response khi đang chạy (200 OK):**
```json
{
  "task_id": "task_retrain_20260927_889a1c",
  "status": "RUNNING",
  "current_stage": "EVALUATING_CANDIDATE_VS_CHAMPION",
  "progress_percent": 75,
  "message": "Running walk-forward validation on holdout replay regimes..."
}
```
  * **Response khi hoàn thành & Thăng hạng (200 OK):**
```json
{
  "task_id": "task_retrain_20260927_889a1c",
  "status": "SUCCESS",
  "progress_percent": 100,
  "candidate_model_version": "xgb_v3.3",
  "evaluation_result": {
    "promoted_to_champion": true,
    "candidate_rmse": 0.0072,
    "champion_rmse": 0.0079,
    "backward_transfer_score": 0.985,
    "promotion_reason": "Candidate outperformed Champion on recent window and maintained 98.5% performance on historical regimes."
  },
  "completed_at": "2026-09-27T22:32:05Z"
}
```

---

### 5.4. Cơ chế Quản trị Replay Buffer & Đồng bộ Model Serving (MLOps)
* **Replay Buffer Management (`data/processed/replay_buffer.parquet`):**
  * Khi thị trường chuyển đổi giữa các trạng thái (Bull, Bear, Khủng hoảng, Đi ngang), các mô hình học máy truyền thống thường gặp hiện tượng quên thảm họa (Catastrophic Forgetting).
  * M3 sử dụng thuật toán **Reservoir Sampling** để lưu giữ 1.000 mẫu đặc trưng tiêu biểu của từng chế độ thị trường trong quá khứ.
  * M1 định kỳ cung cấp các bản snapshot lịch sử sạch từ Feature Store để M3 làm giàu Replay Buffer.
* **Đồng bộ hóa Model Serving giữa M1, M2 và M3 (MLflow Registry Signals):**
  * Khi Candidate vượt qua bài kiểm tra chất lượng và được M3 thăng hạng (Promote) thành `Champion` trong MLflow Model Registry:
    1. M3 phát tín hiệu cập nhật (Alias tag `Champion` được gán cho version mới).
    2. Endpoint suy luận của M1/M2 kiểm tra alias hoặc reload model artifact định kỳ mà **không cần khởi động lại server (Zero Downtime Serving)**.
    3. UI của M1 tự động cập nhật số phiên bản mô hình trên Dashboard.

---

## 6. NGUYÊN TẮC KỸ THUẬT CỐT LÕI (BỐN TRỤ CỘT)

### 6.1. Trụ cột 1: Kỹ thuật Dữ liệu (Data Engineering)
1. **Quản lý trục thời gian Point-in-Time:** Mỗi bản ghi bắt buộc có 2 trường thời gian:
   - `ts_observation_utc`: Thời điểm cây nến hoặc kỳ báo cáo kết thúc.
   - `ts_available_utc`: Thời điểm dữ liệu chính thức được công bố ra công chúng. Mọi phép tính feature tại $t$ chỉ được dùng dữ liệu có `ts_available_utc <= t`.
2. **Data Quality Gates (Kiểm soát chất lượng):**
   - Không được phép thiếu quá 0.5% số nến của Gold trong tập dữ liệu lịch sử.
   - Range Sanity Check: $1000 \le \text{Gold} \le 5000$; $5 \le \text{VIX} \le 150$; $-2.0\% \le \text{US10Y Yield} \le 15.0\%$.
   - **No Lookahead Imputation:** Cấm tuyệt đối `bfill()`.

### 6.2. Trụ cột 2: Lập trình Bất đồng bộ (Async Python Patterns)
1. **Non-blocking API Gateway:** Mọi I/O-bound operations (gọi API Yahoo/FRED, truy vấn database, gọi LLM, gọi REST API liên module) phải dùng cú pháp `async/await` với thư viện tương thích (`httpx`, `asyncpg`, `aiosqlite`).
2. **Timeouts & Exponential Backoff:** Tất cả network requests giữa M1, M2 và M3 phải có timeout xác định (mặc định 5s cho API dữ liệu, 30s cho LLM) kèm cơ chế retry lũy thừa (1s, 2s, 4s).
3. **Structured Concurrency:** Gom cụm các tác vụ song song bằng `asyncio.gather` hoặc `asyncio.TaskGroup` để đảm bảo khi một task gặp lỗi nghiêm trọng thì toàn bộ context được dọn dẹp sạch sẽ.

### 6.3. Trụ cột 3: Chuẩn hóa Thiết kế API (API Design Principles)
1. **URI Conventions:** Dùng danh từ số nhiều, phân cấp rõ ràng theo nghiệp vụ (`/api/v1/continual/...`, `/api/v1/xai/...`).
2. **Schema Validation:** Toàn bộ đầu vào và đầu ra đều được kiểm tra chặt chẽ qua **Pydantic v2 Models**.
3. **Semantic Status Codes:**
   - `200 OK`: Truy vấn thành công có dữ liệu trả về ngay.
   - `202 Accepted`: Tác vụ nền đã được đưa vào hàng đợi xử lý (Retraining, Heavy Processing).
   - `400 Bad Request`: Tham số không hợp lệ.
   - `409 Conflict`: Đã có một tác vụ trùng lặp đang chạy.
   - `422 Unprocessable Entity`: Dữ liệu payload sai định dạng schema.
   - `503 Service Unavailable`: Dịch vụ tạm thời bận hoặc model registry đang nạp phiên bản mới.
4. **Error Envelope:** Chuẩn hóa thông báo lỗi với cấu trúc nhất quán gồm `code`, `message`, `details`.

### 6.4. Trụ cột 4: Vận hành ML Pipeline (MLOps & Continuous Training)
1. **Chống Catastrophic Forgetting:** Không bao giờ huấn luyện Candidate chỉ trên dữ liệu gần nhất; luôn trộn dữ liệu mới với Replay Buffer theo tỷ lệ $70\% - 30\%$.
2. **Kiểm định Phả hệ Khắt khe (Validation Gates):**
   - Candidate phải có $\text{RMSE}_{\text{new}} \le \text{RMSE}_{\text{champion\_on\_new}} \times 0.95$ (cải thiện ít nhất 5%).
   - $\text{Score}_{\text{backward\_transfer}} \ge 0.95$ (hiệu năng trên các chế độ thị trường cũ không được tụt quá 5%).
3. **Version Lineage:** Mọi phiên bản mô hình được ghi lại đầy đủ thông tin: commit hash, dataset hash, hyperparameters, drift triggers và metrics đối soát trong MLflow.

---

## 7. MA TRẬN TIẾN ĐỘ & PHỤ THUỘC 3 THÀNH VIÊN THEO TUẦN (TUẦN 1 – 8)

```mermaid
gantt
    title Lộ trình 8 tuần phối hợp 3 Thành viên
    dateFormat  YYYY-MM-DD
    section Member 1 (Data & Agent)
    API & DB Schema Setup (W1)         :a1, 2026-10-01, 7d
    Historical Dataset v1 (W2)        :a2, after a1, 7d
    Feature Store Parquet (W3)        :a3, after a2, 7d
    Data Collection Agent (W4)        :a4, after a3, 7d
    LangGraph Agent Skeleton (W5)     :a5, after a4, 7d
    FastAPI & Streamlit UI (W6)       :a6, after a5, 7d
    Integration & Leakage Audit (W7)  :a7, after a6, 7d
    Demo & Final Report (W8)          :a8, after a7, 7d

    section Member 2 (ML & XAI)
    Research SHAP & Concept (W1)      :b1, 2026-10-01, 7d
    Baseline Models (W2)              :b2, after b1, 7d
    Train XGBoost/LightGBM (W3)       :b3, after b2, 7d
    Tree-SHAP & Context Engine (W4)   :b4, after b3, 7d
    Explanation JSON & Prompt (W5)    :b5, after b4, 7d
    Explanation API Service (W6)      :b6, after b5, 7d
    XAI Evaluation (W7)               :b7, after b6, 7d
    Final Polish & Docs (W8)          :b8, after b7, 7d

    section Member 3 (Continual & MLOps)
    Setup MLflow & River/Evidently (W1):c1, 2026-10-01, 7d
    MLflow Tracking Server (W2)       :c2, after c1, 7d
    Drift Prototype & Online Exp (W3) :c3, after c2, 7d
    Drift Detectors D1-D4 (W4)        :c4, after c3, 7d
    Retraining Pipeline & Replay (W5) :c5, after c4, 7d
    Continual Learning API (W6)       :c6, after c5, 7d
    Static vs Continual Benchmark (W7):c7, after c6, 7d
    Presentation & Demo (W8)          :c8, after c7, 7d
```

### Bảng chi tiết điểm chạm theo từng tuần:

| Tuần | Member 1 (Data & Agent) | Member 2 (ML & XAI) | Member 3 (Continual & MLOps) | Điểm chạm giao tiếp liên module |
|---|---|---|---|---|
| **Tuần 1** | Khảo sát API (Yahoo, FRED, News), dựng schema DB | Nghiên cứu SHAP, Concept XAI, dựng draft mapping | Setup MLflow tracking server, đọc tài liệu River & Evidently | Cả 3 chốt **Feature Registry**, danh sách **Market Concepts** và chuẩn mã lỗi API |
| **Tuần 2** | Thu thập historical data, làm sạch, xử lý múi giờ UTC | Huấn luyện Linear Regression & Random Forest baseline | Prototype Drift Detection pipeline với Evidently trên dữ liệu mẫu | **M1 $\rightarrow$ M2 & M3:** Bàn giao `Dataset v1 (Historical)` để M2 train baseline và M3 test pipeline |
| **Tuần 3** | Feature engineering (RSI, MACD, FinBERT GPR score) | Huấn luyện 6 models (XGBoost, LightGBM...), tune Optuna | Thử nghiệm online learning với River trên gold return stream | **M1 $\rightarrow$ M2 & M3:** Xuất bản `features_point_in_time.parquet` chính thức |
| **Tuần 4** | Xây dựng Data Collection Agent chạy định kỳ tự động | Tích hợp Tree-SHAP, hoàn thành Context Engine v1 | Tích hợp 4 loại Drift Detectors (D1, D2, D3, D4) trên dữ liệu thật | **M2 $\rightarrow$ M3:** Gửi SHAP matrix để M3 đo lường Explanation Drift ($D_{JS}$); **M2 $\rightarrow$ M1:** Draft Explanation Object |
| **Tuần 5** | Dựng khung LangGraph Agent (State, Tool definitions) | Hoàn thiện Explanation JSON & LLM Prompt Template | Hoàn thành pipeline Retraining: Trigger $\rightarrow$ Replay Buffer $\rightarrow$ Champion/Candidate | **M3 $\rightarrow$ M1:** Bàn giao draft `drift-status` API; **M2 $\rightarrow$ M1:** Bàn giao module `xai/` |
| **Tuần 6** | Tích hợp toàn diện: LangGraph kết nối M2 & M3 APIs, dựng Streamlit UI | Triển khai Explanation API endpoint `POST /api/v1/xai/explain` | Hoàn thiện Continual Learning API: `drift-status` và `retrain` async endpoint | **MỐC TÍCH HỢP QUYẾT ĐỊNH:** Chạy toàn bộ pipeline End-to-End từ nạp dữ liệu đến hiển thị UI |
| **Tuần 7** | Tối ưu hóa UI/UX, kiểm thử rò rỉ dữ liệu (`test_leakage.py`) | Đánh giá XAI (Faithfulness, Consistency, Human Evaluation) | Chạy thực nghiệm đánh giá Static vs Continual Model, đo lường Backward Transfer | Cả 3 chạy **Leakage Audit**, tổng hợp biểu đồ thực nghiệm và số liệu benchmark |
| **Tuần 8** | Hoàn thiện kịch bản Demo trực quan | Tổng kết báo cáo phần Mô hình & Context XAI | Tổng kết báo cáo phần Continual Learning & Drift Dashboard | Hợp nhất mã nguồn, đóng gói sản phẩm, hoàn thành báo cáo tốt nghiệp và slide bảo vệ |

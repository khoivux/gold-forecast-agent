# 📋 CONCEPT — Tổng quan kiến trúc & tiến độ dự án

> **⚠️ BẮT BUỘC ĐỌC FILE NÀY TRƯỚC KHI VIẾT CODE.**
> **⚠️ SAU KHI HOÀN THÀNH, CẬP NHẬT LẠI FILE NÀY.**

File này là **nguồn sự thật duy nhất** (single source of truth) về:
- Kiến trúc tổng thể của dự án
- Ai đã làm gì, ở đâu
- Các quy ước chung (naming, data format, API contract)
- Dependencies giữa các thành phần

---

## 📁 Cấu trúc thư mục

```
DATN/
├── CONCEPT.md              ← FILE NÀY — BẮT BUỘC ĐỌC
├── config/
│   └── concepts.yaml       ← Cấu hình Concept Mapping (dynamic)
├── models/                  ← [M2] ML models + training pipeline
├── xai/                     ← [M2] Explainable AI — Context-level XAI
├── db/                      ← [M2] Database layer (SQLAlchemy)
├── api/                     ← [M2] FastAPI endpoints
├── scripts/                 ← [M2] Test scripts
├── data/                    ← Dữ liệu (CSV, DB)
├── saved_models/            ← Models đã train (.joblib)
├── docs/                    ← Tài liệu dự án
├── notebooks/               ← Jupyter notebooks (thí nghiệm)
├── experiments/             ← Kết quả thí nghiệm
└── requirements.txt         ← Dependencies

module-3/                    ← [M3] Online + Continual Learning (độc lập, dữ liệu THEO NGÀY)
├── config/online_config.yaml  ← mọi hằng số: mốc chia, 8 chế độ thị trường, α, ngưỡng
├── build_dataset.py           ← tải + căn dữ liệu (yfinance + FRED)
├── data_io/                   ← download.py, align.py
├── features/                  ← online_features.py (bộ tạo feature có trạng thái)
├── core/                      ← prequential.py, delay_queue.py, normalizer.py, pretrain.py
├── learners/                  ← base.py (B1), online.py (CapyMOA), periodic.py (B2)
├── metrics/                   ← accuracy, fading, inference, drift_response, cost
├── plots/                     ← G1, G2, G3
├── experiments/               ← run_experiment.py, tune_pretrain.py
├── tests/                     ← test_leakage.py (13 test)
└── results/                   ← bảng CSV + hình PNG
```

---

## 🎯 Mục tiêu dự án

Hệ thống **dự đoán giá vàng** kết hợp **Explainable AI (XAI)** giải thích lý do dự đoán bằng ngôn ngữ tự nhiên.

**Luồng chính:**
```
Dữ liệu thị trường → Feature Engineering → ML Model → Prediction
                                                          ↓
                                              SHAP → Context Engine → Evidence
                                                          ↓
                                              Explanation Object → LLM → Giải thích NL
```

---

## 👥 Phân công thành viên

### Member 1 (M1) — Data & Agent
- [ ] Thu thập dữ liệu thị trường (giá vàng, DXY, VIX, SP500, dầu thô, lãi suất...)
- [ ] Thu thập tin tức địa chính trị / tài chính → chuẩn hóa thành features
- [ ] Feature engineering
- [ ] Tích hợp Agent gọi API dự đoán

### Member 2 (M2) — ML Models & XAI ✅
> Chi tiết xem mục [Công việc M2](#-member-2-m2--đã-hoàn-thành) bên dưới.

### Member 3 (M3) — Online + Continual Learning 🔄
> Code tại [`module-3/`](../module-3/README.md). Đặc tả: `docs/Report - KhanhDQ/README.md`.

**Đã xong (Vòng 1 + phần lớn Vòng 2):**
- [x] Pipeline dữ liệu theo ngày: 5.975 phiên, 2003-01-03 → 2026-10-15 (yfinance `GC=F`/`DX-Y.NYB`/`^VIX` + FRED `DFII10`)
- [x] Căn lịch theo lịch giao dịch vàng, forward fill, áp publication lag — **cấm interpolate**
- [x] Bộ tạo feature có trạng thái, tạo *trong* vòng lặp (8 feature core / 21 full)
- [x] Vòng lặp prequential + hàng đợi trễ `h` — dự đoán trước, học sau
- [x] 5 cấu hình: B1 persistence, B2 retrain quý, M1a/M1b online, M2 pretrain+online
- [x] Bộ metrics đầy đủ: RelMAE + KTC block bootstrap, Diebold–Mariano, theo chế độ, phản hồi drift, chi phí D1/D2/D3
- [x] 4 đồ thị: G1 sai số phai dần, G2 Q_t, G3 chi phí–độ chính xác, đồ thị lão hoá B2
- [x] 13 test chống rò rỉ — **tất cả pass**
- [x] Nhiệm vụ phụ (dự đoán biến động): **RelMAE 0,934, KTC [0,906–0,963]** — kết quả dương

**Kết quả chính:** online learning thắng retrain định kỳ có ý nghĩa thống kê (M1a vs B2, DM p = 0,0099) với chi phí tính toán thấp hơn **10,2 lần** và không cần lưu dữ liệu lịch sử. Không có bằng chứng thắng persistence trên nhiệm vụ return (p = 0,16) — đúng như kỳ vọng với return vàng theo ngày.

**Còn lại (Vòng 3):**
- [ ] Drift detector hai tầng (KSWIN trên feature + ADWIN/Page-Hinkley trên `|e|`) — tham số đã có trong config, `drift.enabled: false`
- [ ] Pool model có trọng số theo sai số phai dần + đồ thị trọng số (nguyên liệu XAI cho M2)
- [ ] Ma trận chế độ 8×8 + forgetting measure
- [ ] FIMT-DD và ARF-Reg vào bảng so sánh
- [ ] Interface với M2: nhận SHAP/metrics, trả signal promote + REST `drift-status`

---

## 📐 Quy ước chung (CONVENTIONS)

### Data Format
- **Timestamp:** Cột `timestamp`, kiểu `datetime`, hourly (1 row = 1 giờ)
- **Target:** `target_return` = % thay đổi giá vàng sau 24h
- **Features:** Tất cả cột không phải `timestamp`, `gold_price`, `target_return`
- **File format:** CSV hoặc Parquet

### Feature Naming
- `snake_case`, tiếng Anh
- Ví dụ: `dxy`, `us_10y_yield`, `vix`, `rsi_14`, `gpr_index`
- Event-driven features: default = 0 khi không có sự kiện

### Concept Mapping
- Định nghĩa tại: `config/concepts.yaml`
- Khi thêm feature mới: **BẮT BUỘC** cập nhật `concepts.yaml`
- Không hardcode concept mapping trong code

### Database
- SQLite: `data/gold_xai.db`
- ORM: SQLAlchemy (models tại `db/models.py`)
- 4 bảng: `market_data`, `event_data`, `event_sources`, `predictions`

### API
- Framework: FastAPI
- Base URL: `/` (chạy local bằng uvicorn)
- Endpoints: xem `api/xai_routes.py`

---

## ✅ Member 2 (M2) — Đã hoàn thành

### 1. ML Models (`models/`)

| File | Mô tả | Status |
|------|--------|--------|
| `models/__init__.py` | Package init | ✅ |
| `models/baseline.py` | LinearRegression + RandomForest | ✅ |
| `models/gradient_boosting.py` | GradientBoosting Regressor | ✅ |
| `models/adaboost_model.py` | AdaBoost Regressor | ✅ |
| `models/xgboost_model.py` | XGBoost + Optuna tuning | ✅ |
| `models/lightgbm_model.py` | LightGBM + Optuna tuning | ✅ |
| `models/data_utils.py` | Load data, tạo target, TimeSeriesSplit | ✅ |
| `models/evaluation.py` | MAE, RMSE, MAPE, Directional Accuracy | ✅ |
| `models/train.py` | Unified training pipeline (6 models × N folds) | ✅ |
| `models/predict.py` | GoldPredictor — load model + predict cho production | ✅ |

**Model Registry** (6 models):
1. LinearRegression (baseline)
2. RandomForest (baseline)
3. GradientBoosting
4. AdaBoost
5. **XGBoost** ← Candidate chính
6. **LightGBM** ← Candidate thay thế

**Training Pipeline:**
- Sử dụng `TimeSeriesSplit` (walk-forward validation) — **KHÔNG dùng random k-fold**
- Tự động train tất cả 6 models, so sánh, chọn best model
- Save best model dưới dạng `.joblib` tại `saved_models/`

### 2. Explainable AI (`xai/`)

| File | Mô tả | Status |
|------|--------|--------|
| `xai/__init__.py` | Package init | ✅ |
| `xai/shap_explainer.py` | SHAP TreeExplainer wrapper | ✅ |
| `xai/concept_mapper.py` | Dynamic concept mapping (load từ YAML) | ✅ |
| `xai/context_engine.py` | Gom SHAP → Concept scores → Strength labels | ✅ |
| `xai/evidence.py` | Feature values → human-readable evidence strings | ✅ |
| `xai/explanation.py` | Explanation Object generator (JSON output) | ✅ |
| `xai/llm_explanation.py` | LLM natural language explanation + fallback template | ✅ |

**XAI Pipeline:**
```
Features → SHAP TreeExplainer → SHAP values per feature
    → Concept Mapper (YAML config) → Group features into concepts
    → Context Engine → Context scores + strength (strong/moderate/weak)
    → Evidence Mapper → Human-readable evidence strings
    → Explanation Object (JSON) → LLM → Natural language explanation
```

**Concept Mapping (8 concepts hiện tại + 2 event-driven):**
1. USD Weakness (dxy)
2. Real Yield Pressure (us_10y_yield, fed_rate)
3. Safe-Haven Demand (vix, sp500)
4. Market Momentum (rsi_14, momentum_*, macd, macd_signal)
5. Trend Indicators (sma_*, ema_*)
6. Volatility (volatility_*, bb_width)
7. Market Sentiment (sentiment_score, news_volume, social_buzz)
8. Energy Market (crude_oil)
9. **Geopolitical Risk** (gpr_index, conflict_intensity, sanctions_score) — event-driven
10. **Financial News Impact** (fed_speech_score, macro_surprise, crisis_indicator) — event-driven

**Event-driven features:**
- Default = 0 khi không có sự kiện
- SHAP tự động điều chỉnh trọng số
- Khi có sự kiện: SHAP nâng importance → XAI giải thích + truy xuất nguồn

### 3. Database (`db/`)

| File | Mô tả | Status |
|------|--------|--------|
| `db/__init__.py` | Package init | ✅ |
| `db/models.py` | SQLAlchemy ORM — 4 bảng | ✅ |
| `db/repository.py` | CRUD operations + query helpers | ✅ |

**4 bảng:**
- `market_data` — Dữ liệu thị trường (features JSON, linh hoạt)
- `event_data` — Sự kiện địa chính trị/tài chính (event-driven features)
- `event_sources` — Nguồn gốc sự kiện (URL, bài báo gốc) → **TRUY XUẤT LẠI ĐƯỢC**
- `predictions` — Lịch sử prediction + explanation object

**Truy xuất nguồn:**
```
Prediction → explanation_object.contexts
    → EventData (gpr_index=82.0, summary="Căng thẳng...")
    → EventSource (Reuters URL, Bloomberg URL, GPR Caldara URL)
    → User click xem bài báo gốc
```

### 4. Config (`config/`)

| File | Mô tả | Status |
|------|--------|--------|
| `config/concepts.yaml` | Dynamic concept mapping + evidence templates | ✅ |

**Cách thêm feature mới:** Chỉ cần sửa `config/concepts.yaml`, không cần sửa code.

### 5. API (`api/`)

| File | Mô tả | Status |
|------|--------|--------|
| `api/__init__.py` | Package init | ✅ |
| `api/xai_routes.py` | FastAPI endpoints (predict, explain, health) | ✅ |

**Endpoints:**
- `POST /predict` — Prediction only
- `POST /explain` — Prediction + Context + Evidence (JSON)
- `POST /explain/natural` — Prediction + LLM natural language
- `GET /health` — Health check

> ⚠️ `FeaturesInput` schema trong `xai_routes.py` cần cập nhật khi M1 xác định feature list cuối cùng.

### 6. Scripts (`scripts/`)

| File | Mô tả | Status |
|------|--------|--------|
| `scripts/generate_sample_data.py` | Sinh dữ liệu mẫu (2000 rows, 28 features) | ✅ |
| `scripts/run_pipeline_test.py` | Test toàn bộ ML pipeline end-to-end | ✅ |
| `scripts/run_xai_test.py` | Test toàn bộ XAI pipeline end-to-end | ✅ |
| `scripts/run_db_test.py` | Test DB + demo truy xuất nguồn | ✅ |

### 7. Data (`data/`)

| File | Mô tả | Status |
|------|--------|--------|
| `data/sample_gold_data.csv` | Dữ liệu mẫu (1928 rows, 30 columns) | ✅ |
| `data/sample_explanation.json` | Explanation Object mẫu | ✅ |
| `data/gold_xai.db` | SQLite database | ✅ |

---

## 🔗 Dependencies giữa các thành phần

```
M1 (Data) ──────────────────────────────────────────┐
  │ Cung cấp:                                       │
  │  - CSV/Parquet với features                      │
  │  - Event data (GPR, GDELT) → save vào DB        │
  │  - Gọi API /explain để lấy explanation           │
  │                                                  │
  ▼                                                  │
M2 (Models + XAI) ──────────────────────────────────│
  │ Input:                                           │
  │  - data/*.csv hoặc DB market_data                │
  │  - config/concepts.yaml                          │
  │ Output:                                          │
  │  - saved_models/*.joblib                         │
  │  - API endpoints (/predict, /explain)            │
  │  - Explanation Object (JSON)                     │
  │                                                  │
  ▼                                                  │
M3 (nếu có) ────────────────────────────────────────┘
```

---

## 📝 Changelog

| Ngày | Member | Thay đổi |
|------|--------|----------|
| 2026-10-02 | M2 | Khởi tạo models/, xai/, db/, api/, scripts/, config/ |
| 2026-10-02 | M2 | Thêm 6 ML models + training pipeline |
| 2026-10-02 | M2 | Thêm XAI pipeline (SHAP → Context → Evidence → Explanation) |
| 2026-10-02 | M2 | Thêm DB layer (SQLAlchemy) với truy xuất nguồn sự kiện |
| 2026-10-02 | M2 | Tạo config/concepts.yaml — dynamic concept mapping |
| 2026-10-02 | M2 | Tạo sample data + test scripts cho toàn bộ pipeline |
| 2026-10-16 | M3 | Khởi tạo `module-3/` — pipeline online + continual learning theo ngày |
| 2026-10-16 | M3 | Pipeline dữ liệu 2003→2026 (5.975 phiên), căn lịch + publication lag |
| 2026-10-16 | M3 | Vòng lặp prequential + hàng đợi trễ `h`; 5 cấu hình B1/B2/M1a/M1b/M2 |
| 2026-10-16 | M3 | Bộ metrics: RelMAE, block bootstrap, Diebold–Mariano, drift response, chi phí |
| 2026-10-16 | M3 | 13 test chống rò rỉ — tất cả pass |
| 2026-10-16 | M3 | Thêm 5 concept `(M3 daily)` + 21 feature vào `config/concepts.yaml` |
| | | *(Thêm dòng mới khi có thay đổi)* |

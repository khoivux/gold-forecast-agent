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
├── README.md                  ← sơ đồ module-3
├── final/                     ← CODE CUỐI CÙNG (từ 09/11/2026)
│   ├── config/                  data.yaml (14 chuỗi, độ trễ), concepts.yaml (21 feature → 10 concept),
│   │                            experiment.yaml, detectors.yaml + tuned.yaml (sinh tự động)
│   ├── data_pipeline/           tải thô, căn lịch, cập nhật hằng ngày, snapshot
│   ├── features/                build_features.py (21 feature log return)
│   ├── experiment/              thử nghiệm 3 pipeline × 4 model (protocol: experiment_protocol.md)
│   ├── results/                 ngưỡng drift (giả lập), tune 2003–2008, kết quả chạy
│   ├── tests/                   chống rò rỉ, canh giữ feature, kiểm tra trước khi chạy thử nghiệm
│   └── data/                    feature_shortlist.md, snapshot_2026-11-06/ (dữ liệu chốt)
└── experiments/               ← CODE CŨ (vòng 1–38), giữ để tham khảo; chạy từ module-3/experiments/
    ├── config/online_config.yaml  ← mọi hằng số: mốc chia, 8 chế độ thị trường, α, ngưỡng
    ├── build_dataset.py           ← tải + căn dữ liệu (yfinance + FRED)
    ├── data_io/ features/ core/ learners/ continual/ metrics/ plots/
    ├── experiments/               ← 68 script thí nghiệm (run_experiment.py, ...)
    ├── tests/                     ← test_leakage.py, test_learners.py
    ├── results/                   ← bảng CSV + hình PNG
    └── README.md, EXPERIMENTS.md, feature.md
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
> Cập nhật 2026-10-20. Nhánh `feat/module-3`.

**Tần suất: THEO NGÀY.** Nhóm đã chốt daily (xem `m1_m2_feature_resolution.md`
trên nhánh `fix/module1-module2-compatibility`) — `AGENTS.md` còn ghi hourly là
tàn dư, cần sửa.

**Đã xong:**
- [x] Dữ liệu 2003-01-03 → 2026-10-15, 5.975 phiên, **14 chuỗi**: vàng `GC=F`,
      DXY, VIX, lãi suất thực DFII10, dầu, S&P 500, bạc, DGS10, breakeven,
      **GPR daily** (×3: tổng/đe doạ/hành động), DGS2, CPI. Căn lịch vàng,
      forward fill, publication lag từng chuỗi — **cấm interpolate**
- [x] Prequential + hàng đợi trễ `h` — dự đoán trước, học sau, một lượt
- [x] Cấu hình: **B0** trung bình lịch sử, **B1** persistence, B2 retrain quý,
      M1a/M1b online, M2 pretrain+online, **M3 continual**, POOL
- [x] Drift detection hai tầng — **đang bật**: ADWIN + Page-Hinkley trên `|e|`,
      cảnh báo tỷ số sai số mờ (Gama), KS trên feature (Bonferroni)
- [x] Continual learning (M3): replay buffer phân đoạn + tập thi tách hẳn +
      shadow 20 phiên + cửa kiểm hai điều kiện (thắng mới ≥2% VÀ quên cũ ≤5%)
- [x] Ma trận chế độ 8×8 + BWT / forgetting / FWT, CI bootstrap ghép đôi
- [x] Task hướng riêng (phân loại, xác suất) — Brier skill, AUC, Pesaran–
      Timmermann, phân rã Murphy, hiệu chuẩn Platt online
- [x] Dự báo mật độ ghép hướng + độ lớn — CRPS, Kupiec, Christoffersen
- [x] Metrics: + Romano–Wolf stepdown, Clark–West, trung vị Kaplan–Meier cho
      phục hồi, nhóm C neo theo 3 bộ mốc
- [x] 13 test chống rò rỉ — **tất cả pass**

**Kết quả chính (đọc kỹ cột baseline):**

| Nhiệm vụ | Kết quả | Kết luận |
|---|---|---|
| Biến động h=5 | M2 RelMAE **0,9284** vs B1 (p<0,0001, 8/8 chế độ, thắng GARCH); **0,9578** [0,9345; 0,9820] vs **B0**, p=0,0002; R² +6,7%. Sau tinh chỉnh đồng thời (vòng 19): **0,9233** vs B1, **0,9525** vs B0. **HAR** fit mỗi ngày: 0,931 vs B1 — M2 ngang HAR (p=0,30, vòng 20). **Vòng 27 thêm GVZ: 0,9105 vs B1, 0,9391 vs B0, R² 10,4%. Vòng 28 chốt HAR+GVZ online: 0,8978 vs B1, 0,9260 vs B0, R² 15,0%** | **Dương, vững** — nhưng ~40% phần hơn B1 là độ chệch của nhãn, và toàn bộ kỹ năng là hiệu ứng HAR |
| Return vs B1 (dự báo 0) | 12/24 cấu hình thắng có ý nghĩa | Bị lừa bởi drift ↓ |
| Return vs **B0** (trung bình lịch sử) | **0/24** thắng có ý nghĩa | **Mọi "kỹ năng" return là drift** |
| Online vs retrain **cửa sổ trượt** (B2-504) | B2 RelMAE 1,4232, quên gấp 12,5 lần | **Online thắng áp đảo** |
| Online vs retrain **toàn bộ lịch sử** (B2-exp) | 0,9284 vs 0,9220, p=0,296 — hòa | **Hòa độ chính xác; online rẻ hơn 63 lần, không lưu dữ liệu** |
| Continual (M3) vs online thuần (M1a) | Forgetting chênh −0,0028, p=0,684 | Không giảm quên đo được |
| Kho model theo chế độ (gọi lại khi drift) | Giúp 2 lần (vàng, bạc), **hại** ở lần nhân rộng duy nhất (đậu tương p=0,0013) | Không nhân rộng được |

| Online vs model **train một lần** năm 2008 (đóng băng) | Biến động: hòa (p=0,89). Return: online thắng p≈0,02 | **Online hạn chế thiệt hại khi quan hệ trôi** |
| Quy luật mùa thu của vàng (Baur 2013) | Đảo ngược ngoài mẫu; online chặn thiệt hại −2% vs đóng băng −27% | Concept drift ngoài đời thực |

| XAI mô hình biến động theo concept | Volatility Persistence dẫn đầu cả 8 chế độ; giải thích đổi do dữ liệu (tương quan 0,975) | Lưu ý: gộp SHAP **có dấu** trong concept, không `Σ\|SHAP\|` |

**Cơ chế quên (vòng 9b):** quên do **vứt dữ liệu cũ bằng cửa sổ cứng**, không do
fit theo lô — B2 mở rộng gần như không quên (Forgetting 0,0045), online bước hằng
số quên vừa phải (0,0686) vì trí nhớ suy giảm theo hàm mũ.

**H2 phát biểu lại:** online đạt độ chính xác ngang retrain theo lô trên toàn bộ
lịch sử với 1/63 chi phí và không lưu dữ liệu; thắng áp đảo retrain cửa sổ trượt.
Chi tiết từng vòng: `module-3/experiments/EXPERIMENTS.md`.

B1 (dự báo lợi suất 0) **quá yếu** cho tài sản có xu hướng: vàng tăng
$1.200 → $4.190 trong 2017–2026. Benchmark đúng theo literature (Welch &
Goyal 2008, Campbell & Thompson 2008) là trung bình lịch sử B0.

Tín hiệu thăm dò (CHƯA là phát hiện): trên loss bình phương, kim loại quý
có R²oos vs B0 +0,3–0,6% ở h=5, tập trung ở giai đoạn biến động cao, bền khi
cắt ngày cực đoan — nhưng **trượt 2 lần xác nhận đăng ký trước** (vòng 4, 5) và
power tính trước chỉ ~26–51%. Nằm ở trần phát hiện của lượng dữ liệu hiện có.

**Còn lại:**
- [ ] Kho model theo chế độ cho concept tái diễn (kích hoạt lại model chế độ cũ)
- [ ] 5 seed cho POOL và M3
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
| 2026-10-16 | M3 | Drift hai tầng, continual (replay + cửa kiểm), pool, calibration nối vào runner |
| 2026-10-19 | M3 | GARCH/GJR/EGARCH, Kalman, gradient boosting B2, sweep CapyMOA, deep learning 5 seed |
| 2026-10-19 | M3 | Ma trận chế độ 8×8 + BWT/forgetting/FWT với CI bootstrap ghép đôi |
| 2026-10-19 | M3 | Sửa 5 lỗi metrics: nhóm C rỗng, trung bình kiểm duyệt, mae_usd, thiếu Romano–Wolf, thiếu trần R² |
| 2026-10-19 | M3 | Dự báo mật độ (CRPS/Kupiec/Christoffersen); task hướng riêng (Brier/AUC/PT/Platt) |
| 2026-10-19 | M3 | Thêm GPR daily, DGS2, CPI + 13 feature (`m1_set`) từ module-1/2 — kết quả âm |
| 2026-10-20 | M3 | Thêm 4 concept `(M3 daily)` + 13 feature vào `config/concepts.yaml` |
| 2026-10-20 | M3 | Baseline **B0** trung bình lịch sử: phát hiện mọi kỹ năng return là drift (0/24 thắng B0) |
| 2026-10-20 | M3 | Vòng 2–5 có đăng ký trước: combination forecast, Clark–West, cổng biến động, xác nhận ngoài mẫu — đều âm |
| 2026-10-20 | M3 | Vòng 6–8: kho model theo chế độ (gọi lại khi drift) — không nhân rộng được |
| 2026-10-20 | M3 | Vòng 9–9b: quên do cửa sổ cứng vứt dữ liệu, không do fit theo lô |
| 2026-10-20 | M3 | Vòng 10: H2 phát biểu lại — online ngang batch toàn lịch sử, rẻ hơn 63 lần |
| 2026-10-20 | M3 | Thêm `module-3/EXPERIMENTS.md` — sổ thí nghiệm có commit đăng ký trước |
| 2026-10-20 | M3 | Vòng 14–17: tổ hợp CLS, hiệu ứng mùa thu đảo ngược, online vs offline đóng băng |
| 2026-10-20 | M3 | Thêm 2 concept `(M3 daily)`: Volatility Persistence, Downside Risk (8 feature HAR/semivol trước đó chưa có concept) |
| 2026-10-20 | M3 | Vòng 18: XAI theo concept cho mô hình biến động; ghi nhận phải gộp SHAP **có dấu** trong concept (context_engine.py đã đúng) |
| 2026-10-20 | M3 | Vòng 19: tinh chỉnh đồng thời Polyak + α hiệu chuẩn cho mô hình biến động (0,9284 → 0,9233); bảng chốt M2 so với cả B1 lẫn B0 |
| 2026-10-20 | M3 | Thêm `module-3/experiments/compare_papers.py`: tính naive + M2 trên đúng giai đoạn test của 10 bài báo tham khảo — mô hình của các bài kém naive 1,2–9,5 lần |
| 2026-10-20 | M3 | Vòng 20: thêm `module-3/experiments/compare_har.py` — benchmark HAR-RV; M2 biến động **ngang HAR** (p=0,30). So sánh với 14 bài uy tín: `docs/Report - KhanhDQ/sosanh-voi-paper-uy-tin.txt` |
| 2026-10-20 | M3 | Vòng 21: `fetch_risklab`, `fetch_bex` trong `data_io/download.py`; `experiments/literature_rv.py` (+ `_diagnose`) — RV 5 phút Risk Lab: M2 thua HAR ~6% do chuẩn hoá nhân quả; RLS online = HAR |
| 2026-10-20 | M3 | Vòng 22: `freeze_scaling_after` (core/prequential.py), `RLSLearner` (learners/online.py), `experiments/fix_scaling.py` — không cải thiện, giữ cấu hình. Vòng 23: `fetch_cboe_index`, `experiments/replicate_vrp.py` — VRP (Nguyen 2019) không tái lập |
| 2026-10-20 | M3 | Vòng 24: `experiments/m2_on_risklab.py` — kiến trúc M2 đầy đủ trên RV 5 phút: M2 + input RV ≈ RLS ≈ HAR + 3% (h=5); RLS thắng HAR ở h=1 |
| 2026-10-20 | M3 | Vòng 25: `experiments/vs_gupta_pierdzioch.py` — đối đầu bài dùng Risk Lab: RLS-32 thắng benchmark của bài ở h=5 (+15,5%); lợi thế chủ yếu do cửa sổ mở rộng vs trượt 250 ngày |
| 2026-10-23 | M3 | Thêm `docs/Report - KhanhDQ/danhgia-ML-DL-vang-tai-lieu.txt`: tài liệu về cách đánh giá mô hình ML/DL trong dự báo giá vàng (tổng quan, so sánh với random walk, phương pháp luận đánh giá dự báo), đối chiếu với 10 bài trong thư mục và với cách đánh giá của module-3 |
| 2026-10-23 | M3 | Vòng 28: `experiments/iv_confirm.py` (xác nhận trên bạc/VXSLV, dầu/OVX) → mô hình biến động chốt = HAR + GVZ học online (`learners/har_online.py`, RLS); bảng chốt 0,8978 vs B1, R² 15,0%. `config: tasks.volatility.chosen_model` |
| 2026-10-20 | M3 | Vòng 27: kiểm toán dữ liệu (CPI lag 15→45, bỏ 4 phiên không chốt giá, loại OHLC Yahoo); GVZ (CBOE) vào nhiệm vụ biến động — `add_gvz_columns`, `feature_names_for`, `tasks.volatility.features: vol_gvz`; M2 0,9233 → 0,9105. Thêm concept *Option-Implied Volatility (M3 daily)* vào `config/concepts.yaml`. Bản cũ: tag `truoc-vong-27` |
| 2026-10-20 | M3 | Vòng 26: `experiments/rls_return_daily.py` — RLS trên lợi suất ngày (dữ liệu ban đầu): ngang trung bình lịch sử (R²oos −0,23%) |
| 2026-10-23 | M3 | Vòng 29: `experiments/select_return_model.py` — chọn mô hình log return ngày trên 10 tài sản chưa dùng → M2 (DA gộp 51,07% vs B0 49,98%; MAE/RMSE kém B0 0,2–0,4%) |
| 2026-10-23 | M3 | Vòng 30: `data_io/drivers.py` (GLD, CFTC COT, EPU, EFFR — cột không thứ nguyên, lùi theo giờ công bố); 4 feature mới `gldf_level`, `cftcn_level`, `epu_log_ratio_30`, `effr_diff_20` (`DRIVER_FEATURES` trong `features/online_features.py`); `experiments/driver_features.py` (15 yếu tố + ablation: M2 kém B0, p=0,001) và `experiments/driver_timing.py`. Thêm concept *ETF & Positioning (M3 daily)*, *Policy (M3 daily)* vào `config/concepts.yaml`. Cấu hình không đổi |
| 2026-10-23 | M3 | Vòng 31: `experiments/rf_online_continual.py` — Adaptive Random Forest (ARF-Reg) làm learner online (RF-OL) và continual (RF-CL); `ContinualLearner` thêm tham số `candidate_builder` cho learner không có vector trọng số. Biến động: kém HAR+GVZ 2,8%; log return: kém B0/M2. Cấu hình chưa đổi |
| 2026-10-23 | M3 | Vòng 32: `experiments/selective_direction.py` — dự báo hướng có chọn lọc cho log return ngày (chỉ dự báo ngày tín hiệu mạnh); vàng 2018–2026 DA 60,3% trên 13,6% số ngày (p=0,013), không tổng quát sang 10 tài sản. `run_rf` nhận `frame` |
| 2026-10-23 | M3 | Thêm `docs/Report - KhanhDQ/chungminh-con-so-hop-ly.txt`: văn liệu uy tín đối chiếu từng con số của module-3 (R²oos log return, đúng hướng ngày, ngày tự tin cao, yếu tố hấp thụ trong ngày, R² và hướng biến động) |
| 2026-10-26 | M3 | Vòng 34: `module-3/experiments/module2_vs_current.py` — dựng lại bộ đặc trưng module-1 và chạy 6 mô hình module-2 với đúng tham số; cả 6 kém trung bình lịch sử và kém M2 của module-3 (2,3–21,7% MAE). Chẩn đoán: feature dạng mức, quá phức tạp, học nhiễu |
| 2026-10-26 | M3 | Vòng 35: `module-3/experiments/module2_folds.py` — mọi cấu hình module-3 chạy trên 22 feature module-1 (bộ tạo feature đọc cột có sẵn) và 6 mô hình module-2, đánh giá theo từng mốc chia của TimeSeriesSplit |
| 2026-11-03 | M3 | Thêm `module-3/feature.md`: chốt 8 feature của mô hình log return (công thức, nguồn, độ trễ, luồng sinh, thống kê, VIF, ablation, giới hạn) |
| 2026-11-09 | M3 | Thêm `module-3/final/`: pipeline dữ liệu 14 chuỗi miễn phí (Yahoo, Treasury, NY Fed EFFR, GPR, GLD holdings, CFTC), cập nhật hằng ngày; 21 feature log return, mapping trong `module-3/final/config/concepts.yaml` (10 concept); chốt dữ liệu đến phiên 06/11/2026 (`snapshot_2026-11-06`, SHA-256) và chốt 21 feature (L10). Ghi chép: `module-3/final/data/feature_shortlist.md` |
| 2026-11-09 | M3 | Gom toàn bộ code cũ của module-3 (vòng 1–38) vào `module-3/experiments/` để tham khảo; đường dẫn cũ `module-3/<x>` nay là `module-3/experiments/<x>` (các dòng changelog trước giữ nguyên đường dẫn lúc đó) |
| 2026-11-10 | M3 | Thêm `module-3/final/experiment_protocol.md`: đăng ký trước thử nghiệm 3 pipeline (offline / online / online + continual) × 4 model CapyMOA–sklearn (SGDRegressor-Huber, PassiveAggressive, ARF-Reg, SGBR), mỗi model một thuật toán từ pretrain đến online; test 2009–2026 (A) và 2024–2026 (B); MAE chính, DA/MSE/RMSE phụ |
| 2026-11-11 | M3 | Thêm `module-3/final/experiment/`: code thử nghiệm 3 pipeline × 4 model (data, models, continual, runner, metrics; calibrate_detectors, tune, run, evaluate), `config/experiment.yaml`, 26 test kiểm tra trước khi chạy (`final/tests/test_experiment.py`); ngưỡng drift chọn trên giả lập, siêu tham số tune trên 2003–2008 |
| 2026-11-12 | M3 | Thêm `module-3/final/experiment/variants.py` (+ `RegimeDrift` trong `continual.py`, cờ `regime_drift` của `runner.run`, 4 test): đối chiếu bổ sung sau kết quả — các biến thể của P3 trên thiết kế A, 4 model × 5 seed: P3-D8 (biết trước 8 chế độ D8, thay cho bộ phát hiện drift) và P3 không replay (k = 0); P1/P2 kiểm tra trùng hệt lượt chính; kết quả ở `module-3/final/results/variants/A/`, nhật ký mục 9–10 |
| 2026-11-12 | M3 | Thêm `module-3/final/experiment/tables.py` → `module-3/final/results/metrics_all_pipelines.md` (+ CSV): 4 thước đo × 4 model × 5 pipeline (P1, P2, P3, P3 không replay, P3-D8) × 5 thiết kế (A, B, S2012, S2016, S2020), kèm dự báo 0 và trung bình lịch sử; chạy thêm hai biến thể P3 trên B và các mốc chia (32 lượt); nhật ký mục 11 |
| 2026-11-12 | M3 | `module-3/final/results/metrics_all_pipelines.md`: thêm kết luận và bảng xếp hạng gộp 20 tổ hợp model × pipeline (+ `metrics_all_pipelines_ranking.csv`); chốt mô hình tốt nhất M-SGD, tổ hợp tốt nhất M-SGD + P2, demo dùng M-SGD + P3 (đề tài online + continual); nhật ký mục 12 |
| 2026-11-12 | M3 | Thêm `module-3/final/THEORY.md`: lý thuyết nền tảng của module-3 — bài toán, dữ liệu, 4 model (SGD-Huber, PA, ARF, SGBR), học online và trí nhớ mờ dần, concept drift, bộ phát hiện và giới hạn phát hiện drift, continual learning (replay, đo quên), thước đo, kiểm định (DM–Newey–West, Holm, McNemar, Pesaran–Timmermann, Clark–West, SPA), thiết kế thí nghiệm, thuật ngữ, tài liệu tham khảo |
| | | *(Thêm dòng mới khi có thay đổi)* |

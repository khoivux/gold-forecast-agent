# Gold AI Agent — Online Continual Learning + Explainable AI

> **Tên đề tài:** Ứng dụng Online Continual Learning và Explainable AI trong AI Agent dự đoán giá vàng.
>
> File này là **tài liệu định hướng (north star)** cho toàn bộ dự án. Mọi thay đổi code phải kiểm tra lại
> tính nhất quán với README này. Chi tiết mở rộng nằm trong [`docs/`](docs/).

---

## 0. TL;DR cho Claude (đọc trước khi code)

1. **Bài toán:** dự đoán *return* của giá vàng trong horizon `h` (mặc định 24h / 1 ngày), không dự đoán giá tuyệt đối.
2. **Ba trụ cột bắt buộc:** (a) offline models so sánh ≥3 mô hình → (b) online + continual learning có drift trigger → (c) XAI (SHAP → Context Engine → LLM diễn giải).
3. **Luật tối cao: KHÔNG data leakage.** Mọi feature tại thời điểm `t` chỉ được dùng thông tin đã *công bố* tại `t`. Xem §6 — vi phạm §6 là lỗi nghiêm trọng nhất của đề tài này.
4. **LLM không được sinh số.** LLM chỉ diễn giải JSON có sẵn từ model/SHAP/Context Engine thành văn bản. Không tự suy luận prediction, không tự thêm con số, không đưa ra lời khuyên đầu tư.
5. **Không mở rộng scope** ngoài §11 (Non-goals) nếu chưa hoàn thành MVP §10.
6. Trước khi viết một module mới: kiểm tra `docs/implementation_plan.md` xem thuộc member nào, và cập nhật checklist §9.

---

## 1. Mục tiêu

| # | Mục tiêu | Tiêu chí hoàn thành |
|---|----------|---------------------|
| G1 | Thu thập, xử lý, lưu trữ dữ liệu giá vàng lịch sử + các feature ảnh hưởng | Pipeline chạy tự động, dữ liệu có timestamp chuẩn UTC, lưu DB + parquet, có data quality report |
| G2 | Huấn luyện & so sánh ≥3 mô hình offline | Bảng so sánh MAE/RMSE/MAPE/Directional Accuracy trên walk-forward validation, có baseline naive |
| G3 | Online learning từ dữ liệu Agent thu thập thực tế | Model cập nhật incremental theo từng batch mới, đánh giá prequential (test-then-train) |
| G4 | Continual learning khi phát hiện drift | Drift detector hoạt động trên ≥3 loại drift (§5), có champion/candidate + replay để chống catastrophic forgetting, đo được backward transfer |
| G5 | XAI giải thích kết quả | SHAP values + Context Engine (6–8 market concepts) + Evidence, có đánh giá faithfulness/consistency |
| G6 | LLM/Agent diễn giải dễ hiểu | Agent trả lời bằng ngôn ngữ tự nhiên, mọi con số đều truy vết được về nguồn |
| G7 | Không data leakage | `tests/test_leakage.py` pass toàn bộ, có mục "leakage audit" trong báo cáo |

---

## 2. Kiến trúc hệ thống

```text
┌──────────────────────────────────────────────────────────────┐
│  L6  AI AGENT (LangGraph) + LLM            — narrative layer │
└───────────────────────────┬──────────────────────────────────┘
                            │ structured JSON only
┌───────────────────────────▼──────────────────────────────────┐
│  L5  EXPLANATION   SHAP → Context Engine → Evidence builder  │
└───────────────────────────┬──────────────────────────────────┘
┌───────────────────────────▼──────────────────────────────────┐
│  L4  CONTINUAL LEARNING   drift detect → retrain candidate   │
│      → validate → champion/challenger → model registry       │
└───────────────────────────┬──────────────────────────────────┘
┌───────────────────────────▼──────────────────────────────────┐
│  L3  PREDICTION   offline models (batch) + online models     │
└───────────────────────────┬──────────────────────────────────┘
┌───────────────────────────▼──────────────────────────────────┐
│  L2  FEATURE STORE   point-in-time, lag-aware, versioned     │
└───────────────────────────┬──────────────────────────────────┘
┌───────────────────────────▼──────────────────────────────────┐
│  L1  DATA AGENT   collectors + scheduler + validation + DB   │
└──────────────────────────────────────────────────────────────┘
```

Nguyên tắc: **mỗi layer chạy được độc lập**. Core prediction + XAI không phụ thuộc framework agent hay LLM.

---

## 3. Dữ liệu & Features

### 3.1. Target

```python
# horizon h (bars). Mặc định h = 1 day
y_t = log(P[t + h]) - log(P[t])        # log return, dùng cho regression
d_t = sign(y_t)                        # direction, dùng cho classification (phụ)
```

Mở rộng sau: `h ∈ {1h, 1d, 3d, 7d}` — mỗi horizon là một model riêng, **không** trộn horizon trong cùng target.

### 3.2. Nguồn dữ liệu

| Nhóm | Chuỗi | Nguồn | Tần suất | Publication lag |
|------|-------|-------|----------|-----------------|
| Gold | XAU/USD, GC=F | yfinance / API giá | 1h–1d | ~0 |
| USD | DXY, EUR/USD | yfinance (`DX-Y.NYB`) | 1d | ~0 |
| Rates | US10Y (`DGS10`), TIPS real yield (`DFII10`), breakeven (`T10YIE`) | FRED | 1d | 1 ngày |
| Risk | VIX, S&P 500 | yfinance | 1d | ~0 |
| Commodities | Oil (CL=F), Silver (SI=F) | yfinance | 1d | ~0 |
| Macro | CPI, unemployment, Fed funds rate | FRED | 1m | **2–6 tuần** |
| News | sentiment score, event category, geopolitical risk | GDELT / NewsAPI | 1d | ~0 |

> ⚠️ Cột **Publication lag** là bắt buộc phải khai báo trong config của mỗi source và phải được áp dụng khi build feature (§6.2).

### 3.3. Nhóm feature

- **Gold:** return, rolling return, realized volatility, RSI, MACD, MA, momentum.
- **USD:** DXY level/return/vol/momentum.
- **Rates:** nominal yield, real yield, yield change, curve slope.
- **Risk:** VIX level & change, equity return, equity drawdown.
- **Commodities:** oil & silver return, gold/silver ratio.
- **Macro:** CPI YoY, unemployment, Fed rate, Fed expectation.
- **News:** sentiment (mean/std theo ngày), event category, geopolitical risk score.

Tất cả feature phải khai báo trong một registry (`features/registry.py`) với: tên, nguồn, công thức, window, lag, concept mapping (§7.2).

---

## 4. Mô hình offline (G2)

So sánh **3 model chính + 1 naive baseline** (naive là bắt buộc — trong tài chính rất nhiều model không thắng được random walk):

| Model | Vai trò | Ghi chú |
|-------|---------|---------|
| `Naive / RandomWalk` | Reference | dự đoán return = 0 (hoặc = return kỳ trước) |
| `Ridge Regression` | Linear baseline | dễ giải thích, kiểm tra tín hiệu tuyến tính |
| `RandomForestRegressor` | Tree baseline | bagging, ít overfit hơn boosting |
| `LightGBM` (hoặc XGBoost) | Model chính | tương thích `shap.TreeExplainer` |

Quy tắc:
- Tất cả model phải implement cùng interface (`fit`, `predict`, `save`, `load`) trong `models/base.py`.
- Mọi run đều log vào MLflow: params, metrics, feature list, data window, git commit.
- Chọn champion theo **walk-forward validation**, không theo một lần split duy nhất.
- Không đầu tư thời gian vào LSTM/Transformer (§11).

---

## 5. Online & Continual Learning (G3, G4)

### 5.1. Thư viện

- **Ưu tiên: CapyMOA** — cho online regressor (Adaptive Random Forest regressor, SGD/streaming regressor, SOKNL) và drift detector (ADWIN, PageHinkley, CUSUM, HDDM).
- **Dự phòng / bổ sung:** `River` (`HoeffdingTreeRegressor`, `ARFRegressor`, `SNARIMAX`) khi CapyMOA thiếu API cần thiết.
- **Dataset-level drift report:** `Evidently`.
- **Versioning:** `MLflow Model Registry`.

Nếu tích hợp CapyMOA vào pipeline chính quá tốn thời gian → fallback là **rolling-window retraining có sample weighting**, và giữ CapyMOA ở nhánh thí nghiệm. Fallback này vẫn đáp ứng MVP.

### 5.2. Ba loại drift phải phát hiện

| Loại | Tín hiệu theo dõi | Detector |
|------|-------------------|----------|
| **D1 — Data/feature drift** | phân phối từng feature (DXY, VIX, yield…) | ADWIN/KSWIN per-feature, Evidently report |
| **D2 — Concept drift (error)** | chuỗi lỗi prediction (absolute error), directional accuracy | ADWIN / PageHinkley trên error stream |
| **D3 — Correlation/relationship drift** | rolling correlation & beta giữa gold return và từng feature | CUSUM trên chuỗi rolling-corr; cảnh báo khi đổi dấu hoặc thay đổi vượt ngưỡng |

Ngoài ra theo dõi **D4 — Explanation drift** (§7.4): phân phối đóng góp theo concept thay đổi theo thời gian (JS divergence giữa 2 cửa sổ).

### 5.3. Vòng continual learning

```text
new labeled data (chỉ khi label đã đáo hạn sau h bars)
      ↓
prequential evaluate (test-then-train)
      ↓
drift? ── No ──→ giữ Champion, chỉ online-update nhẹ
      │
     Yes
      ↓
train Candidate = recent window  ∪  replay buffer (regime cũ)
      ↓
validate trên: (a) dữ liệu mới nhất, (b) holdout của các regime cũ
      ↓
Candidate thắng Champion trên (a) VÀ không tụt quá ngưỡng epsilon trên (b)?
      ├── No  → giữ Champion, log lại sự kiện
      └── Yes → promote, ghi version mới vào MLflow Registry
```

### 5.4. Chống catastrophic forgetting

- **Replay buffer:** reservoir sampling giữ mẫu đại diện của các regime cũ (bull/bear/crisis/sideways), luôn trộn vào tập train của candidate.
- **Sample weighting:** trọng số giảm dần theo thời gian nhưng có **floor lớn hơn 0** cho dữ liệu cũ.
- **Ensemble:** ARF/SRP giữ nhiều cây với tuổi khác nhau thay vì reset toàn bộ model.
- **Regime regression test:** mỗi candidate phải được đánh giá lại trên các giai đoạn lịch sử cố định. Không pass → không promote.
- **Metrics bắt buộc:** prequential RMSE, directional accuracy, **backward transfer** (hiệu năng trên regime cũ sau khi update), **forgetting measure**, **recovery time** sau drift.

> Báo cáo phải trung thực: nếu continual learning **không** cải thiện hoặc gây instability, phải nêu rõ (§8).

---

## 6. Chống Data Leakage (G7 — quan trọng nhất)

> Đây là bài toán dự đoán. Một pipeline rò rỉ thông tin tương lai sẽ cho metric rất đẹp nhưng vô giá trị.
> Mọi thay đổi liên quan tới data/feature/eval phải trả lời được checklist dưới đây.

### 6.1. Nguyên tắc nền

**Tại thời điểm dự đoán `t`, model chỉ được thấy thông tin đã tồn tại và đã được công bố tại `t`.**

### 6.2. Quy tắc cụ thể

| # | Quy tắc | Cách thực thi |
|---|---------|---------------|
| L1 | Không shuffle, không random split | dùng `TimeSeriesSplit` / walk-forward expanding window |
| L2 | **Purge + embargo:** giữa train và test phải có khoảng trống ít nhất `h` bars vì target chồng lấn | implement trong `evaluation/splitters.py` |
| L3 | Rolling feature chỉ dùng quá khứ | `rolling(...)` không `center=True`; luôn `.shift(1)` trước khi ghép vào X |
| L4 | Preprocessing fit **chỉ trên train fold** | bọc scaler/imputer/selector trong `sklearn.Pipeline`, fit trong từng fold |
| L5 | Macro dùng **point-in-time** (release date), không dùng reference period | khai báo `publication_lag` cho mỗi source; ưu tiên FRED ALFRED vintages cho CPI |
| L6 | `ffill` chỉ được forward theo thời gian, tuyệt đối không `bfill` / interpolate hai chiều | kiểm tra trong `tests/test_leakage.py` |
| L7 | Căn timestamp theo múi giờ & giờ đóng cửa từng thị trường, quy về UTC | mọi bảng có cột `ts_utc` (thời điểm quan sát) và `ts_available_utc` (thời điểm biết được) |
| L8 | Không tạo feature từ target hoặc từ dữ liệu tương lai (ví dụ realized vol của cửa sổ tương lai) | review feature registry |
| L9 | Online learning: **test-then-train**, và chỉ train sau khi label đáo hạn tại `t + h` | `online_learning/prequential.py` quản lý label delay queue |
| L10 | Tuning hyperparameter không được dùng test set cuối | nested/rolling validation; test cuối chỉ chạy một lần |
| L11 | Không dùng dữ liệu đã điều chỉnh hồi tố (revised macro series) như thể có sẵn real-time | ghi rõ trong data dictionary nếu không lấy được vintage |
| L12 | Normalize theo statistics của toàn bộ dataset là leakage | dùng rolling/expanding statistics |

### 6.3. Bài test bắt buộc

`tests/test_leakage.py` phải có ít nhất:
- **Shift test:** dịch toàn bộ target lùi 1 bar → metric phải xấu đi đáng kể. Nếu không đổi → nghi ngờ leakage.
- **Future-null test:** set toàn bộ dữ liệu sau `t` thành NaN → pipeline vẫn tạo được feature tại `t` không lỗi.
- **Split integrity test:** `max(train.ts) + h <= min(test.ts)`.
- **Fit-scope test:** assert preprocessing không được fit trên index của test.
- **Perfect-score guard:** nếu directional accuracy vượt 0.65 hoặc R² vượt 0.3 trên test → fail build kèm cảnh báo điều tra leakage (ngưỡng "quá tốt để là thật" cho gold daily return).

---

## 7. Explainable AI (G5, G6)

### 7.1. Luồng

```text
X(t) ──► Model ──► ŷ(t)
  │                 │
  └──► SHAP ──► feature attributions
                    │
                    ▼
            Context Engine (gộp feature → concept)
                    │
                    ▼
            Evidence builder (số liệu thật minh chứng)
                    │
                    ▼
            explanation.json  ──►  LLM  ──►  văn bản tiếng Việt
```

### 7.2. Context Engine

Gộp SHAP values theo **6–8 market concepts** (mỗi feature map tới đúng 1 concept trong registry):

`USD Weakness`, `Real Yield Pressure`, `Safe-Haven Demand`, `Inflation Pressure`, `Monetary Policy`, `Market Momentum`, `Risk Sentiment`, `Central Bank Demand`.

- Đóng góp của concept = tổng SHAP của các feature thuộc concept đó (giữ cả dấu và độ lớn).
- Version 1: mapping + weighted scoring rule-based. Version 2 (optional): học trọng số từ dữ liệu.
- Với model online (CapyMOA) nếu không có TreeExplainer: dùng `KernelExplainer` trên sample nhỏ, hoặc surrogate tree fit theo cửa sổ gần nhất — **phải ghi rõ đây là giải thích xấp xỉ**.

### 7.3. Hợp đồng dữ liệu cho LLM

`explanation.json` (schema trong `xai/schema.py`) chứa: prediction, khoảng tin cậy, top concepts + contribution, top features + SHAP, evidence (giá trị thật + thay đổi), drift status, model version, disclaimer. **LLM chỉ được diễn giải các trường này.**

Guardrails cho prompt:
- Không tạo con số mới, không ngoại suy.
- Không dùng từ ngữ nhân quả khi chỉ có tương quan → diễn đạt là "model dựa nhiều nhất vào…".
- Luôn kèm uncertainty và cảnh báo "không phải lời khuyên đầu tư".

### 7.4. Đánh giá XAI

- **Faithfulness:** ablate nhóm feature của 1 concept → prediction phải đổi theo hướng tương ứng.
- **Consistency:** input gần giống nhau → explanation ổn định.
- **Concept correctness:** kiểm tra feature có thật sự phản ánh concept được gán.
- **Explanation drift:** theo dõi bảng contribution theo tuần/tháng (đây là experiment chính của đề tài).
- **Human evaluation:** so sánh explanation feature-level vs context-level trên 4 tiêu chí (dễ hiểu / hợp lý / đủ evidence / giúp hiểu prediction).

---

## 8. Đánh giá & Báo cáo

| Nhóm | Metrics |
|------|---------|
| Prediction | MAE, RMSE, MAPE, Directional Accuracy, so với naive baseline |
| Online/Continual | Prequential RMSE & DirAcc, backward transfer, forgetting, recovery time, Static vs Continual theo từng period |
| Drift | số lần phát hiện, độ trễ phát hiện, false alarm |
| XAI | faithfulness, consistency, concept correctness, human eval score |
| Explanation drift | bảng contribution theo thời gian + JS divergence |

Bắt buộc báo cáo cả **kết quả âm** (khi continual learning không giúp, khi model không thắng naive).

---

## 9. Lộ trình & Checklist

**Phase 1 — Data foundation**
- [ ] Config nguồn dữ liệu + `publication_lag`
- [ ] Collectors + scheduler (Data Agent)
- [ ] Storage (SQLite/PostgreSQL + parquet), schema có `ts_utc` / `ts_available_utc`
- [ ] Data quality & coverage report

**Phase 2 — Features & leakage guard**
- [ ] Feature registry + concept mapping
- [ ] Point-in-time feature builder
- [ ] `evaluation/splitters.py` (walk-forward + purge + embargo)
- [ ] `tests/test_leakage.py` pass

**Phase 3 — Offline models**
- [ ] Naive + Ridge + RandomForest + LightGBM qua cùng interface
- [ ] Walk-forward evaluation + MLflow logging
- [ ] Bảng so sánh 4 model → chọn champion

**Phase 4 — XAI**
- [ ] SHAP explainer
- [ ] Context Engine + Evidence builder
- [ ] `explanation.json` schema + LLM explainer + guardrails
- [ ] Faithfulness / consistency tests

**Phase 5 — Online & Continual learning**
- [ ] Prequential loop với label delay (CapyMOA)
- [ ] D1/D2/D3 detectors + Evidently report
- [ ] Replay buffer + candidate training + champion/challenger
- [ ] Model registry + promotion policy
- [ ] Static vs Continual experiment

**Phase 6 — Agent & App**
- [ ] LangGraph agent + tools (predict / explain / data / drift status)
- [ ] FastAPI endpoints
- [ ] Streamlit dashboard (prediction, SHAP, context, drift, explanation drift)

**Phase 7 — Evaluation & viết báo cáo**
- [ ] Toàn bộ experiment §8
- [ ] Leakage audit
- [ ] Human evaluation XAI
- [ ] Báo cáo + demo

Timeline 8 tuần và phân công 3 thành viên: xem [`docs/implementation_plan.md`](docs/implementation_plan.md).

---

## 10. MVP bắt buộc

Nếu chậm tiến độ, ưu tiên đúng thứ tự này:

```text
1. Data pipeline không leakage
2. 3 offline models + so sánh
3. SHAP
4. Context Engine + Evidence
5. Drift detection + retraining trigger + model versioning
6. LLM explanation
7. Agent + dashboard
```

Continual learning ở mức "detect drift → retrain candidate → validate → register" là **đã đạt MVP**. Online learning hoàn toàn tự động là bonus.

---

## 11. Non-goals (không làm)

LSTM/Transformer, Reinforcement Learning, fine-tune LLM, multi-agent phức tạp, knowledge graph lớn, Concept Bottleneck Model đầy đủ, high-frequency trading, automated trading, hệ thống NLP tin tức phức tạp.

**Hệ thống này là công cụ nghiên cứu/học thuật, không phải công cụ tư vấn đầu tư.**

---

## 12. Cấu trúc repository

```text
DATN/
├── data/                 # raw / processed / external (không commit dữ liệu lớn)
├── data_agent/           # collector.py, scheduler.py, sources/, config.py, quality.py
├── features/             # registry.py, builder.py, gold_features.py, macro_features.py, sentiment_features.py
├── models/               # base.py, naive.py, ridge.py, random_forest.py, lightgbm_model.py, train.py, predict.py
├── evaluation/           # splitters.py, metrics.py, walk_forward.py, reports.py
├── xai/                  # shap_explainer.py, context_engine.py, concept_mapper.py,
│                         # evidence.py, schema.py, llm_explanation.py
├── online_learning/      # capymoa_models.py, prequential.py, river_models.py (fallback)
├── continual_learning/   # drift.py, correlation_drift.py, replay.py, retraining.py,
│                         # evaluator.py, model_registry.py
├── agent/                # graph.py, tools.py, prompts.py
├── api/                  # main.py (FastAPI)
├── frontend/             # app.py (Streamlit)
├── experiments/          # script cho từng experiment trong §8
├── notebooks/            # chỉ để explore, không nằm trong đường chạy production
├── tests/                # test_leakage.py, test_features.py, test_drift.py, ...
├── configs/              # YAML: sources, features, horizons, model params, thresholds
├── docs/
└── requirements.txt
```

---

## 13. Tech stack

`Python 3.11` · `pandas` · `numpy` · `scikit-learn` · `LightGBM`/`XGBoost` · `SHAP` · **`CapyMOA`** (fallback `River`) · `Evidently` · `MLflow` · `LangGraph` · OpenAI API hoặc LLM tương đương · `FastAPI` + `Pydantic` · `Streamlit` · `PostgreSQL`/`SQLite` · `pytest`.

---

## 14. Quy ước làm việc

- **Config-driven:** ngưỡng, horizon, window, danh sách feature nằm trong `configs/*.yaml`, không hardcode.
- **Reproducible:** fix seed, log git commit + data window vào MLflow cho mọi run.
- **Code tiếng Anh, tài liệu tiếng Việt.**
- Notebook không phải nguồn sự thật — logic phải nằm trong module có test.
- Mỗi module mới đi kèm test tối thiểu; module chạm vào data/feature/eval bắt buộc có leakage test.
- Trước khi thêm dependency mới: kiểm tra đã có thư viện trong §13 làm được việc đó chưa.

---

## 15. Tài liệu liên quan

- [`docs/project_proposal_summary.md`](docs/project_proposal_summary.md) — đề cương tổng quan
- [`docs/final_document.md`](docs/final_document.md) — tài liệu chi tiết đầy đủ
- [`docs/architecture/system_architecture_and_data_flow.md`](docs/architecture/system_architecture_and_data_flow.md) — kiến trúc chi tiết, data flow & data contracts
- [`docs/implementation_plan.md`](docs/implementation_plan.md) — phân công & timeline 8 tuần
- [`docs/m1_m2_collaboration_spec.md`](docs/m1_m2_collaboration_spec.md) — chi tiết phân công & hợp đồng giao tiếp liên module (M1, M2 và M3)
- [`docs/module1_specification.md`](docs/module1_specification.md) — cẩm nang kiến trúc & hướng dẫn triển khai chi tiết Module 1 (Data & AI Agent)
- [`docs/module1_8week_plan.md`](docs/module1_8week_plan.md) — kế hoạch hành động chi tiết 8 tuần cho Member 1 (nguồn lấy, checklist, mocking)
- [`docs/project_estimation.md`](docs/project_estimation.md) — ước tính khối lượng & chi phí

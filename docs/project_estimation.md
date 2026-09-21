# 📊 DỰ ÁN AI AGENT DỰ ĐOÁN GIÁ VÀNG — ƯỚC TÍNH TỔNG QUAN

---

## 1. Thống kê tài liệu tổng hợp

| Metric | Giá trị |
|---|---|
| Tổng ký tự | ~33,871 |
| Tổng từ | ~4,251 |
| Tổng dòng | ~1,562 |
| Ước tính token (GPT-4/Claude) | **~6,000–7,500 tokens** |
| Số section chính | 24 |

> [!NOTE]
> Token được ước tính theo tỉ lệ trung bình: ~1 token/0.75 từ tiếng Anh; tiếng Việt có Unicode multi-byte nên tỉ lệ ~1 token/0.6–0.7 từ. Tài liệu này pha trộn Việt–Anh nên lấy khoảng giữa.

---

## 2. Ước tính Token sử dụng cho dự án (LLM/OpenAI API)

### 2.1. Trong quá trình phát triển (8 tuần)

| Thành phần | Mô tả | Token/lần gọi | Số lần gọi ước tính | Tổng token |
|---|---|---|---|---|
| Agent prompt + context | System prompt + explanation object + user query | ~2,000–3,000 | ~500 lần test | ~1,000,000–1,500,000 |
| SHAP → LLM explanation | JSON explanation object → natural language | ~1,500–2,500 | ~300 lần | ~450,000–750,000 |
| RAG / News retrieval | Embedding + retrieval + generation | ~1,000–2,000 | ~200 lần | ~200,000–400,000 |
| Debug / iteration | Prompt engineering, debugging agent | ~1,000–2,000 | ~200 lần | ~200,000–400,000 |
| **Tổng phát triển** | | | | **~1.9M–3.0M tokens** |

### 2.2. Trong production/demo

| Thành phần | Token/request | Request/ngày | Token/ngày |
|---|---|---|---|
| Full agent pipeline (1 câu hỏi) | ~3,000–5,000 | 20–50 | ~60,000–250,000 |

### 2.3. Chi phí ước tính (OpenAI GPT-4o)

| Giai đoạn | Token | Chi phí ước tính (USD) |
|---|---|---|
| Phát triển (8 tuần) | ~2M–3M tokens | **$5–15** |
| Demo/evaluation (1 tuần) | ~500K–1M tokens | **$2–5** |
| **Tổng** | | **~$7–20** |

> [!TIP]
> Nếu dùng GPT-4o-mini hoặc model open-source local, chi phí có thể giảm 5–10 lần. Project này không yêu cầu LLM quá mạnh vì LLM chỉ synthesize text từ structured data.

---

## 3. Khối lượng công việc — Breakdown theo thành viên

### 3.1. Member 1 — Data + Prediction

| Task | Độ khó | Thời gian ước tính |
|---|---|---|
| Nghiên cứu data sources (Gold, DXY, VIX, Yield, Oil...) | Trung bình | 3–4 ngày |
| Xây data pipeline + cleaning | Trung bình | 5–7 ngày |
| Feature engineering (~25–35 features) | Cao | 5–7 ngày |
| Baseline models (Linear Reg, Random Forest) | Thấp | 2–3 ngày |
| XGBoost/LightGBM training + tuning | Trung bình | 4–5 ngày |
| Backtesting + evaluation | Trung bình | 3–4 ngày |
| Prediction API (FastAPI) | Thấp | 2–3 ngày |
| Iteration / bug fix | — | 5–7 ngày |
| **Tổng** | | **~29–40 ngày làm việc** |

### 3.2. Member 2 — XAI + Continual Learning

| Task | Độ khó | Thời gian ước tính |
|---|---|---|
| Nghiên cứu SHAP + Concept-based XAI | Cao | 5–7 ngày |
| Tích hợp SHAP (TreeExplainer) | Trung bình | 3–4 ngày |
| Thiết kế Context Engine + concept mapping | Cao | 5–7 ngày |
| Xây Explanation Object pipeline | Trung bình | 3–4 ngày |
| Drift detection (Evidently) | Trung bình | 3–5 ngày |
| Continual learning pipeline | Cao | 5–7 ngày |
| Model versioning (MLflow) | Trung bình | 2–3 ngày |
| Explanation drift monitoring | Trung bình | 3–4 ngày |
| Evaluation (consistency, faithfulness) | Trung bình | 3–4 ngày |
| Iteration / bug fix | — | 5–7 ngày |
| **Tổng** | | **~37–52 ngày làm việc** |

> [!WARNING]
> Member 2 có khối lượng lớn nhất vì phụ trách phần **nghiên cứu chính** (Context XAI + Continual Learning). Nếu tiến độ chậm, nên ưu tiên Context Engine trước, Continual Learning sau.

### 3.3. Member 3 — AI Agent + Application

| Task | Độ khó | Thời gian ước tính |
|---|---|---|
| Nghiên cứu LangGraph / agent framework | Trung bình | 3–4 ngày |
| Agent skeleton + tool definition | Trung bình | 3–4 ngày |
| LLM integration (prompt engineering) | Trung bình | 4–5 ngày |
| RAG / news retrieval pipeline | Trung bình–Cao | 4–6 ngày |
| API integration (prediction + XAI) | Trung bình | 3–4 ngày |
| Frontend (Streamlit) | Trung bình | 5–7 ngày |
| Visualization (charts, context display) | Trung bình | 3–4 ngày |
| End-to-end testing | Trung bình | 3–4 ngày |
| Iteration / bug fix | — | 5–7 ngày |
| **Tổng** | | **~33–45 ngày làm việc** |

---

## 4. Tổng thời gian dự án

### 4.1. Tổng quan

| Metric | Giá trị |
|---|---|
| Thời gian tổng | **8 tuần (56 ngày)** |
| Ngày làm việc thực tế (5 ngày/tuần) | **40 ngày** |
| Nếu làm 6 ngày/tuần | **48 ngày** |
| Số người | **3** |
| Tổng man-days | **120–144 man-days** |

### 4.2. So sánh man-days cần vs có

| Thành viên | Man-days cần (ước tính) | Man-days có (8 tuần × 5 ngày) | Đánh giá |
|---|---|---|---|
| Member 1 | 29–40 | 40 | ✅ Đủ nếu quản lý tốt |
| Member 2 | 37–52 | 40 | ⚠️ **Rủi ro cao**, có thể thiếu 12 ngày |
| Member 3 | 33–45 | 40 | ✅ Vừa đủ |
| **Tổng** | **99–137** | **120** | ⚠️ Cần scope control chặt |

> [!IMPORTANT]
> Member 2 là **critical path** của project. Nếu Context Engine hoặc Continual Learning bị delay, toàn bộ hệ thống sẽ bị ảnh hưởng. Nên có plan B: Member 1 và 3 hỗ trợ drift detection nếu cần.

### 4.3. Buffer & Risk

| Rủi ro | Xác suất | Tác động | Giải pháp |
|---|---|---|---|
| Data quality kém / thiếu nguồn | Trung bình | Cao | Có backup data sources, dùng yfinance + FRED |
| Context Engine phức tạp hơn dự kiến | Cao | Cao | Bắt đầu bằng rule-based, upgrade sau |
| River integration khó | Trung bình | Thấp | Dùng rolling-window retraining thay thế |
| LLM hallucination trong agent | Thấp | Trung bình | Structured explanation object giảm thiểu |
| Tích hợp cuối (Week 7) gặp conflict | Cao | Cao | API contract rõ từ Week 1 |

---

## 5. Số lượng file code ước tính

| Module | Số file | Dòng code ước tính |
|---|---|---|
| `data/` | 3–5 | 300–500 |
| `features/` | 3–4 | 400–600 |
| `models/` | 4–5 | 500–800 |
| `xai/` | 5–6 | 600–1,000 |
| `continual_learning/` | 4–5 | 400–700 |
| `agent/` | 4–5 | 500–800 |
| `api/` | 1–2 | 200–400 |
| `frontend/` | 1–3 | 300–600 |
| `tests/` | 5–10 | 300–500 |
| `notebooks/` | 3–5 | 500–1,000 |
| **Tổng** | **~33–50 files** | **~4,000–6,800 dòng** |

---

## 6. Tóm tắt

```text
┌─────────────────────────────────────────────────┐
│              DỰ ÁN AI AGENT VÀNG                │
├─────────────────────────────────────────────────┤
│  Thời gian:        8 tuần (2 tháng)             │
│  Nhóm:             3 người                      │
│  Tổng man-days:    120–144                      │
│  Tổng code:        ~4,000–6,800 dòng            │
│  Tổng files:       ~33–50 files                 │
│  LLM tokens:       ~2M–3M (phát triển)          │
│  Chi phí LLM:      ~$7–20 (GPT-4o)             │
│  Critical path:    Member 2 (XAI + CL)          │
│  MVP:              Gold pred + SHAP + Context   │
│                    + Agent + Drift detect        │
│  Rủi ro chính:     Scope creep, integration     │
└─────────────────────────────────────────────────┘
```

> [!CAUTION]
> **Khuyến nghị:** Nhóm nên chốt API contract giữa 3 module (Prediction API, XAI/Explanation API, Agent) ngay từ Week 1 để tránh xung đột khi tích hợp ở Week 7. Nếu đến Week 6 mà chưa xong Context Engine, hãy chuyển sang **MVP mode** (Section 22 trong tài liệu chính).

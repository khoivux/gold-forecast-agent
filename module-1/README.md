# 🌟 TỔNG QUAN MODULE 1: DATA PIPELINE & AI AGENT PLATFORM
> **Đồ án Tốt nghiệp:** Hệ thống Dự báo Biến động Giá Vàng Ứng dụng Continual Learning và Context-Level XAI  
> **Người thực hiện:** Member 1 — Kỹ sư Dữ liệu & Nền tảng Điều phối AI (Data & Agent Platform Engineer)  
> **Mục tiêu:** Xây dựng hạ tầng dữ liệu tài chính đa nguồn sạch, tạo Feature Store không rò rỉ, thiết lập Evidence Store cho XAI và vận hành bộ não LangGraph AI Agent tương tác với người dùng.

---

## 1. VAI TRÒ & PHẠM VI TRÁCH NHIỆM

```mermaid
flowchart LR
    subgraph INGESTION["1. Thu Thập Dữ Liệu"]
        YF["Yahoo Finance<br/>(GC=F, DXY, VIX, Oil)"]
        FRED["FRED API<br/>(US10Y, Real Yield, CPI)"]
        GPR["GPR Index (Fed)<br/>& GDELT Project"]
    end

    subgraph PROCESSING["2. Xử Lý & Lưu Trữ"]
        RAW[(SQLite Raw)]
        CLEAN["Cleaner & Imputation<br/>(ffill max 3, NO bfill)"]
        FS[(Feature Store<br/>Parquet)]
        EVID[(Evidence Store<br/>SQLite)]
        KG[(Knowledge Graph<br/>kg_nodes & kg_edges)]
    end

    subgraph SERVING["3. Phục Vụ & Điều Phối"]
        M2_OUT["Bàn giao M2:<br/>39 Features Parquet + manifest"]
        M3_OUT["Bàn giao M3:<br/>Nhãn đáo hạn 24h"]
        AGENT["LangGraph Agent<br/>(8 Tools + KG Reasoning)"]
        UI["FastAPI Gateway<br/>+ Streamlit Dashboard"]
    end

    INGESTION --> RAW --> CLEAN
    CLEAN --> FS --> M2_OUT
    CLEAN --> EVID --> KG
    FS --> M3_OUT
    KG --> AGENT
    EVID --> AGENT
    M2_OUT -.-> AGENT
    M3_OUT -.-> AGENT
    AGENT --> UI
```

Module 1 đóng vai trò **"xương sống hạ tầng và bộ mặt giao tiếp"** của toàn bộ hệ thống qua 3 trụ cột:
1. **Hạ tầng Dữ liệu (Data Engineering):** Thu thập đa nguồn, đồng bộ múi giờ, xử lý mất dữ liệu chuẩn xác, đảm bảo 100% **Zero Data Leakage**.
2. **Feature Store, Evidence Store & Knowledge Graph:** Xuất bản ma trận đặc trưng chuẩn hóa dạng cột (`.parquet`) cho Member 2, quản lý kho lưu trữ bài báo thực tế (`.sqlite`), và xây dựng **Đồ thị Tri thức (Knowledge Graph)** liên kết đa tầng `Ngày ➔ Sự kiện ➔ Thực thể ➔ Concept ➔ Target Return` phục vụ suy luận nhân quả XAI.
3. **Agent Orchestration & Frontend:** Điều phối hội thoại thông minh bằng LangGraph kết hợp truy vấn đồ thị tri thức, kết nối các service của M1, M2, M3 và hiển thị trực quan trên Web Streamlit.

---

## 2. NGUỒN DỮ LIỆU & PHƯƠNG ÁN XỬ LÝ TINH GỌN

| Nhóm dữ liệu | Nguồn | Đặc trưng trích xuất chính | Phương án xử lý (Tinh gọn, 0 đồng) |
| :--- | :--- | :--- | :--- |
| **Giá Thị Trường** | `yfinance` | Nến Vàng, DXY, VIX, WTI Oil, S&P 500, Silver | Batch download, lag $t-1$ với thị trường chứng khoán |
| **Kinh Tế Vĩ Mô** | `fredapi` | Lợi suất US10Y, TIPS Real Yield, Fed Funds, CPI Vintage | Căn chỉnh ngày công bố thực tế (Publication Lag), `ffill(limit=3)` |
| **Rủi Ro Địa Chính Trị** | **GPR Index** (Caldara & Iacoviello - Fed) | `geopolitical_risk_score` $[0.0, 1.0]$ | Tải file Excel học thuật chuẩn mực, Min-Max scale, 0 tốn GPU |
| **Xung Đột Siêu Cường** | Tin tức báo chí | `russia_us_conflict_intensity` $[0.0, 1.0]$ | Quét từ khóa trọng số (Lexicon Rule-based) siêu nhanh |
| **Sắc Thái Tin Tức** | **GDELT Project** | `news_sentiment_mean` $[-1.0, 1.0]$ | API miễn phí không cần key, trích xuất điểm Average Tone |
| **Bằng Chứng XAI** | Báo chí tài chính | Bảng SQLite `news_evidence` | Lưu `headline`, `url`, `source` để cung cấp cho hàm `get_top_news()` |

### ⏰ 2.1. Quy Luật 3 Phiên Giao Dịch & Mốc Chốt Cuối Phiên Mỹ (Gold Anchor)

Thị trường tài chính thế giới luân chuyển liên tục qua **3 phiên lớn**:
* **Phiên Á (Tokyo/Sydney):** `06:00 – 14:00 VN` — Khối lượng ổn định, thị trường tích lũy.
* **Phiên Âu (London):** `14:00 – 22:30 VN` — Thủ phủ giao dịch vàng vật chất (LBMA).
* **Phiên Mỹ (New York):** `19:30 – 04:00 sáng VN` — Trung tâm vàng phái sinh (COMEX) & biến động vĩ mô mạnh nhất.

> 🎯 **Tại sao chọn Cuối phiên Mỹ (17:30 EST / 04:30 sáng VN) làm mốc nạp tự động?**
> 1. **Ranh giới tự nhiên của ngày (End-of-Day):** 17:00 EST là thời điểm thị trường toàn cầu khép lại chu kỳ 24h trước khi phiên Á mở cửa ngày mới.
> 2. **Đồng bộ hóa đa tài sản (Multi-asset Alignment):** Toàn bộ các biến số vĩ mô cốt lõi (Lợi suất US10Y, DXY, S&P 500, VIX) **chỉ có giá đóng cửa chính thức vào cuối phiên Mỹ**.
> 3. **Tương thích mở rộng:** Scheduler chạy theo Cron `30 17 * * 1-5` (giờ NY), đồng thời hỗ trợ mở rộng sang chế độ đa phiên (Multi-session) nếu cần dự báo ngắn hạn trong ngày.

---

## 3. CÁC ĐẦU RA BÀN GIAO (DELIVERABLES)

### 📌 3.1. Bàn giao cho Member 2 (ML Modeling & Context XAI)
1. **Feature Store (`data/processed/features_point_in_time.parquet`):**
   * Ma trận **39 đặc trưng** Point-in-time (35 feature số + 4 feature lịch sự kiện FOMC/CPI/NFP) theo ~11 concept kinh tế, kèm `features_manifest.json` (hash, git sha, quality) và bản phiên bản hoá `data/processed/versions/`. Feature tin tức là tuỳ chọn (`USE_NEWS_FEATURES`). Xuất theo quy ước M2 bằng `python -m scripts.export_for_m2`.
   * Chặn hoàn toàn rò rỉ tương lai (`pytest tests/test_leakage.py` đạt 100% pass).
2. **Grounded Text Evidence (Evidence Store):**
   * Hàm `get_top_news(date, topic="geopolitics", limit=3)`: Cung cấp tiêu đề bài báo thực tế để M2 đưa vào trường `"evidence"` trong `Explanation Object`.

### 📌 3.2. Bàn giao cho Member 3 (Continual Learning & Drift Monitoring)
* **API Đẩy Nhãn Đáo Hạn:** Khi nến $t+24\text{h}$ xuất hiện, worker nền tự động tính lợi suất thực tế $y_t$ và gọi `POST /api/v1/continual/labels` sang M3 phục vụ đánh giá tiền suy luận (Prequential Evaluation).

### 📌 3.3. Bàn giao cho Người Dùng Cuối (User & Hội Đồng Đồ Án)
* **LangGraph AI Agent (8 Tools, đa intent, tổng hợp bằng LLM tuỳ chọn có guardrail số liệu):**
  1. `get_latest_market_data()`: Giá vàng, DXY, VIX, US10Y hiện hành.
  2. `get_top_news()`: Trích dẫn bài báo thực tế làm bằng chứng giải thích.
  3. `get_gold_prediction()`: Dự đoán xu hướng giá $24\text{h}$ từ M2.
  4. `get_xai_explanation()`: Phân tích đóng góp SHAP & Market Concepts từ M2.
  5. `check_drift_status()`: Trạng thái trôi dữ liệu và model Champion từ M3.
  6. `trigger_retrain_task()`: Kích hoạt huấn luyện lại khi trôi dữ liệu.
* **Streamlit Web Dashboard:** Giao diện 2 cột hiện đại: Bên trái là biểu đồ nến kỹ thuật & bảng xếp hạng Market Concepts; Bên phải là trợ lý hội thoại AI Agent.

---

## 4. CẤU TRÚC MÃ NGUỒN MODULE 1

```text
module-1/
├── README.md                             # Tài liệu tóm tắt tổng quan này
├── module1_specification.md              # Đặc tả kỹ thuật chi tiết toàn bộ Module 1
├── module1_8week_plan.md                 # Kế hoạch hành động 8 tuần chi tiết
├── m1_m2_collaboration_spec.md           # Hợp đồng giao tiếp M1 ↔ M2 ↔ M3
├── data_sources_guide.md                 # Sổ tay tích hợp 5 nguồn dữ liệu & code mẫu
│
├── data_agent/                           # Hệ thống Thu thập Dữ liệu Tự động
│   ├── collector.py                      # Fetchers: yfinance, fredapi, gdeltdoc, GPR
│   ├── scheduler.py                      # Worker nền định kỳ (APScheduler)
│   ├── cleaner.py                        # Căn chỉnh múi giờ UTC, lịch nghỉ lễ, ffill
│   └── quality.py                        # Data Quality Gate & kiểm tra tính toàn vẹn
│
├── features/                             # Xây dựng Đặc trưng & Evidence Store
│   ├── builder.py                        # Point-in-time Parquet Feature Store Builder
│   ├── gold_features.py                  # RSI-14, MACD, Returns, Volatility
│   ├── macro_features.py                 # Real Yield, DXY Momentum, Yield Curve Slope
│   ├── sentiment_features.py             # GPR Scale, Lexicon Conflict, GDELT Tone
│   └── evidence_store.py                 # SQLite news_evidence & get_top_news()
│
├── knowledge_graph/                      # Đồ thị Tri thức Đa tầng (Graph Store & Engine)
│   ├── schema.py                         # Models: NodeLabel, RelationType, KGNode, KGEdge
│   ├── graph_store.py                    # SQLite Property Graph Engine & BFS Subgraph
│   ├── builder.py                        # Trích xuất Entity, ánh xạ Concept & Metric
│   └── query.py                          # Multi-hop Reasoning & Visualization JSON
│
├── agent/                                # Trợ lý AI Điều phối (LangGraph)
│   ├── graph.py                          # Đồ thị StateGraph, conditional edges, KG reasoning
│   ├── state.py                          # AgentState TypedDict (kèm kg_evidence)
│   ├── tools.py                          # 8 Tool bindings kết nối M1, M2, M3, KG
│   └── prompts.py                        # System prompt chống ảo giác (Guardrails)
│
├── scripts/                              # Kịch bản Vận hành & Đồng bộ
│   ├── backfill.py                       # Tải lịch sử & dựng Feature Store
│   ├── sync_knowledge_graph.py           # Đồng bộ bài báo & metrics vào Knowledge Graph
│   ├── ingest_gdelt_events.py            # Nạp lịch sử GDELT Events daily (feature tin tức tuỳ chọn, có resume)
│   └── export_for_m2.py                  # Xuất Feature Store theo quy ước M2 (timestamp/gold_price/target_return)
│
├── api/                                  # FastAPI Backend Gateway
│   ├── main.py                           # Routers & async endpoints
│   └── schemas.py                        # Pydantic v2 Models
│
└── frontend/                             # Giao diện Web Người Dùng (Streamlit)
    ├── app.py                            # Streamlit entrypoint
    └── components/                       # Candle charts, context cards, chat box
```

---

## 5. LỘ TRÌNH 8 TUẦN THỰC THI (TÓM TẮT)

```
[Tuần 1-2: Data Pipeline] ──→ [Tuần 3: Feature Store] ──→ [Tuần 4: Auto Worker]
                                                                ↓
[Tuần 7-8: Đóng gói & Báo cáo] ←── [Tuần 6: FastAPI & UI] ←── [Tuần 5: LangGraph]
```

- **Tuần 1 – 2:** Thu thập 6 mã thị trường, 6 chuỗi vĩ mô FRED, tải GPR Index và cào tin tức GDELT; lưu vào SQLite Raw.
- **Tuần 3:** Feature Engineering (nay 39 cột đặc trưng), xây dựng `evidence_store.py`, xuất file Parquet và chạy bộ test `test_leakage.py`. *(Bàn giao cho M2 bắt đầu train model)*.
- **Tuần 4:** Thiết lập APScheduler chạy nền tự động, tích hợp logic đối soát nhãn $24\text{h}$ và gọi API sang M3.
- **Tuần 5:** Xây dựng đồ thị điều phối LangGraph với 8 tools và prompt guardrails.
- **Tuần 6:** Dựng backend FastAPI và hoàn thiện giao diện Streamlit Dashboard tương tác 2 cột.
- **Tuần 7:** Tích hợp đầu cuối End-to-End với hệ thống thật của M2 (Model Serving/XAI) và M3 (Drift/Retrain).
- **Tuần 8:** Stress-test hệ thống, đóng gói Docker Compose và hoàn thiện báo cáo đồ án tốt nghiệp.

---

## 6. DANH MỤC TÀI LIỆU LIÊN QUAN

> 🧾 Mọi thay đổi gần đây (P0–P3: Quality Gate, nguồn FRED mới, lịch sự kiện, manifest, Agent guardrail, CI) được ghi tại [`docs/CHANGELOG_M1.md`](docs/CHANGELOG_M1.md).

Để xem chi tiết từng khía cạnh, vui lòng tham khảo các tài liệu chuyên sâu:
1. 📖 [module1_specification.md](file:///c:/Users/TRONG%20KHOI/Desktop/PTIT/DATN/module-1/module1_specification.md): Đặc tả kiến trúc, công thức features, schema CSDL và mã nguồn mẫu.
2. 📅 [module1_8week_plan.md](file:///c:/Users/TRONG%20KHOI/Desktop/PTIT/DATN/module-1/module1_8week_plan.md): Kế hoạch công việc chi tiết theo từng ngày trong 8 tuần.
3. 🤝 [m1_m2_collaboration_spec.md](file:///c:/Users/TRONG%20KHOI/Desktop/PTIT/DATN/module-1/m1_m2_collaboration_spec.md): Hợp đồng giao tiếp, schema JSON và phân định trách nhiệm M1 ↔ M2 ↔ M3.
4. 🌐 [data_sources_guide.md](file:///c:/Users/TRONG%20KHOI/Desktop/PTIT/DATN/module-1/data_sources_guide.md): Cẩm nang chi tiết về API keys, rate limits, code cào và phương án 3 trụ cột.

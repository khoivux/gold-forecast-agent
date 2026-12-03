# 🌟 TỔNG QUAN MODULE 1: DATA PIPELINE & AI AGENT PLATFORM
> **Đồ án Tốt nghiệp:** Hệ thống Dự báo Biến động Giá Vàng Ứng dụng Continual Learning và Context-Level XAI  
> **Người thực hiện:** Member 1 — Kỹ sư Dữ liệu & Nền tảng Điều phối AI (Data & Agent Platform Engineer)  
> **Mục tiêu:** Xây dựng hạ tầng dữ liệu tài chính đa nguồn sạch, tạo Feature Store không rò rỉ và vận hành bộ não LangGraph AI Agent tương tác với người dùng.

---

## 1. VAI TRÒ & PHẠM VI TRÁCH NHIỆM

```mermaid
flowchart LR
    subgraph INGESTION["1. Thu Thập Dữ Liệu"]
        YF["Yahoo Finance<br/>(GC=F, SI=F, DXY, Oil, S&P 500)"]
        FRED["FRED / Treasury / NY Fed<br/>(Real Yield, 2Y, Breakeven, EFFR)"]
        GPR["GPR Index · SPDR GLD · CFTC"]
    end

    subgraph PROCESSING["2. Xử Lý & Lưu Trữ"]
        RAW[(SQLite Raw)]
        CLEAN["Căn chỉnh point-in-time<br/>(lùi độ trễ, NO bfill)"]
        FS[(Feature Store<br/>Parquet + SQLite)]
    end

    subgraph SERVING["3. Phục Vụ & Điều Phối"]
        M2_OUT["Bàn giao M2:<br/>21 Features Parquet + manifest"]
        M3_OUT["Bàn giao M3:<br/>bảng SQLite features_daily"]
        AGENT["LangGraph Agent<br/>(5 Tools)"]
        UI["FastAPI Gateway<br/>+ Streamlit Dashboard"]
    end

    INGESTION --> RAW --> CLEAN
    CLEAN --> FS --> M2_OUT
    FS --> M3_OUT
    FS --> AGENT
    M2_OUT -.-> AGENT
    M3_OUT -.-> AGENT
    AGENT --> UI
```

Module 1 đóng vai trò **"xương sống hạ tầng và bộ mặt giao tiếp"** của toàn bộ hệ thống qua 3 trụ cột:
1. **Hạ tầng Dữ liệu (Data Engineering):** Thu thập đa nguồn, đồng bộ múi giờ, xử lý mất dữ liệu chuẩn xác, đảm bảo 100% **Zero Data Leakage**.
2. **Feature Store:** Xuất bản ma trận đặc trưng chuẩn hóa dạng cột (`.parquet`) cho Member 2, file dữ liệu cho Member 3; SQLite lưu cả dữ liệu thô và bảng feature `features_daily`. (Evidence Store bài báo và Knowledge Graph đã bỏ 2026-11-27.)
3. **Agent Orchestration & Frontend:** Điều phối hội thoại thông minh bằng LangGraph kết nối các service của M1, M2, M3 và hiển thị trực quan trên Web Streamlit.

---

## 2. NGUỒN DỮ LIỆU & PHƯƠNG ÁN XỬ LÝ TINH GỌN

| Nhóm dữ liệu | Nguồn | Chuỗi dùng cho feature | Xử lý |
| :--- | :--- | :--- | :--- |
| **Giá thị trường** | `yfinance` | Vàng, bạc, DXY, dầu WTI, S&P 500 | Vàng cùng ngày; còn lại lùi 1 ngày |
| **Lãi suất** | FRED (dự phòng U.S. Treasury), NY Fed | Lợi suất thực, 2 năm, breakeven, EFFR | Lùi 1 ngày |
| **Địa chính trị** | GPR Index (Caldara & Iacoviello) | GPR, threat, act | Lùi 1 ngày, gộp max cuối tuần |
| **Dòng tiền / vị thế** | SPDR GLD, CFTC COT | Tấn vàng GLD, vị thế đầu cơ ròng | Lùi 1 ngày / 7 ngày |

Chi tiết nguồn, công thức 21 feature và quy tắc chống rò rỉ: [`docs/data_catalog.md`](docs/data_catalog.md).

### ⏰ 2.1. Quy Luật 3 Phiên Giao Dịch & Mốc Chốt Cuối Phiên Mỹ (Gold Anchor)

Thị trường tài chính thế giới luân chuyển liên tục qua **3 phiên lớn**:
* **Phiên Á (Tokyo/Sydney):** `06:00 – 14:00 VN` — Khối lượng ổn định, thị trường tích lũy.
* **Phiên Âu (London):** `14:00 – 22:30 VN` — Thủ phủ giao dịch vàng vật chất (LBMA).
* **Phiên Mỹ (New York):** `19:30 – 04:00 sáng VN` — Trung tâm vàng phái sinh (COMEX) & biến động vĩ mô mạnh nhất.

> 🎯 **Mốc nạp tự động:** scheduler chạy **00:30 New York, thứ Ba–thứ Bảy** (`python -m data_agent.scheduler`), tức sau
> khi nến của phiên vừa qua đã chốt. Nến của ngày hiện tại bị bỏ vì đó là giá đang giao dịch. Mọi chuỗi trừ giá vàng
> được lùi độ trễ công bố nên không dùng thông tin phát sinh sau thời điểm chốt giá vàng.

---

## 3. CÁC ĐẦU RA BÀN GIAO (DELIVERABLES)

### 📌 3.1. Bàn giao cho Member 2 (ML Modeling & Context XAI)
1. **Feature Store (`data/processed/features_point_in_time.parquet`):**
   * Ma trận **21 đặc trưng** point-in-time (bộ của Module 3, 10 concept), nhãn log return, kèm `features_manifest.json` (hash, git sha, quality) và bản phiên bản hoá `data/processed/versions/`. File cho M3 ở `data/processed/m3/`.
   * Chặn hoàn toàn rò rỉ tương lai (`pytest tests/test_leakage.py` đạt 100% pass).
2. **Bằng chứng (Evidence):** không còn cung cấp tiêu đề bài báo; bằng chứng là giá trị feature/chỉ số (GPR, DXY, lợi suất...) trong Explanation Object của M2.

### 📌 3.2. Bàn giao cho Member 3 (Continual Learning & Drift Monitoring)
* **Feature:** M3 đọc bảng `features_daily` trong `data/raw/market_quotes_raw.sqlite` (21 feature + `target_return` + `gold_price`). File CSV trong `data/processed/m3/` vẫn xuất để đối chiếu.
* **API Đẩy Nhãn Đáo Hạn:** Khi nến $t+24\text{h}$ xuất hiện, worker nền tự động tính lợi suất thực tế $y_t$ và gọi `POST /api/v1/continual/labels` sang M3 phục vụ đánh giá tiền suy luận (Prequential Evaluation).

### 📌 3.3. Bàn giao cho Người Dùng Cuối (User & Hội Đồng Đồ Án)
* **LangGraph AI Agent (5 Tools, đa intent, tổng hợp bằng LLM tuỳ chọn có guardrail số liệu):**
  1. `get_latest_market_data()`: Giá vàng, log return, thay đổi DXY / lãi suất thực, GPR so mức nền.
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
├── docs/
│   ├── data_catalog.md                   # Nguồn dữ liệu, 21 feature (công thức), quy tắc chống rò rỉ
│   ├── m1_m2_collaboration_spec.md       # Hợp đồng giao tiếp M1 ↔ M2 ↔ M3
│   ├── CHANGELOG_M1.md                   # Nhật ký thay đổi
│   └── archive/                          # Tài liệu thiết kế cũ (đặc tả, kế hoạch 8 tuần, hướng dẫn nguồn, chốt feature)
│
├── config/concepts.yaml                  # 21 feature theo 10 concept (chép từ module-3)
│
├── data_agent/                           # Hệ thống Thu thập Dữ liệu Tự động
│   ├── collector.py                      # yfinance, FRED/Treasury, NY Fed, GPR, SPDR GLD, CFTC, CPI vintage, lịch sự kiện
│   ├── scheduler.py                      # Worker nền định kỳ (APScheduler)
│   ├── cleaner.py                        # Lịch phiên vàng, lùi độ trễ, ffill, gộp GPR cuối tuần
│   └── quality.py                        # Data Quality Gate & kiểm tra tính toàn vẹn
│
├── features/                             # Xây dựng Đặc trưng
│   ├── formulas.py                       # 21 công thức (chép từ module-3), đọc config/concepts.yaml
│   ├── builder.py                        # Dựng Feature Store + manifest
│   └── export.py                         # features_daily.csv + gold_daily.csv cho M3
│
├── agent/                                # Trợ lý AI Điều phối (LangGraph)
│   ├── graph.py                          # StateGraph: intent → gather (đa intent) → synthesizer
│   ├── state.py                          # AgentState TypedDict
│   ├── tools.py                          # 5 tool kết nối M1, M2, M3
│   └── prompts.py                        # System prompt chống ảo giác (Guardrails)
│
├── scripts/                              # Kịch bản Vận hành & Đồng bộ
│   ├── backfill.py                       # Tải lịch sử & dựng Feature Store
│   ├── ingest_gdelt_events.py            # Nạp lịch sử GDELT Events (chỉ lưu thô, có resume)
│   └── export_for_m3.py                  # Dựng và xuất file cho M3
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
- **Tuần 3:** Feature Engineering (nay 21 cột đặc trưng), xuất file Parquet và chạy bộ test `test_leakage.py`.
- **Tuần 4:** Thiết lập APScheduler chạy nền tự động, tích hợp logic đối soát nhãn $24\text{h}$ và gọi API sang M3.
- **Tuần 5:** Xây dựng đồ thị điều phối LangGraph với 8 tools và prompt guardrails.
- **Tuần 6:** Dựng backend FastAPI và hoàn thiện giao diện Streamlit Dashboard tương tác 2 cột.
- **Tuần 7:** Tích hợp đầu cuối End-to-End với hệ thống thật của M2 (Model Serving/XAI) và M3 (Drift/Retrain).
- **Tuần 8:** Stress-test hệ thống, đóng gói Docker Compose và hoàn thiện báo cáo đồ án tốt nghiệp.

---

## 6. DANH MỤC TÀI LIỆU LIÊN QUAN

> 🧾 Mọi thay đổi gần đây (P0–P3: Quality Gate, nguồn FRED mới, lịch sự kiện, manifest, Agent guardrail, CI) được ghi tại [`docs/CHANGELOG_M1.md`](docs/CHANGELOG_M1.md).

Để xem chi tiết từng khía cạnh, vui lòng tham khảo các tài liệu chuyên sâu:
1. 📊 [docs/data_catalog.md](docs/data_catalog.md): Nguồn dữ liệu, bảng SQLite, 21 feature kèm công thức, quy tắc chống rò rỉ.
2. 🤝 [docs/m1_m2_collaboration_spec.md](docs/m1_m2_collaboration_spec.md): Hợp đồng giao tiếp, schema JSON và phân định trách nhiệm M1 ↔ M2 ↔ M3.
3. 🗄️ [docs/archive/](docs/archive/): Đặc tả, kế hoạch 8 tuần và hướng dẫn nguồn ban đầu (lưu trữ, không còn cập nhật).

## PostgreSQL (từ 2026-12-03)

Trong `module-1/.env`: `DATABASE_URL=postgresql://user:password@localhost:5432/goldai`. Có biến này thì module-1 ghi và module-3 đọc từ PostgreSQL; để trống thì cả hai dùng file SQLite `data/raw/market_quotes_raw.sqlite` như cũ.

- Cài driver (cả hai venv): `pip install "psycopg[binary]"`.
- Server portable trên máy này nằm ở `%LOCALAPPDATA%\PostgreSQL-portable`, chỉ nghe `localhost`. Sau khi khởi động máy, trong `module-1`: `powershell -ExecutionPolicy Bypass -File scripts\postgres.ps1` (`stop`, `status`).
- Chuyển dữ liệu cũ (một lần): `python -m scripts.migrate_to_postgres` (không sửa file SQLite, không ghi đè bảng đã có dữ liệu).
- Chạy test trên PostgreSQL: đặt `TEST_DATABASE_URL` trỏ tới database thử (`goldai_test`).
- File SQLite cũ không còn được cập nhật khi đã đặt `DATABASE_URL`.

# KẾ HOẠCH HÀNH ĐỘNG CHI TIẾT 8 TUẦN — MODULE 1

> ⚠️ **Cập nhật 2026-11-27:** M1 đã **bỏ `news_evidence`** (GDELT DOC + FinBERT/lexicon), `get_top_news()`, intent tin tức của Agent và nút Event/Entity từ bài báo trong Knowledge Graph. Các mục bên dưới nói về bài báo, `russia_us_conflict_intensity`, `news_sentiment_mean`, `news_volume` là **lịch sử thiết kế, không còn hiệu lực**. Toàn bộ **Knowledge Graph** (`knowledge_graph/`, `kg_nodes`/`kg_edges`, tool KG) và Evidence Store cũng đã bỏ. Xem `docs/CHANGELOG_M1.md` (2026-11-27).

## Data Pipeline, Data Agent, LangGraph AI Agent & Streamlit Dashboard

> **Dành riêng cho:** Member 1 (Data Engineer & Agent Platform Engineer)  
> **Mục tiêu:** Cung cấp lộ trình hành động chi tiết từng ngày, từng tuần; nêu rõ tài liệu tham khảo, nguồn lấy dữ liệu, thư viện sử dụng, rủi ro cần tránh và tiêu chí hoàn thành (Definition of Done).  
> **Nguyên tắc cốt lõi:** *"Contract-First — Không chờ đợi — Zero Data Leakage — Không ảo giác số liệu"*.

---

## MỤC LỤC

1. [TỔNG QUAN LỘ TRÌNH 8 TUẦN CỦA MEMBER 1](#1-tổng-quan-lộ-trình-8-tuần-của-member-1)
2. [DANH MỤC TÀI LIỆU THAM KHẢO & CÔNG CỤ CẦN CHUẨN BỊ](#2-danh-mục-tài-liệu-tham-khảo--công-cụ-cần-chuẩn-bị)
3. [CHI TIẾT KẾ HOẠCH TỪNG TUẦN (TUẦN 1 ĐẾN TUẦN 8)](#3-chi-tiết-kế-hoạch-từng-tuần-tuần-1-đến-tuần-8)
   - [Tuần 1: Khảo sát Nguồn Dữ liệu, Thiết kế Database Schema & Khởi tạo Môi trường](#tuần-1-khảo-sát-nguồn-dữ-liệu-thiết-kế-database-schema--khởi-tạo-môi-trường)
   - [Tuần 2: Thu thập Dữ liệu Lịch sử & Pipeline Làm sạch Time-series](#tuần-2-thu-thập-dữ-liệu-lịch-sử--pipeline-làm-sạch-time-series)
   - [Tuần 3: Feature Engineering, Tính điểm FinBERT & Xuất bản Feature Store Parquet](#tuần-3-feature-engineering-tính-điểm-finbert--xuất-bản-feature-store-parquet)
   - [Tuần 4: Xây dựng Data Collection Agent chạy nền tự động & Đối soát Nhãn](#tuần-4-xây-dựng-data-collection-agent-chạy-nền-tự-động--đối-soát-nhãn)
   - [Tuần 5: Xây dựng AI Agent với LangGraph & Mocking Data](#tuần-5-xây-dựng-ai-agent-với-langgraph--mocking-data)
   - [Tuần 6: Xây dựng FastAPI Gateway & Giao diện Streamlit Dashboard](#tuần-6-xây-dựng-fastapi-gateway--giao-diện-streamlit-dashboard)
   - [Tuần 7: Kiểm thử Rò rỉ Dữ liệu (Leakage Audit), Stress Test & Tối ưu Trải nghiệm](#tuần-7-kiểm-thử-rò-rỉ-dữ-liệu-leakage-audit-stress-test--tối-ưu-trải-nghiệm)
   - [Tuần 8: Đóng gói Sản phẩm, Viết Báo cáo Tốt nghiệp & Chuẩn bị Demo](#tuần-8-đóng-gói-sản-phẩm-viết-báo-cáo-tốt-nghiệp--chuẩn-bị-demo)
4. [BẢNG TỔNG HỢP NGUỒN DỮ LIỆU & CÁCH LẤY CHI TIẾT](#4-bảng-tổng-hợp-nguồn-dữ-liệu--cách-lấy-chi-tiết)
5. [CHIẾN LƯỢC MOCKING ĐỂ CODE AGENT KHÔNG PHỤ THUỘC M2/M3](#5-chiến-lược-mocking-để-code-agent-không-phụ-thuộc-m2m3)
6. [BỘ CHỈ TIÊU ĐÁNH GIÁ HOÀN THÀNH (DEFINITION OF DONE)](#6-bộ-chỉ-tiêu-đánh-giá-hoàn-thành-definition-of-done)

---

## 1. TỔNG QUAN LỘ TRÌNH 8 TUẦN CỦA MEMBER 1

```text
 TUẦN 1 - 4: HẠ TẦNG DỮ LIỆU (DATA PLATFORM)
 ├── Tuần 1: Khởi tạo schema SQLite, setup API keys (Yahoo, FRED, News).
 ├── Tuần 2: Cào 8 năm dữ liệu lịch sử, xử lý lệch phiên múi giờ UTC, strictly ffill().
 ├── Tuần 3: Tính 25+ features, NLP FinBERT GPR score, xuất Parquet Feature Store.
 └── Tuần 4: Xây dựng Data Collection Agent (APScheduler) chạy nền tự động.

 TUẦN 5 - 7: AGENT ORCHESTRATION & FRONTEND
 ├── Tuần 5: Thiết kế LangGraph Agent (State, 5 Tools, Prompt chống ảo giác số liệu).
 ├── Tuần 6: Xây dựng FastAPI Backend Gateway & Streamlit Dashboard giao diện Web.
 └── Tuần 7: Chạy Leakage Audit (Zero-Leakage), stress test agent 48h liên tục.

 TUẦN 8: BẢO VỆ ĐỀ TÀI (FINALIZATION)
 └── Tuần 8: Đóng gói mã nguồn, kịch bản Demo hoàn chỉnh và hoàn thiện báo cáo đồ án.
```

---

## 2. DANH MỤC TÀI LIỆU THAM KHẢO & CÔNG CỤ CẦN CHUẨN BỊ

### 2.1. Tài liệu nội bộ dự án (Bắt buộc đọc kỹ):
* [module1_specification.md](file:///c:/Users/TRONG%20KHOI/Desktop/PTIT/DATN/docs/module1_specification.md) — Cẩm nang kỹ thuật chi tiết dành riêng cho Member 1.
* [m1_m2_collaboration_spec.md](file:///c:/Users/TRONG%20KHOI/Desktop/PTIT/DATN/docs/m1_m2_collaboration_spec.md) — Quy định hợp đồng dữ liệu giữa M1 với M2 và M3.
* [system_architecture_and_data_flow.md](file:///c:/Users/TRONG%20KHOI/Desktop/PTIT/DATN/docs/architecture/system_architecture_and_data_flow.md) — Kiến trúc tổng thể 6 tầng và lược đồ cơ sở dữ liệu.
* [README.md](file:///c:/Users/TRONG%20KHOI/Desktop/PTIT/DATN/docs/README.md) — Kim chỉ nam và quy định rào chắn chống rò rỉ dữ liệu.

### 2.2. Tài liệu & Thư viện kỹ thuật bên ngoài:
1. **Dữ liệu tài chính & Vĩ mô:**
   - [yfinance Documentation](https://ranaroussi.github.io/yfinance/): Hướng dẫn download nến ngày/giờ không bị rate-limit.
   - [FRED API & fredapi Python](https://fred.stlouisfed.org/docs/api/fred/): Đăng ký API Key miễn phí từ Federal Reserve Bank of St. Louis.
   - [ALFRED Vintage Data API](https://alfred.stlouisfed.org/): Cách lấy số liệu kinh tế tại thời điểm phát hành (tránh dữ liệu điều chỉnh hồi tố).
   - [Geopolitical Risk (GPR) Index](https://www.matteoiacoviello.com/gpr.htm): Nguồn dữ liệu chỉ số rủi ro địa chính trị của Caldara & Iacoviello.
2. **Kỹ thuật xử lý dữ liệu (Data Engineering):**
   - [Apache Parquet with PyArrow](https://arrow.apache.org/docs/python/parquet.html): Kỹ thuật partition dữ liệu theo cột.
   - [APScheduler](https://apscheduler.readthedocs.io/): Lập lịch chạy background worker định kỳ với `AsyncIOScheduler`.
3. **AI Agent & LLM Orchestration:**
   - [LangGraph Tutorials](https://langchain-ai.github.io/langgraph/): Xây dựng chu trình điều phối Agent có trạng thái (StateGraph).
   - [HuggingFace FinBERT](https://huggingface.co/ProsusAI/finbert): Mô hình NLP phân tích sắc thái tin tức tài chính.
4. **Backend & Giao diện:**
   - [FastAPI Tutorial](https://fastapi.tiangolo.com/tutorial/): Xây dựng REST API bất đồng bộ chuẩn Pydantic v2.
   - [Streamlit Documentation](https://docs.streamlit.io/): Tạo giao diện tương tác và tích hợp Plotly charts.

---

## 3. CHI TIẾT KẾ HOẠCH TỪNG TUẦN (TUẦN 1 ĐẾN TUẦN 8)

### Tuần 1: Khảo sát Nguồn Dữ liệu, Thiết kế Database Schema & Khởi tạo Môi trường

* **Mục tiêu:** Thiết lập môi trường code, tạo tài khoản API keys, dựng xong khung SQLite Database.
* **Thời gian:** Ngày 1 – Ngày 7 của dự án.

#### Các đầu việc chi tiết:
1. **Thiết lập môi trường làm việc:**
   - Tạo môi trường ảo Python 3.11: `python -m venv .venv`
   - Kích hoạt và cài đặt các thư viện nền tảng:
     ```bash
     pip install yfinance fredapi pandas numpy pyarrow sqlite3 apscheduler httpx pydantic
     ```
2. **Đăng ký tài khoản & API Keys:**
   - Đăng ký FRED API Key tại [FRED St. Louis](https://fredaccount.stlouisfed.org/apikeys).
   - Lưu trữ khóa bí mật vào file `.env` cục bộ (đã được cấu hình trong `.gitignore`):
     ```env
     FRED_API_KEY=your_registered_fred_api_key_here
     OPENAI_API_KEY=your_openai_api_key_here
     ```
3. **Khởi tạo Database SQLite Thô (Trạm 1):**
   - Viết script `data_agent/db_init.py` thực thi câu lệnh SQL tạo 3 bảng:
     - `raw_market_quotes`: Chứa nến Gold, DXY, VIX, Oil, S&P 500.
     - `raw_macro_series`: Chứa số liệu FRED (US10Y, Real Yield, Fed Funds, CPI).
     - `unmatured_predictions`: Theo dõi các dự đoán chờ đối soát nhãn.
   - *Tham khảo schema chuẩn tại:* [module1_specification.md#32-lược-đồ-cơ-sở-dữ-liệu-thô](file:///c:/Users/TRONG%20KHOI/Desktop/PTIT/DATN/docs/module1_specification.md#32-lược-đồ-cơ-sở-dữ-liệu-thô).
4. **Viết script prototype lấy dữ liệu mẫu:**
   - Viết `test_fetch.py` thử tải đồng thời nến vàng `GC=F` và chỉ số `DGS10` từ FRED để xác nhận kết nối mạng và API key hoạt động trơn tru.
5. **Họp chốt với Member 2 & 3:**
   - Thống nhất danh mục 25–35 đặc trưng cần tính và danh sách 6 Market Concepts.

✅ **Deliverable Tuần 1:** Script `db_init.py` chạy thành công tạo file `data/raw/market_quotes_raw.sqlite` và script fetch dữ liệu mẫu hoạt động.

---

### Tuần 2: Thu thập Dữ liệu Lịch sử & Pipeline Làm sạch Time-series

* **Mục tiêu:** Cào dữ liệu lịch sử đầy đủ từ năm 2018 đến hiện tại, xử lý đồng bộ múi giờ UTC, xử lý khuyết thiếu sạch sẽ không rò rỉ.
* **Thời gian:** Ngày 8 – Ngày 14.

#### Các đầu việc chi tiết:
1. **Viết module thu thập dữ liệu lịch sử (`data_agent/collector.py`):**
   - Tải toàn bộ nến Daily từ 01/01/2018 đến hiện tại cho các mã: `GC=F` (Gold), `DX-Y.NYB` (DXY), `^VIX` (VIX), `CL=F` (Dầu thô), `^GSPC` (S&P 500), `SI=F` (Bạc).
   - Tải chuỗi lãi suất từ FRED: `DGS10` (10Y Yield), `DFII10` (10Y TIPS Real Yield), `T10YIE` (Breakeven Inflation), `FEDFUNDS` (Lãi suất Fed).
   - Tải dữ liệu lạm phát CPI: `CPIAUCSL` kèm theo ngày công bố phát hành thực tế (**Vintage Dates**).
2. **Viết module làm sạch và đồng bộ hóa (`data_agent/cleaner.py`):**
   - **Đồng bộ múi giờ UTC:** Quy chuẩn mọi timestamp về `ts_observation_utc`.
   - **Xử lý lệch phiên (Calendar Alignment):** Thị trường Vàng mở cửa 24/5, Chứng khoán Mỹ đóng cửa cuối tuần và ngày lễ Mỹ, thị trường Trái phiếu có lịch nghỉ riêng. Lấy lịch giao dịch của Vàng làm trục chuẩn.
   - **Xử lý Missing Values:**
     - Áp dụng строго forward-fill (`.ffill(limit=3)`) cho các ngày nghỉ lễ ngắn.
     - Với các chỉ số vĩ mô phát hành theo tháng (CPI, Lãi suất Fed): Áp dụng `ffill()` giá trị đã công bố gần nhất cho toàn bộ các ngày tiếp theo cho đến khi có báo cáo mới.
     - **CẤM TUYỆT ĐỐI:** Không dùng `.bfill()` hoặc hàm nội suy 2 chiều (`interpolate`).
3. **Ghi dữ liệu sạch vào Database:**
   - Nạp toàn bộ dữ liệu lịch sử đã đồng bộ vào SQLite.
4. **Kiểm tra chất lượng dữ liệu (`data_agent/quality.py`):**
   - Viết hàm kiểm tra completeness: Đảm bảo số nến vàng bị thiếu $\le 0.5\%$.
   - Kiểm tra tính liên tục của trục thời gian, đảm bảo không có khoảng trống bất thường.
5. **Bàn giao sớm cho M2 & M3:**
   - Xuất dữ liệu bảng thô đã làm sạch ra `data/processed/dataset_v1_historical.csv` để M2 bắt đầu huấn luyện Linear/RF Baselines và M3 thử nghiệm MLflow tracking server.

✅ **Deliverable Tuần 2:** `dataset_v1_historical.csv` (2018 – nay) sạch, đồng bộ UTC, không có missing values bất hợp lệ.

---

### Tuần 3: Feature Engineering, Tính điểm FinBERT & Xuất bản Feature Store Parquet

* **Mục tiêu:** Xây dựng toàn bộ các hàm trích xuất đặc trưng kỹ thuật, số hóa điểm tin tức và xuất file Parquet chuẩn hóa (Zero Leakage).
* **Thời gian:** Ngày 15 – Ngày 21.

#### Các đầu việc chi tiết:
1. **Xây dựng Feature Registry (`features/registry.py`):**
   - Khai báo danh mục đặc trưng chuẩn hóa (tên biến, nguồn, công thức, độ trễ publication lag, concept kinh tế tương ứng).
2. **Tính toán đặc trưng kỹ thuật Vàng & Thị trường (`features/gold_features.py`):**
   - `gold_return_24h`: $(P_t - P_{t-1}) / P_{t-1}$.
   - `gold_rsi_14`: Chỉ số RSI 14 kỳ (chú ý: phải `.shift(1)` trước khi đưa vào $X_t$ để tránh rò rỉ giá hiện tại).
   - `gold_macd_diff`: MACD Histogram (12, 26, 9) lag 1.
   - `gold_volatility_30d`: Độ lệch chuẩn của log-returns 30 ngày gần nhất.
   - `gold_momentum_7d`: Tỷ suất sinh lời cộng dồn 7 ngày qua.
3. **Tính toán đặc trưng Vĩ mô & Hàng hóa (`features/macro_features.py`):**
   - `dxy_return_24h`, `dxy_momentum_7d`.
   - `us10y_yield_change_24h`: Biến động lợi suất 10Y (lag 1 ngày theo lịch FRED).
   - `vix_change_24h`, `sp500_return_24h`.
   - `gold_silver_ratio`: Tỷ số giữa giá Vàng và Bạc.
4. **Tính điểm tin tức & rủi ro địa chính trị tinh gọn (`features/sentiment_features.py` & `features/evidence_store.py`):**
   - **Trụ cột 1 (Chỉ số học thuật):** Tải và chuẩn hóa chuỗi Daily GPR Index từ website của tác giả Caldara & Iacoviello $\rightarrow$ sinh đặc trưng `geopolitical_risk_score` $[0.0, 1.0]$.
   - **Trụ cột 2 (Xung đột siêu cường):** Quét từ khóa Lexicon trọng số trên tiêu đề tin tức (Russia, Ukraine, US, sanctions, missiles...) $\rightarrow$ sinh đặc trưng `russia_us_conflict_intensity` $[0.0, 1.0]$.
   - **Trụ cột 3 (Sắc thái tin tức):** Tổng hợp GDELT average tone theo ngày $\rightarrow$ sinh đặc trưng `news_sentiment_mean` $[-1.0, 1.0]$.
   - **Evidence Store:** Lưu trữ các tiêu đề bài báo (Headlines), URL và nguồn vào bảng SQLite `news_evidence` để cung cấp hàm `get_top_news()` phục vụ trích dẫn bằng chứng thực tế cho M2 và M3.
5. **Xuất bản Feature Store Parquet chuẩn hóa (`features/builder.py`):**
   - Gom toàn bộ đặc trưng vào DataFrame có cấu trúc chuẩn dạng cột.
   - Lưu trữ tại: `data/processed/features_point_in_time.parquet` (partition theo `year=YYYY/month=MM`).
6. **Viết bài kiểm thử rò rỉ dữ liệu (`tests/test_leakage.py`):**
   - Shift Test: Dịch lùi Target 1 nến $\rightarrow$ kiểm tra độ tương quan.
   - Future-null Test: Gán toàn bộ dữ liệu sau ngày $t$ thành `NaN` $\rightarrow$ kiểm tra pipeline tính toán tại ngày $t$ có sinh ra lỗi không.
   - Chạy lệnh: `pytest tests/test_leakage.py` đảm bảo **100% pass**.

✅ **Deliverable Tuần 3:** File `features_point_in_time.parquet` hoàn chỉnh bàn giao cho M2 train XGBoost/LightGBM và bài test `test_leakage.py` chạy thành công.

---

### Tuần 4: Xây dựng Data Collection Agent chạy nền tự động & Đối soát Nhãn

* **Mục tiêu:** Hệ thống có khả năng tự động cào nến mới định kỳ, tự động cập nhật Feature Store và tự động đối soát nhãn gửi cho Member 3.
* **Thời gian:** Ngày 22 – Ngày 28.

#### Các đầu việc chi tiết:
1. **Xây dựng Background Scheduler (`data_agent/scheduler.py`):**
   - Cài đặt `AsyncIOScheduler` từ thư viện `APScheduler`.
   - Thiết lập **Job chính (Primary Pipeline):** Cron trigger chạy lúc **17:30 EST (04:30 sáng VN)** từ Thứ 2 đến Thứ 6 (ngay sau khi phiên Mỹ đóng cửa):
     - Gọi `collector.py` tải nến ngày vừa chốt sổ của Vàng, DXY, VIX, S&P 500, Oil.
     - Gọi `fredapi` cập nhật các chỉ số lợi suất US10Y và vĩ mô của phiên.
     - Kéo tin tức 24h qua GDELT, tính chỉ số sắc thái/xung đột và lưu Evidence Store.
     - Gọi `cleaner.py` + `builder.py` tính toán vector đặc trưng mốc $t$ mới và append vào file Parquet.
   - Thiết lập **Job phụ (UI Snapshot Cache):** Cập nhật giá realtime mỗi 15–30 phút chỉ để làm mới biểu đồ Streamlit, không can thiệp vào Feature Store huấn luyện.
2. **Xây dựng cơ chế phòng chống lỗi mạng & Rate Limit:**
   - Bọc các hàm fetch API bằng cơ chế **Retry with Exponential Backoff** (chờ 1s, 2s, 4s nếu Yahoo Finance hoặc FRED trả về mã 429 hoặc timeout).
   - Ghi nhật ký hoạt động (logging) chi tiết vào file `logs/data_agent.log`.
3. **Xây dựng Worker đối soát nhãn đáo hạn ($t+24\text{h}$):**
   - Viết hàm quét bảng `unmatured_predictions` trong SQLite: Lấy các bản ghi có `ts_maturity_utc <= datetime.now(timezone.utc)` và `is_matured == 0`.
   - Truy vấn giá đóng cửa thực tế tại thời điểm đáo hạn từ bảng `raw_market_quotes`.
   - Tính toán tỷ suất sinh lời thực tế: $y_t = \frac{\text{Price}_{t+24\text{h}} - \text{Price}_t}{\text{Price}_t}$.
   - Cập nhật trạng thái `is_matured = 1`.
   - Đóng gói JSON gửi sang API của Member 3 qua `httpx.AsyncClient`:
     ```http
     POST /api/v1/continual/labels
     ```
4. **Kiểm thử chạy liên tục 24 giờ:**
   - Để Data Agent chạy nền thử nghiệm trong 24 giờ, đảm bảo không bị rò rỉ bộ nhớ (memory leak) và không gặp lỗi crash.

✅ **Deliverable Tuần 4:** Data Collection Agent (`data_agent/scheduler.py`) hoạt động tự động, ổn định, tự động nạp dữ liệu và đối soát nhãn.

---

### Tuần 5: Xây dựng AI Agent với LangGraph & Mocking Data

* **Mục tiêu:** Dựng xong bộ não điều phối AI Agent, định nghĩa trạng thái `AgentState`, tạo 5 Tools cốt lõi và kiểm thử prompt synthesizer chống ảo giác.
* **Thời gian:** Ngày 29 – Ngày 35.

#### Các đầu việc chi tiết:
1. **Tạo dữ liệu Mocking (`agent/mock_services.py`):**
   - Để **không phải chờ M2 và M3**, viết sẵn các hàm trả về dữ liệu mẫu chuẩn theo hợp đồng:
     - `mock_get_xai_explanation()`: Trả về JSON `Explanation Object` gồm dự đoán $+1.82\%$ và các concepts `USD Weakness`, `Safe-Haven Demand` kèm evidence.
     - `mock_check_drift_status()`: Trả về JSON phiên bản `xgb_v3.2` và cảnh báo Explanation Drift.
2. **Định nghĩa `AgentState` (`agent/state.py`):**
   - Sử dụng `TypedDict` quản lý ngữ cảnh: `user_query`, `chat_history`, `market_snapshot`, `explanation_object`, `evidence_news`, `drift_metadata`, `llm_synthesized_response`.
3. **Đóng gói 6 công cụ điều phối (`agent/tools.py`):**
   - `get_latest_market_data`: Đọc từ SQLite của bạn.
   - `get_top_news`: Truy xuất các tin tức/tiêu đề thực tế từ SQLite Evidence Store làm bằng chứng.
   - `get_gold_prediction`: Tạm gọi mock data của M2.
   - `get_xai_explanation`: Tạm gọi mock data của M2.
   - `check_drift_status`: Tạm gọi mock data của M3.
   - `trigger_retrain_task`: Tạm gọi mock data của M3.
4. **Xây dựng đồ thị điều phối LangGraph (`agent/graph.py`):**
   - Tạo `StateGraph(AgentState)`.
   - Thiết lập các Node:
     - Node 1: `intent_analyzer` (Phân tích câu hỏi người dùng thuộc dạng gì).
     - Node 2: `tool_executor` (Chạy các tools tương ứng).
     - Node 3: `synthesizer` (Nạp JSON vào LLM dịch ra văn bản tiếng Việt).
   - Thiết lập Conditional Edges định tuyến luồng đi và compile đồ thị: `agent_app = workflow.compile()`.
5. **Thiết kế System Prompt Synthesizer (`agent/prompts.py`):**
   - Thiết lập rào chắn nghiêm ngặt: *Không tự sinh số, chỉ dịch từ JSON, luôn kèm câu miễn trừ trách nhiệm đầu tư*.
6. **Viết test kiểm thử Agent qua Command Line:**
   - Viết `test_agent_cli.py`: Nhập câu hỏi *"Tại sao dự đoán vàng tăng?"* $\rightarrow$ Agent gọi tool $\rightarrow$ LLM trả lời đoạn văn tiếng Việt có cấu trúc đầy đủ.

✅ **Deliverable Tuần 5:** Bộ não LangGraph AI Agent hoàn chỉnh, chạy thử nghiệm thành công qua CLI với dữ liệu Mocking.

---

### Tuần 6: Xây dựng FastAPI Gateway & Giao diện Streamlit Dashboard

* **Mục tiêu:** Dựng xong backend API và giao diện Web Streamlit 2 cột hiện đại, thay thế Mocking bằng API thật từ M2 và M3.
* **Thời gian:** Ngày 36 – Ngày 42.

#### Các đầu việc chi tiết:
1. **Xây dựng FastAPI Backend (`api/main.py`):**
   - Cài đặt FastAPI và Uvicorn: `pip install fastapi uvicorn`.
   - Tạo router `/api/v1/market`: Trả về dữ liệu nến lịch sử và KPI tóm tắt.
   - Tạo router `/api/v1/chat`: Nhận câu hỏi từ UI, đẩy vào LangGraph Agent và trả về câu trả lời tự nhiên kèm metadata.
   - Chuẩn hóa đầu vào/đầu ra bằng **Pydantic v2 Schemas** (`api/schemas.py`).
2. **Xây dựng giao diện Web Streamlit (`frontend/app.py`):**
   - Thiết kế giao diện chia **2 cột**:
     - **Cột Trái (Phân tích thị trường - 60%):**
       - Thẻ hiển thị KPIs (Giá vàng hiện tại, Dự báo $24\text{h}$, Thước đo Uncertainty).
       - Biểu đồ nến giá vàng tương tác kèm đường Lợi suất trái phiếu 10Y (dùng thư viện `plotly.graph_objects`).
       - Bảng xếp hạng thanh tiến trình (Progress bars) thể hiện độ mạnh của 4–6 Market Concepts (`USD Weakness`, `Safe-Haven`, `Real Yield`...).
       - Huy hiệu trạng thái mô hình (Model Version active và Drift Status).
     - **Cột Phải (Trợ lý AI - 40%):**
       - Khung chat hội thoại lịch sử người dùng và Agent (`st.chat_message`).
       - Ô nhập liệu câu hỏi (`st.chat_input`) kèm các nút gợi ý câu hỏi nhanh (Quick Prompts: *"Tại sao vàng tăng?"*, *"Tác động của DXY hiện tại là gì?"*).
       - Hộp trích dẫn bằng chứng (Evidence Expander) hiển thị số liệu thị trường thực tế hỗ trợ cho câu trả lời.
3. **Tích hợp API thật liên module (Integration Week):**
   - Thay thế các hàm mock trong `agent/tools.py` bằng lời gọi API thật:
     - Trỏ sang M2: `POST http://localhost:8001/api/v1/xai/explain`.
     - Trỏ sang M3: `GET http://localhost:8002/api/v1/continual/drift-status`.
   - Chạy thử nghiệm hệ sinh thái End-to-End từ Web UI $\rightarrow$ FastAPI $\rightarrow$ LangGraph $\rightarrow$ M2 & M3.

✅ **Deliverable Tuần 6:** Giao diện Streamlit Dashboard hoạt động mượt mà, kết nối thành công với FastAPI và AI Agent phục vụ người dùng.

---

### Tuần 7: Kiểm thử Rò rỉ Dữ liệu (Leakage Audit), Stress Test & Tối ưu Trải nghiệm

* **Mục tiêu:** Đảm bảo hệ thống đạt độ tin cậy cao nhất, không rò rỉ dữ liệu tương lai, tối ưu độ trễ và giao diện trực quan.
* **Thời gian:** Ngày 43 – Ngày 49.

#### Các đầu việc chi tiết:
1. **Thực hiện Leakage Audit toàn diện:**
   - Chạy lại toàn bộ bài kiểm tra `tests/test_leakage.py`.
   - Rà soát toàn bộ code trong thư mục `features/`: Đảm bảo mọi phép tính rolling/lag đều có `.shift(1)` hoặc dùng đúng publication lag.
   - Viết mục báo cáo "Data Leakage Audit" để đưa vào Báo cáo Tốt nghiệp.
2. **Stress Test Data Collection Agent:**
   - Chạy Data Agent liên tục trong 48 giờ. Giả lập tình huống mất mạng Internet để kiểm tra cơ chế tự động reconnect và retry.
3. **Đo lường & Tối ưu độ trễ của AI Agent:**
   - Đo thời gian phản hồi từ lúc người dùng gửi câu hỏi đến khi nhận được câu trả lời (Target: $\le 3 - 5\text{s}$).
   - Áp dụng kỹ thuật streaming response (`st.write_stream`) trên giao diện Streamlit để người dùng không phải chờ đợi lâu.
4. **Tối ưu trải nghiệm người dùng (UX/UI Polish):**
   - Viết tệp `frontend/styles.css` tinh chỉnh màu sắc hài hòa, font chữ hiện đại (Inter/Roboto), màu sắc cảnh báo rủi ro trực quan (Xanh/Đỏ/Vàng).
   - Bổ sung thông báo lỗi thân thiện nếu API nội bộ tạm thời không phản hồi.

✅ **Deliverable Tuần 7:** Báo cáo Leakage Audit sạch $100\%$, hệ thống chạy ổn định và giao diện Web được hoàn thiện thẩm mỹ.

---

### Tuần 8: Đóng gói Sản phẩm, Viết Báo cáo Tốt nghiệp & Chuẩn bị Demo

* **Mục tiêu:** Hoàn thiện toàn bộ tài liệu, đóng gói mã nguồn và diễn tập kịch bản Demo bảo vệ đồ án.
* **Thời gian:** Ngày 50 – Ngày 56.

#### Các đầu việc chi tiết:
1. **Đóng gói mã nguồn & Môi trường:**
   - Xuất file phụ thuộc: `pip freeze > requirements.txt`.
   - Viết hướng dẫn cài đặt và chạy ứng dụng từng bước trong `README.md`.
2. **Chuẩn bị 3 Kịch bản Demo thực chiến (Demo Scenarios):**
   - **Kịch bản 1 (Thị trường Risk-Off):** Người dùng hỏi *"Tại sao vàng tăng mạnh hôm nay?"* $\rightarrow$ Agent trích dẫn VIX tăng vọt $+15\%$, S&P 500 giảm $-1.8\%$, Concept *Safe-Haven Demand* đạt mức Mạnh.
   - **Kịch bản 2 (USD suy yếu):** Người dùng hỏi *"Đồng Dollar ảnh hưởng thế nào đến giá vàng?"* $\rightarrow$ Agent trích dẫn DXY giảm $-1.2\%$, Concept *USD Weakness* hỗ trợ đà tăng.
   - **Kịch bản 3 (Cảnh báo mô hình):** Người dùng hỏi *"Mô hình hiện tại có đáng tin cậy không?"* $\rightarrow$ Agent trích xuất dữ liệu từ M3 thông báo phiên bản mô hình, độ bất định và cảnh báo nếu có Explanation Drift.
3. **Viết nội dung Báo cáo Tốt nghiệp (Thuộc phần Member 1 phụ trách):**
   - **Chương 1:** Tổng quan kiến trúc hệ thống dữ liệu và luồng xử lý Point-in-Time.
   - **Chương 2:** Phương pháp thu thập dữ liệu đa tài sản và cơ chế bảo vệ Zero Leakage.
   - **Chương 3:** Kiến trúc điều phối AI Agent bằng LangGraph và thiết kế giao diện tương tác người dùng.
4. **Chuẩn bị Slide thuyết trình & Diễn tập cùng nhóm:**
   - Thiết kế slide trực quan, chụp ảnh các màn hình Dashboard thực tế, sơ đồ kiến trúc và bảng số liệu thực nghiệm.

✅ **Deliverable Tuần 8:** Toàn bộ mã nguồn hoàn chỉnh trên Git, tài liệu báo cáo tốt nghiệp và slide thuyết trình sẵn sàng cho buổi bảo vệ.

---

## 4. BẢNG TỔNG HỢP NGUỒN DỮ LIỆU & CÁCH LẤY CHI TIẾT

Member 1 sử dụng bảng này làm kim chỉ nam để viết mã nguồn trong `data_agent/collector.py`:

| Tên dữ liệu | Ticker / Identifier | Thư viện / Cách lấy | Mã code ví dụ | Publication Lag |
|---|---|---|---|---|
| **Giá Vàng Tương lai** | `GC=F` | `yfinance` | `yf.download("GC=F", period="max", interval="1d")` | ~0 phút |
| **Chỉ số Dollar Index** | `DX-Y.NYB` | `yfinance` | `yf.download("DX-Y.NYB", period="max", interval="1d")` | ~0 phút |
| **Chỉ số Sợ hãi VIX** | `^VIX` | `yfinance` | `yf.download("^VIX", period="max", interval="1d")` | ~0 phút |
| **Dầu thô WTI** | `CL=F` | `yfinance` | `yf.download("CL=F", period="max", interval="1d")` | ~0 phút |
| **Chứng khoán Mỹ** | `^GSPC` (S&P 500) | `yfinance` | `yf.download("^GSPC", period="max", interval="1d")` | ~0 phút |
| **Giá Bạc** | `SI=F` | `yfinance` | `yf.download("SI=F", period="max", interval="1d")` | ~0 phút |
| **Lợi suất Trái phiếu 10Y** | `DGS10` | `fredapi` | `fred.get_series('DGS10')` | **1 ngày ($t+1$)** |
| **Lợi suất Thực TIPS 10Y** | `DFII10` | `fredapi` | `fred.get_series('DFII10')` | **1 ngày ($t+1$)** |
| **Lãi suất điều hành Fed** | `FEDFUNDS` | `fredapi` | `fred.get_series('FEDFUNDS')` | Theo kỳ họp Fed |
| **Chỉ số Lạm phát CPI** | `CPIAUCSL` | FRED ALFRED API | Lấy kèm `vintage_dates` | **2 – 6 tuần** |
| **Chỉ số Rủi ro Địa chính trị**| GPR Index | File Excel / Web | Download từ matteoiacoviello.com/gpr.htm | Cập nhật theo tháng |
| **Tin tức tài chính hàng ngày**| Headlines / Summary | GDELT API / NewsAPI | `requests.get("https://api.gdeltproject.org/...")` | Thời gian thực |

---

## 5. CHIẾN LƯỢC MOCKING ĐỂ CODE AGENT KHÔNG PHỤ THUỘC M2/M3

Khi bước sang **Tuần 5**, nếu Member 2 và Member 3 chưa hoàn tất API phục vụ suy luận, bạn **tuyệt đối không dừng lại để chờ đợi**. Hãy tạo ngay tệp `agent/mock_services.py`:

```python
# agent/mock_services.py
async def mock_get_xai_explanation() -> dict:
    """Giả lập kết quả trả về từ Member 2 (POST /api/v1/xai/explain)"""
    return {
        "prediction": {
            "expected_return": 0.0182,
            "horizon": "24h",
            "direction": "bullish",
            "model_version": "xgb_v3.2"
        },
        "contexts": [
            {
                "name": "USD Weakness",
                "score": 0.0102,
                "strength": "strong",
                "evidence": ["DXY giảm 1.2% trong 24h qua", "Đà suy yếu duy trì 7 ngày"]
            },
            {
                "name": "Safe-Haven Demand",
                "score": 0.0091,
                "strength": "strong",
                "evidence": ["Chỉ số VIX tăng vọt 15.0%", "S&P 500 giảm 1.8%"]
            },
            {
                "name": "Real Yield Pressure",
                "score": 0.0042,
                "strength": "moderate",
                "evidence": ["Lợi suất trái phiếu 10Y giảm 5 bps"]
            }
        ],
        "uncertainty": 0.32,
        "disclaimer": "Giải thích thể hiện cách mô hình sử dụng tín hiệu, không phải lời khuyên đầu tư."
    }

async def mock_check_drift_status() -> dict:
    """Giả lập kết quả trả về từ Member 3 (GET /api/v1/continual/drift-status)"""
    return {
        "active_model": {"version": "xgb_v3.2", "promoted_at": "2026-09-20T10:00:00Z"},
        "drift_summary": {
            "overall_status": "WARNING",
            "requires_retraining": True,
            "explanation_drift": {
                "detected": True,
                "js_divergence": 0.184,
                "threshold": 0.150,
                "dominating_concept": "Safe-Haven Demand"
            }
        }
    }
```

👉 **Lợi ích:** Bạn dùng Mock Data này để kết nối với LangGraph Agent và vẽ toàn bộ giao diện Streamlit. Khi M2 và M3 triển khai xong API ở Tuần 6, bạn chỉ cần đổi 1 dòng code trỏ từ hàm Mock sang hàm gọi HTTP thật bằng `httpx.AsyncClient`!

---

## 6. BỘ CHỈ TIÊU ĐÁNH GIÁ HOÀN THÀNH (DEFINITION OF DONE)

Module 1 của bạn được coi là nghiệm thu thành công khi thỏa mãn toàn bộ các điều kiện sau:

1. **Về Dữ liệu (Data Pipeline):**
   - [ ] Tập dữ liệu lịch sử (2018 – nay) có độ khuyết thiếu nến vàng $\le 0.5\%$.
   - [ ] Xuất bản thành công tệp `features_point_in_time.parquet` chứa đầy đủ 25+ features.
   - [ ] Pass 100% các bài test rò rỉ dữ liệu trong `tests/test_leakage.py`.
2. **Về Data Collection Agent:**
   - [ ] Worker chạy nền tự động lấy dữ liệu định kỳ mỗi 15 phút hoặc 1 giờ mà không bị crash.
   - [ ] Bảng `unmatured_predictions` tự động đối soát và gửi nhãn thực tế sang M3 sau 24 giờ.
3. **Về AI Agent & Backend:**
   - [ ] LangGraph Agent biên dịch thành công, điều phối mượt mà giữa các tools và synthesizer.
   - [ ] LLM trả lời bằng tiếng Việt tự nhiên, tuân thủ nguyên tắc không bịa số liệu tài chính.
   - [ ] FastAPI Gateway phục vụ ổn định các endpoints `/market` và `/chat`.
4. **Về Giao diện (Streamlit UI):**
   - [ ] Hiển thị đầy đủ biểu đồ Plotly, thanh đo độ mạnh các Market Concepts và trạng thái Drift.
   - [ ] Khung chat hỏi đáp tương tác trực quan với AI Agent, có trích dẫn bằng chứng đầy đủ.

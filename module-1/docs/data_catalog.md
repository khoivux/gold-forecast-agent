# 📊 BẢNG THỐNG KÊ DỮ LIỆU HIỆN CÓ (MODULE 1 DATA CATALOG)

> **Mục tiêu:** Cung cấp thông tin chi tiết về toàn bộ tập dữ liệu đã thu thập và xử lý trong hệ thống: định dạng file, giải thích từng trường dữ liệu (fields), ý nghĩa kinh tế tổng thể, nguồn lấy và phương pháp lấy (tóm gọn 1 dòng).

---

> ## 🔄 CẬP NHẬT 2026-10-24 (sau P0–P2 — xem `CHANGELOG_M1.md`)
> - **Feature Store hiện tại:** `features_point_in_time.parquet` = **5.952 dòng × 47 cột** (2003-02-14 → 2026-10-23): `date`, `timestamp_utc`, `gold_close`, `target_return_next_24h` + **39 model features** + 5 cột evidence `*_level` (`dxy_level`, `sp500_level`, `oil_level`, `us10y_level`, `gold_sma_50_level`). Danh sách chính xác nằm trong `features_manifest.json` (`model_features`, `evidence_columns`). Bản 22 feature cũ: `data/processed/archive/`. Các bảng mô tả field bên dưới là bản gốc 22 feature, chưa liệt kê feature mới.
> - **Feature mới (P1):** `gold_momentum_20d`, `gold_dist_sma_20/50`, `gold_sma_20_50_spread`, `gold_bb_width_20`, `gold_atr_14_pct`, `vix_level`, `breakeven_10y`, `us02y_change_5d`, `t5yifr_change_5d`, `credit_spread_baa10y`, `financial_stress_index`, `usd_broad_return_24h`, `gvz_change_24h`, `gpr_threat_score`, `gpr_act_score`; feature lịch (P2): `is_fomc_day`, `is_cpi_day`, `is_nfp_day`, `days_to_next_event`. `vix_level` là model feature dù có hậu tố `_level`.
> - **Feature tin tức = tuỳ chọn** (`USE_NEWS_FEATURES=true`): `news_sentiment_mean`, `news_volume`, `russia_us_conflict_intensity`, `epu_zscore`, `gdelt_*`. Mặc định **không** có trong parquet.
> - **Số liệu thực tế:** `news_evidence` chỉ **4 bài** (mục 2.4 ghi 163 bài là chưa đúng); KG 196 node / 321 edge; `raw_macro` ~64.8k dòng gồm 13 chuỗi FRED; `raw_market_quotes` có thêm `gld` (đối chiếu GC=F).
> - **Bảng SQLite mới:** `raw_macro_vintage` (CPI công bố đầu tiên + ngày công bố thật, ALFRED), `event_calendar` (FOMC/CPI/NFP), `gdelt_events_daily` (thống kê GDELT Events), `ingest_log` (audit mỗi lần nạp); các bảng raw có thêm cột `ingested_at`.
> - **Mốc chốt phiên:** snapshot 17:00 New York; riêng giá đóng cửa thực của từng tài sản khác giờ (vàng COMEX settle ~13:30 NY, S&P 16:00, VIX 16:15) — dữ liệu daily nên không gây rò rỉ, nhưng không phải cùng một thời điểm.

---

## 1. DỮ LIỆU FEATURE STORE (ĐÃ XỬ LÝ ĐỂ HUẤN LUYỆN MODEL M2)

### 📌 `features_point_in_time.parquet` / `features_point_in_time.csv`
* **Vị trí lưu trữ:** `module-1/data/processed/`
* **Định dạng:** Apache Parquet & CSV (5.938 dòng × 26 cột, từ 2003-01-02 đến nay).
* **Nguồn & Phương pháp:** Tổng hợp đa nguồn (Yahoo Finance, FRED, GPR, GDELT) qua Pipeline Point-in-Time, chốt nến 17:00 New York, ffill tối đa 3 phiên và cấm bfill.
* **Ý nghĩa toàn bộ dữ liệu:** Ma trận đặc trưng Point-in-Time sạch 100% không rò rỉ tương lai, đại diện cho 6 concept kinh tế tài chính phục vụ Member 2 huấn luyện mô hình dự đoán xu hướng giá vàng 24h và giải thích XAI.

---

### 🗺️ BẢNG TỔNG HỢP: NGUỒN DỮ LIỆU & ĐÓNG GÓP CỦA TỪNG FILE CSV VÀO DATA FINAL (`features_point_in_time`)

| File CSV đầu vào (`data/raw/csv/`) | Nguồn dữ liệu (Data Source) & Giao thức | Số dòng hiện có | Các trường (Fields) đóng góp trực tiếp vào Data Final | Vai trò & Ý nghĩa kinh tế đối với Model M2 |
| :--- | :--- | :---: | :--- | :--- |
| **`market_gold.csv`** | **Yahoo Finance (`yfinance`)**<br/>Ticker: `GC=F` (CME COMEX) | 5.968 | `date`, `timestamp_utc`, `gold_close`, `gold_return_24h`, `gold_momentum_7d`, `gold_volatility_30d`, `gold_rsi_14`, `gold_macd_diff`, `target_return_next_24h` | **Tài sản mục tiêu (Target & Technical Concept):** Cung cấp chuỗi giá lịch sử của Vàng, các chỉ báo kỹ thuật quán tính xu hướng và nhãn dự báo $t+24\text{h}$. |
| **`market_dxy.csv`** | **Yahoo Finance (`yfinance`)**<br/>Ticker: `DX-Y.NYB` (ICE) | 5.992 | `dxy_return_24h`, `dxy_momentum_7d`, `dxy_volatility_14d` | **USD Weakness Concept:** Đo lường sức mạnh đồng Dollar Mỹ — tương quan nghịch lớn nhất với giá vàng thế giới. |
| **`market_vix.csv`** | **Yahoo Finance (`yfinance`)**<br/>Ticker: `^VIX` (CBOE) | 5.979 | `vix_change_24h` | **Market Fear / Risk-off:** Chỉ số biến động ngụ ý S&P 500, phản ánh tâm lý hoảng loạn kích hoạt dòng tiền trú ẩn. |
| **`market_sp500.csv`** | **Yahoo Finance (`yfinance`)**<br/>Ticker: `^GSPC` (S&P Dow Jones) | 5.977 | `sp500_return_24h` | **Risk Appetite (Khẩu vị rủi ro):** Đánh giá dòng tiền đang đổ vào chứng khoán (Risk-on) hay rút lui phòng thủ. |
| **`market_oil.csv`** | **Yahoo Finance (`yfinance`)**<br/>Ticker: `CL=F` (NYMEX WTI) | 5.971 | `oil_return_24h` | **Commodity & Inflation Pressure:** Giá dầu thô WTI tác động trực tiếp đến chi phí năng lượng và kỳ vọng lạm phát toàn cầu. |
| **`market_silver.csv`** | **Yahoo Finance (`yfinance`)**<br/>Ticker: `SI=F` (CME COMEX) | 5.968 | `silver_return_24h`, `gold_silver_ratio` | **Precious Metals & Relative Valuation:** Biến động giá bạc và tỷ số Vàng/Bạc định vị chu kỳ kim loại quý. |
| **`raw_market_quotes.csv`** | **Yahoo Finance API**<br/>Batch download 6 tickers | 35.855 | Tổng hợp cả 6 tài sản trên ở dạng bảng dài (Long format). | File dữ liệu thô tổng hợp phục vụ truy vấn linh hoạt và kiểm định đồng bộ lệch múi giờ. |
| **`raw_macro.csv`** | **Federal Reserve Economic Data (FRED)**<br/>`fredapi` REST Client (St. Louis Fed) | 24.337 | `us10y_yield_change_24h`, `tips_real_yield`, `yield_curve_slope`, `cpi_yoy_latest`, `fed_funds_rate` | **Monetary Policy & Real Yield Concept:** Lợi suất thực TIPS 10Y (chi phí cơ hội giữ vàng), độ dốc đường cong lợi suất, lãi suất Fed và lạm phát CPI. |
| **`raw_gpr.csv`** | **Geopolitical Risk Index (Matteo Iacoviello - Fed Board)**<br/>Daily Excel HTTP Request | 15.253 | `geopolitical_risk_score` | **Safe-Haven Demand Concept:** Chỉ số rủi ro địa chính trị toàn cầu chuẩn hóa $[0, 1]$ theo phương pháp Expanding Min-Max. |
| **`news_evidence.csv`** | **GDELT Project 2.0 & News Feeds**<br/>Xử lý NLP qua model **`ProsusAI/finbert`** | 4 | `russia_us_conflict_intensity`, `news_sentiment_mean`, `news_volume` | **Sentiment Concept & Evidence Store:** Cung cấp điểm sắc thái FinBERT, mức độ căng thẳng xung đột và trích dẫn bài báo thực tế cho XAI. |

#### Danh mục chi tiết các trường (Fields) & Nguồn gốc cung cấp:

| Tên trường (Field trong Data Final) | Kiểu dữ liệu | Ý nghĩa chi tiết | Nguồn dữ liệu thô cung cấp & Công thức trích xuất |
| :--- | :---: | :--- | :--- |
| `date` | `string` | Ngày giao dịch tham chiếu (YYYY-MM-DD). | Cột `date` từ `raw_market_quotes` (neo theo nến Vàng). |
| `timestamp_utc` | `datetime` | Thời điểm chốt phiên giao dịch New York (17:00 EST quy đổi về UTC). | Căn chỉnh tự động từ `date` + 17:00 New York $\rightarrow$ UTC. |
| `gold_close` | `float` | Giá đóng cửa chính thức của hợp đồng vàng tương lai COMEX (USD/oz). | Cột `close` của `asset = 'gold'` từ `raw_market_quotes`. |
| `gold_return_24h` | `float` | Tỷ suất sinh lời của vàng trong 24h qua so với phiên trước. | Tính từ `gold_close`: $(P_t - P_{t-1}) / P_{t-1}$. |
| `gold_momentum_7d` | `float` | Động lượng tăng/giảm giá vàng tích lũy qua 5 phiên giao dịch (1 tuần). | Tính từ `gold_close`: $(P_t - P_{t-5}) / P_{t-5}$. |
| `gold_volatility_30d`| `float` | Độ biến động (độ lệch chuẩn lợi suất log) của vàng trong 30 ngày gần nhất. | Độ lệch chuẩn 21 phiên gần nhất của $\ln(P_t / P_{t-1})$. |
| `gold_rsi_14` | `float` | Chỉ số sức mạnh tương đối RSI chu kỳ 14 ngày (đo quá mua/quá bán). | Tính toán từ chuỗi `gold_close` theo công thức Wilder RSI 14. |
| `gold_macd_diff` | `float` | Độ chênh lệch đường tín hiệu MACD Histogram (đo quán tính xu hướng giá). | $\text{EMA}_{12}(\text{gold}) - \text{EMA}_{26}(\text{gold}) - \text{Signal}_9$. |
| `dxy_return_24h` | `float` | Biến động 24h của Dollar Index (sức mạnh đồng USD đối ứng với vàng). | Cột `close` của `asset = 'dxy'` qua công thức pct_change(1). |
| `dxy_momentum_7d` | `float` | Động lượng 7 ngày của chỉ số DXY (đo xu hướng bền vững của đồng USD). | Cột `close` của `asset = 'dxy'` qua công thức pct_change(5). |
| `dxy_volatility_14d`| `float` | Độ biến động 14 ngày của DXY. | Độ lệch chuẩn 10 phiên của `dxy_return_24h`. |
| `vix_change_24h` | `float` | Biến động chỉ số sợ hãi VIX (đo tâm lý hoảng loạn của thị trường chứng khoán). | Cột `close` của `asset = 'vix'` qua công thức pct_change(1). |
| `sp500_return_24h` | `float` | Tỷ suất sinh lời 24h của chỉ số S&P 500 (khẩu vị rủi ro Risk-on / Risk-off). | Cột `close` của `asset = 'sp500'` qua công thức pct_change(1). |
| `oil_return_24h` | `float` | Tỷ suất sinh lời 24h của Dầu WTI (đo áp lực lạm phát và chi phí năng lượng). | Cột `close` của `asset = 'oil'` qua công thức pct_change(1). |
| `silver_return_24h` | `float` | Tỷ suất sinh lời 24h của kim loại Bạc (tài sản cùng nhóm kim loại quý). | Cột `close` của `asset = 'silver'` qua công thức pct_change(1). |
| `gold_silver_ratio` | `float` | Tỷ số giá Vàng / Bạc (chỉ báo định giá tương đối chu kỳ hàng hóa). | $\text{gold\_close} / \text{silver\_close}$. |
| `us10y_yield_change_24h` | `float` | Biến động 24h của lợi suất trái phiếu chính phủ Mỹ kỳ hạn 10 năm. | Chuỗi `us10y` từ `raw_macro` (lag 1 ngày, diff 24h). |
| `tips_real_yield` | `float` | Lợi suất thực tế trái phiếu TIPS 10Y (chi phí cơ hội trực tiếp khi nắm giữ vàng). | Chuỗi `tips_real_yield` từ `raw_macro` (lag 1 ngày, backward merge). |
| `yield_curve_slope` | `float` | Độ dốc đường cong lợi suất (US10Y - US02Y, cảnh báo suy thoái kinh tế). | $(\text{us10y} - \text{us02y})$ từ bảng `raw_macro`. |
| `cpi_yoy_latest` | `float` | Lạm phát CPI YoY theo ngày công bố thực tế (đã tính độ trễ publication lag). | Chuỗi `cpi` từ `raw_macro` (pct_change 252 phiên, publication lag 45d). |
| `fed_funds_rate` | `float` | Lãi suất điều hành thực tế của Cục Dự trữ Liên bang Mỹ (Fed). | Chuỗi `fed_funds_rate` từ `raw_macro` (lag 30 ngày). |
| `geopolitical_risk_score` | `float` | Điểm rủi ro địa chính trị toàn cầu chuẩn hóa $[0.0, 1.0]$ theo lịch sử expanding. | Cột `gprd` từ `raw_gpr` qua công thức Expanding Min-Max scaling. |
| `russia_us_conflict_intensity` | `float` | Mức độ leo thang xung đột siêu cường $[0.0, 1.0]$ trích xuất từ từ khóa tin tức. | Tiêu đề từ `news_evidence` qua từ điển trọng số Lexicon. |
| `news_sentiment_mean` | `float` | Điểm sắc thái tin tức tài chính bình quân ngày $[-1.0, 1.0]$ chấm bởi FinBERT. | Tiêu đề từ `news_evidence` qua mô hình Deep Learning FinBERT. |
| `news_volume` | `float` | Số lượng bài báo tài chính/địa chính trị ghi nhận trong ngày. | Đếm tổng số bài báo `COUNT(headline)` trong ngày từ `news_evidence`. |
| `target_return_next_24h` | `float` | **Biến mục tiêu (Label):** Lợi suất phiên $t+24\text{h}$ dùng huấn luyện (phiên cuối là NaN). | `gold_close.shift(-1) / gold_close - 1` (chỉ dùng train model). |

---

## 2. DỮ LIỆU THÔ ĐA NGUỒN (RAW DATA TIERS) & ÁNH XẠ SANG DATA FINAL

### 📌 2.1. Giá Thị Trường Tài Chính (`market_*.csv` / bảng `raw_market_quotes`)
* **Vị trí lưu trữ:** `module-1/data/raw/csv/market_{gold, dxy, vix, oil, sp500, silver}.csv` & SQLite `raw_market_quotes`.
* **Định dạng:** CSV & SQLite (13.209 dòng, từ 2018-01-02 đến 2026-10-02).
* **Nguồn & Phương pháp:** Yahoo Finance API qua thư viện `yfinance` tải batch OHLCV hàng ngày dạng đơn luồng với cơ chế retry backoff.
* **Ý nghĩa toàn bộ dữ liệu:** Dữ liệu chuỗi thời gian giá thị trường chuẩn xác của Vàng và các tài sản liên thị trường đối ứng (ngoại tệ, chứng khoán, năng lượng, kim loại).
* **🎯 Cung cấp cho Data Final:** Tạo ra **14 trường** đặc trưng cốt lõi: `date`, `timestamp_utc`, `gold_close`, `gold_return_24h`, `gold_momentum_7d`, `gold_volatility_30d`, `gold_rsi_14`, `gold_macd_diff`, `dxy_return_24h`, `dxy_momentum_7d`, `dxy_volatility_14d`, `vix_change_24h`, `sp500_return_24h`, `oil_return_24h`, `silver_return_24h`, `gold_silver_ratio`, và nhãn `target_return_next_24h`.

| Tên trường thô (Raw Field) | Kiểu dữ liệu | Ý nghĩa chi tiết | Ánh xạ sang trường trong Data Final |
| :--- | :---: | :--- | :--- |
| `date` | `string` | Ngày giao dịch (YYYY-MM-DD). | $\rightarrow$ `date`, `timestamp_utc` |
| `asset` | `string` | Mã định danh tài sản (`gold`, `dxy`, `vix`, `oil`, `sp500`, `silver`). | Dùng để phân tách từng tài sản |
| `open` | `float` | Giá mở cửa phiên. | Dùng kiểm định biên độ phiên |
| `high` | `float` | Giá cao nhất trong phiên. | Dùng kiểm định biên độ phiên |
| `low` | `float` | Giá thấp nhất trong phiên. | Dùng kiểm định biên độ phiên |
| `close` | `float` | Giá đóng cửa chính thức (Settlement Price). | $\rightarrow$ `gold_close`, RSI, MACD, Returns, Volatility, Ratio |
| `volume` | `float` | Khối lượng hợp đồng giao dịch trong phiên. | Dùng kiểm tra thanh khoản |

---

### 📌 2.2. Dữ liệu Kinh Tế Vĩ Mô (`raw_macro.csv` / bảng `raw_macro`)
* **Vị trí lưu trữ:** `module-1/data/raw/csv/raw_macro.csv` & SQLite `raw_macro`.
* **Định dạng:** CSV & SQLite (8.961 dòng, từ 2018 đến 2026).
* **Nguồn & Phương pháp:** Cục Dự trữ Liên bang Mỹ St. Louis qua `fredapi` kết nối chính thống qua API Key cá nhân.
* **Ý nghĩa toàn bộ dữ liệu:** Cung cấp bức tranh toàn cảnh về chính sách tiền tệ Mỹ, lãi suất không rủi ro, kỳ vọng lạm phát và chi phí vốn của nền kinh tế toàn cầu.
* **🎯 Cung cấp cho Data Final:** Tạo ra **5 trường** vĩ mô quyết định: `us10y_yield_change_24h`, `tips_real_yield`, `yield_curve_slope`, `cpi_yoy_latest`, `fed_funds_rate`.

| Tên trường thô (Raw Field) | Kiểu dữ liệu | Ý nghĩa chi tiết | Ánh xạ sang trường trong Data Final |
| :--- | :---: | :--- | :--- |
| `date` | `string` | Ngày quan sát / ngày ghi nhận chỉ số vĩ mô. | Dùng ghép nối Point-in-time kèm publication lag |
| `series` | `string` | Tên chuỗi vĩ mô (`us10y`, `us02y`, `tips_real_yield`, `breakeven_10y`, `fed_funds_rate`, `cpi`). | Định danh chỉ số vĩ mô |
| `value` | `float` | Giá trị phần trăm lãi suất hoặc chỉ số giá trị thực tế. | $\rightarrow$ `us10y_yield_change_24h`, `tips_real_yield`, `yield_curve_slope`, `cpi_yoy_latest`, `fed_funds_rate` |

---

### 📌 2.3. Chỉ Số Rủi Ro Địa Chính Trị (`raw_gpr.csv` / bảng `raw_gpr`)
* **Vị trí lưu trữ:** `module-1/data/raw/csv/raw_gpr.csv`, file gốc `data/raw/external/gpr_daily.xls` & SQLite `raw_gpr`.
* **Định dạng:** CSV, XLS & SQLite (15.249 dòng, từ 1985-01-01 đến 2026-10-01).
* **Nguồn & Phương pháp:** Website học thuật của tác giả Matteo Iacoviello (Cố vấn Fed) tải trực tiếp qua HTTP Request tự động.
* **Ý nghĩa toàn bộ dữ liệu:** Thước đo rủi ro quân sự, chiến tranh và khủng hoảng chính trị toàn cầu chuẩn mực của giới học thuật, giải thích trực tiếp động lực trú ẩn an toàn (Safe-Haven) vào Vàng.
* **🎯 Cung cấp cho Data Final:** Tạo ra trường **`geopolitical_risk_score`** (chuẩn hóa Min-Max theo cửa sổ quá khứ).

| Tên trường thô (Raw Field) | Kiểu dữ liệu | Ý nghĩa chi tiết | Ánh xạ sang trường trong Data Final |
| :--- | :---: | :--- | :--- |
| `date` | `string` | Ngày ghi nhận chỉ số (YYYY-MM-DD). | Khóa liên kết ngày giao dịch (dịch lag 1 ngày) |
| `gprd` | `float` | Chỉ số rủi ro địa chính trị tổng hợp theo ngày (Daily Geopolitical Risk). | $\rightarrow$ `geopolitical_risk_score` (Expanding Min-Max) |
| `gprd_threat` | `float` | Thành phần đo lường sự đe dọa (cảnh báo chiến sự, căng thẳng ngoại giao). | Dùng phân tích chuyên sâu cho Agent giải thích |
| `gprd_act` | `float` | Thành phần đo lường hành động thực tế (tấn công quân sự, xung đột nổ ra). | Dùng phân tích chuyên sâu cho Agent giải thích |

---

### 📌 2.4. Bằng Chứng Tin Tức Thực Tế (`news_evidence.csv` / bảng `news_evidence`)
* **Vị trí lưu trữ:** `module-1/data/raw/csv/news_evidence.csv` & SQLite `news_evidence`.
* **Định dạng:** CSV & SQLite (163 bài báo tiêu biểu gần đây).
* **Nguồn & Phương pháp:** Dự án tin tức toàn cầu GDELT Project qua API `gdeltdoc` kết hợp mô hình NLP FinBERT chấm điểm cục bộ.
* **Ý nghĩa toàn bộ dữ liệu:** Kho ngữ liệu bằng chứng thực tế (Evidence Store) giúp tầng giải thích Context XAI (Member 2) và AI Agent (Member 1) trích dẫn đúng tiêu đề bài báo ngày hôm đó để giải thích lý do vàng biến động, triệt tiêu hoàn toàn ảo giác (hallucination).
* **🎯 Cung cấp cho Data Final:** Tạo ra **3 trường** đặc trưng tâm lý và khối lượng tin tức: `news_sentiment_mean`, `russia_us_conflict_intensity`, `news_volume` (đồng thời làm kho văn bản trích dẫn bằng chứng cho Agent).

| Tên trường thô (Raw Field) | Kiểu dữ liệu | Ý nghĩa chi tiết | Ánh xạ sang trường trong Data Final |
| :--- | :---: | :--- | :--- |
| `id` | `integer` | Khóa chính tự tăng của bài báo trong CSDL. | Định danh bài báo |
| `date` | `string` | Ngày xuất bản bài báo. | Gom nhóm tin tức theo ngày chốt phiên |
| `headline` | `string` | Tiêu đề bài báo tài chính / kinh tế / xung đột địa chính trị. | $\rightarrow$ `news_volume`, tính `russia_us_conflict_intensity` |
| `topic` | `string` | Phân loại chủ đề (`gold_market`, `monetary_policy`, `geopolitics`). | Lọc chủ đề cho hàm `get_top_news()` |
| `risk_score` | `float` | Điểm độ căng thẳng xung đột siêu cường $[0.0, 1.0]$ tính từ từ điển trọng số. | $\rightarrow$ `russia_us_conflict_intensity` (lấy max trong ngày) |
| `tone` | `float` | Điểm sắc thái cảm xúc $[-1.0, 1.0]$ chấm bởi mô hình Deep Learning FinBERT. | $\rightarrow$ `news_sentiment_mean` (lấy trung bình cộng trong ngày) |
| `source` | `string` | Tên miền / cơ quan báo chí xuất bản tin tức. | Bằng chứng trích dẫn nguồn cho Agent |
| `url` | `string` | Đường link URL gốc để kiểm chứng bài viết thực tế. | Bằng chứng trích dẫn link cho Agent & UI |

---

### 📌 2.5. Đồ Thị Tri Thức Ngữ Nghĩa (Knowledge Graph: bảng `kg_nodes` & `kg_edges`)
* **Vị trí lưu trữ:** SQLite `data/raw/market_quotes_raw.sqlite` (bảng `kg_nodes`, `kg_edges`).
* **Định dạng:** Property Graph (Nodes & Directed Weighted Edges) lưu trữ dạng bảng quan hệ SQLite.
* **Quy mô hiện hành:** Đã đồng bộ 196 Nodes, 321 Edges (gồm toàn bộ bài báo và 30 phiên thị trường gần nhất).
* **Ý nghĩa toàn bộ dữ liệu:** Cung cấp mạng lưới liên kết ngữ nghĩa đa tầng (Multi-hop Reasoning) kết nối:  
  $$\text{Date} \xrightarrow{\text{OCCURRED\_ON}} \text{Event/Article} \xrightarrow{\text{MENTIONS}} \text{Entity} \xrightarrow{\text{RELATES\_TO}} \text{Concept} \xrightarrow{\text{IMPACTS}} \text{Target (Gold Return)}$$
  Giúp AI Agent và tầng Context XAI (Member 2) không chỉ trích dẫn văn bản rời rạc mà còn giải thích được **chuỗi nguyên nhân - kết quả** dẫn dắt thị trường.

#### Bảng `kg_nodes` (Các Thực thể & Khái niệm trong đồ thị)
| Tên cột | Kiểu dữ liệu | Ý nghĩa | Ví dụ |
| :--- | :---: | :--- | :--- |
| `id` | `TEXT` (PK) | Mã định danh duy nhất có tiền tố phân loại. | `date:2026-10-04`, `entity:fed`, `concept:monetary_policy`, `event:a1b2c3d4` |
| `label` | `TEXT` | Loại Node trong đồ thị. | `Date`, `Event`, `Entity`, `Concept`, `MarketMetric` |
| `name` | `TEXT` | Tên hiển thị của nút. | `"Federal Reserve (Fed)"`, `"2026-10-04"`, `"Biến động DXY: -0.0035"` |
| `properties` | `TEXT` (JSON) | Thuộc tính mở rộng dạng JSON. | `{"source": "Reuters", "risk_score": 0.8, "tone": -0.45, "url": "..."}` |

#### Bảng `kg_edges` (Các Mối quan hệ định hướng có trọng số)
| Tên cột | Kiểu dữ liệu | Ý nghĩa | Ví dụ |
| :--- | :---: | :--- | :--- |
| `source_id` | `TEXT` (FK) | Nút nguồn của mối quan hệ. | `event:a1b2c3d4`, `date:2026-10-04` |
| `target_id` | `TEXT` (FK) | Nút đích của mối quan hệ. | `entity:fed`, `concept:monetary_policy` |
| `relation` | `TEXT` | Loại quan hệ ngữ nghĩa. | `OCCURRED_ON`, `MENTIONS`, `CLASSIFIED_AS`, `RELATES_TO`, `RECORDED_METRIC`, `IMPACTS` |
| `weight` | `REAL` | Trọng số mối quan hệ $[-1.0, 1.0]$. | `1.0` (quan hệ trực tiếp), `-0.85` (tương quan nghịch DXY $\rightarrow$ Vàng) |
| `properties` | `TEXT` (JSON) | Metadata bổ sung của cạnh. | `{}` |


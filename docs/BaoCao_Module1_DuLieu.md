# MODULE 1 — DỮ LIỆU CHO HỆ THỐNG DỰ BÁO BIẾN ĐỘNG GIÁ VÀNG

> Số liệu trong tài liệu được tính trên Feature Store dựng ngày 24/10/2026 (dữ liệu đến phiên 23/10/2026) và theo mã
> nguồn hiện tại của Module 1.

**Mục lục**

1. [Quy trình thu thập dữ liệu](#1-quy-trình-thu-thập-dữ-liệu)
2. [Định nghĩa các thuộc tính của dữ liệu](#2-định-nghĩa-các-thuộc-tính-của-dữ-liệu)
3. [Phân tích đặc trưng và thách thức của dữ liệu](#3-phân-tích-đặc-trưng-và-thách-thức-của-dữ-liệu)
4. [Quy trình chuẩn hoá, xử lý và lưu trữ dữ liệu](#4-quy-trình-chuẩn-hoá-xử-lý-và-lưu-trữ-dữ-liệu)
5. [Phân chia dữ liệu](#5-phân-chia-dữ-liệu)

---

## 1. Quy trình thu thập dữ liệu

### 1.1. Bài toán và yêu cầu đối với dữ liệu

Hệ thống dự báo **tỷ suất sinh lời của giá vàng ở phiên giao dịch kế tiếp**:

$$y_t = \frac{P_{t+1}}{P_t} - 1$$

trong đó $P_t$ là giá đóng cửa hợp đồng vàng tương lai COMEX ở phiên $t$. Từ đó, dữ liệu phải đáp ứng các yêu cầu:

| Yêu cầu | Nội dung |
|---|---|
| Đa nguồn | Phản ánh nhiều động lực của giá vàng: giá liên thị trường, chính sách tiền tệ, lạm phát, căng thẳng tài chính, rủi ro địa chính trị, lịch sự kiện |
| Point-in-time | Tại thời điểm $t$ chỉ được dùng thông tin đã công bố tính đến $t$ |
| Tần suất | Theo ngày (1 dòng = 1 phiên), do phần lớn chuỗi vĩ mô và GPR chỉ công bố theo ngày hoặc thưa hơn |
| Miễn phí, tái lập được | Dùng nguồn công khai, có script tải lại toàn bộ lịch sử |

### 1.2. Các nguồn dữ liệu

| Nhóm | Nguồn | Dữ liệu | Cách lấy | API key |
|---|---|---|---|---|
| Thị trường | Yahoo Finance | Nến ngày OHLCV: vàng `GC=F`, USD Index `DX-Y.NYB`, VIX `^VIX`, S&P 500 `^GSPC`, dầu WTI `CL=F`, bạc `SI=F`, ETF vàng `GLD` | Thư viện `yfinance`, tải theo lô 7 mã | Không |
| Vĩ mô | FRED (Ngân hàng Dự trữ Liên bang St. Louis) | 13 chuỗi lãi suất, lạm phát, tín dụng, biến động | Thư viện `fredapi` | Có |
| Phiên bản công bố | ALFRED | Ngày công bố đầu tiên của CPI | `fredapi.get_series_all_releases` | Có |
| Địa chính trị | Chỉ số GPR (Caldara & Iacoviello) | GPR tổng, thành phần đe doạ (threat) và hành động (act) | Tải file Excel qua HTTP | Không |
| Lịch sự kiện | FRED Release Calendar; website Cục Dự trữ Liên bang Mỹ | Ngày công bố CPI, bảng lương phi nông nghiệp (NFP), ngày họp FOMC | REST API và bóc tách HTML | Có (CPI, NFP) |
| Sự kiện toàn cầu *(tuỳ chọn)* | GDELT 1.0 Events | Thống kê sự kiện theo ngày | Tải file nén hằng ngày | Không |

GLD không dùng làm đặc trưng. Chuỗi này chỉ dùng để **đối chiếu chất lượng** giá vàng tương lai (xem mục 4.5).
Dữ liệu GDELT mặc định không đưa vào mô hình.

### 1.3. Kiến trúc thu thập

```mermaid
flowchart LR
    subgraph SRC["Nguồn dữ liệu công khai"]
        A["Yahoo Finance<br/>7 mã thị trường"]
        B["FRED<br/>13 chuỗi vĩ mô"]
        C["ALFRED<br/>ngày công bố CPI"]
        D["GPR Index<br/>file Excel"]
        E["Lịch FOMC / CPI / NFP"]
        F["GDELT Events<br/>(tuỳ chọn)"]
    end
    subgraph COL["Bộ thu thập (data_agent)"]
        G["collector.py<br/>retry + cô lập lỗi theo nguồn"]
        H["gdelt_events.py<br/>nạp có tiếp tục khi gián đoạn"]
    end
    DB[("SQLite<br/>market_quotes_raw.sqlite")]
    LOG[("ingest_log<br/>nhật ký nạp")]

    A --> G
    B --> G
    C --> G
    D --> G
    E --> G
    F --> H
    G --> DB
    H --> DB
    G --> LOG
```

### 1.4. Hai chế độ thu thập

| Chế độ | Lệnh | Mục đích |
|---|---|---|
| Nạp lịch sử (backfill) | `python -m scripts.backfill --start 2003-01-01` | Tải toàn bộ lịch sử và dựng Feature Store |
| Cập nhật hằng ngày | `python -m data_agent.scheduler` | Chạy lúc **17:30 giờ New York**, thứ Hai đến thứ Sáu; tải lại cửa sổ 10 ngày gần nhất để bù dữ liệu công bố trễ |

```mermaid
sequenceDiagram
    autonumber
    participant S as Scheduler
    participant C as Collector
    participant API as Nguồn dữ liệu
    participant DB as SQLite
    participant B as Feature Builder
    participant Q as Quality Gate
    participant FS as Feature Store

    S->>C: Kích hoạt lúc 17:30 New York
    loop Từng nguồn độc lập
        C->>API: Yêu cầu dữ liệu
        alt Thành công
            API-->>C: Dữ liệu
            C->>DB: Ghi INSERT OR REPLACE
            C->>DB: Ghi ingest_log (thành công)
        else Lỗi sau 3 lần thử
            C->>DB: Ghi ingest_log (lỗi)
            Note over C,DB: Giữ dữ liệu cũ, các nguồn khác vẫn chạy
        end
    end
    S->>B: Dựng lại ma trận đặc trưng
    B->>DB: Đọc dữ liệu thô
    B->>Q: Kiểm tra chất lượng
    alt Đạt
        Q->>FS: Ghi bản mới
    else Không đạt
        Q-->>S: Từ chối, giữ bản cũ
    end
```

### 1.5. Cơ chế đảm bảo độ tin cậy khi thu thập

- **Thử lại có giãn cách:** mỗi hàm tải được thử tối đa 3 lần, thời gian chờ tăng theo cấp số nhân (2 giây, 4 giây).
- **Cô lập lỗi theo nguồn:** một nguồn lỗi không làm dừng các nguồn còn lại.
- **Ghi idempotent:** khoá chính theo (ngày, mã) và `INSERT OR REPLACE`, nên chạy lại không tạo bản ghi trùng.
- **Nhật ký nạp:** bảng `ingest_log` lưu thời điểm, nguồn, số dòng, trạng thái và thông báo lỗi.
- **Lọc lịch FOMC:** chỉ lấy các cuộc họp có trong lịch định trước; họp bất thường bị loại vì không biết trước được.

### 1.6. Khối lượng dữ liệu thu được

| Bảng | Số dòng | Khoảng thời gian |
|---|---:|---|
| `raw_market_quotes` | 41.456 | 02/01/2003 – 23/10/2026 (GLD từ 11/2004) |
| `raw_macro` | 64.777 | 2003 – 10/2026 |
| `raw_gpr` | 15.267 | 01/01/1985 – 19/10/2026 |
| `raw_macro_vintage` | 956 | Các lần công bố đầu tiên của CPI |
| `event_calendar` | 799 | FOMC 200, CPI 305, NFP 294 |
| `gdelt_events_daily` | 3.197 | 01/01/2018 – 23/10/2026 |

---

## 2. Định nghĩa các thuộc tính của dữ liệu

Dữ liệu được tổ chức thành ba lớp: **dữ liệu thô** (SQLite) → **bảng sạch căn theo phiên** (trong bộ nhớ) →
**Feature Store** (Parquet).

### 2.1. Thuộc tính của dữ liệu thô

```mermaid
erDiagram
    raw_market_quotes {
        TEXT date PK
        TEXT asset PK
        REAL open
        REAL high
        REAL low
        REAL close
        REAL volume
        TEXT ingested_at
    }
    raw_macro {
        TEXT date PK
        TEXT series PK
        REAL value
        TEXT ingested_at
    }
    raw_macro_vintage {
        TEXT series PK
        TEXT date PK
        TEXT realtime_start PK
        REAL value
        TEXT ingested_at
    }
    raw_gpr {
        TEXT date PK
        REAL gprd
        REAL gprd_threat
        REAL gprd_act
        TEXT ingested_at
    }
    event_calendar {
        TEXT date PK
        TEXT event PK
        TEXT ingested_at
    }
    gdelt_events_daily {
        TEXT date PK
        INTEGER n_events
        INTEGER n_mentions
        REAL tone_mean
        REAL goldstein_mean
        REAL conflict_share
    }
    ingest_log {
        INTEGER id PK
        TEXT run_ts
        TEXT source
        TEXT table_name
        INTEGER rows
        INTEGER ok
        TEXT error
    }
    unmatured_predictions {
        TEXT prediction_id PK
        TEXT ts_prediction_utc
        TEXT ts_maturity_utc
        REAL base_price
        REAL predicted_return
        REAL actual_return
        INTEGER is_matured
    }
    raw_macro ||--o{ raw_macro_vintage : "cùng chuỗi và ngày quan sát"
```

**Dữ liệu thị trường (`raw_market_quotes`)**

| Thuộc tính | Kiểu | Ý nghĩa |
|---|---|---|
| `date` | chuỗi YYYY-MM-DD | Ngày giao dịch |
| `asset` | chuỗi | `gold`, `dxy`, `vix`, `sp500`, `oil`, `silver`, `gld` |
| `open`, `high`, `low`, `close` | số thực | Giá mở, cao, thấp, đóng cửa (không điều chỉnh) |
| `volume` | số thực | Khối lượng giao dịch |

**Chuỗi vĩ mô (`raw_macro`, dạng dài)**

| `series` | Mã FRED | Ý nghĩa | Đơn vị | Tần suất | Số quan sát |
|---|---|---|---|---|---:|
| `us10y` | DGS10 | Lợi suất trái phiếu Mỹ 10 năm | % | Ngày | 5.956 |
| `us02y` | DGS2 | Lợi suất trái phiếu Mỹ 2 năm | % | Ngày | 5.956 |
| `tips_real_yield` | DFII10 | Lợi suất thực TIPS 10 năm | % | Ngày | 5.956 |
| `breakeven_10y` | T10YIE | Lạm phát hoà vốn 10 năm | % | Ngày | 5.957 |
| `t5yifr` | T5YIFR | Kỳ vọng lạm phát 5 năm sau 5 năm | % | Ngày | 5.957 |
| `dff` | DFF | Lãi suất quỹ liên bang hiệu dụng | % | Ngày | 8.696 |
| `fed_funds_rate` | FEDFUNDS | Lãi suất quỹ liên bang (dự phòng) | % | Tháng | 285 |
| `cpi` | CPIAUCSL | Chỉ số giá tiêu dùng | Điểm | Tháng | 284 |
| `credit_spread_baa10y` | BAA10Y | Chênh lệch lợi suất trái phiếu BAA và 10 năm | điểm % | Ngày | 5.951 |
| `financial_stress_index` | STLFSI4 | Chỉ số căng thẳng tài chính | Chỉ số | Tuần | 1.242 |
| `gvz` | GVZCLS | Biến động hàm ý của vàng (từ 06/2008) | Điểm | Ngày | 4.629 |
| `usd_broad` | DTWEXBGS | USD trọng số thương mại rộng (từ 2006) | Chỉ số | Ngày | 5.212 |
| `epu_daily` | USEPUINDXD | Bất định chính sách kinh tế (tuỳ chọn) | Chỉ số | Ngày | 8.696 |

### 2.2. Cấu trúc Feature Store

Feature Store có **5.952 dòng × 48 cột** (14/02/2003 – 23/10/2026):

| Loại cột | Số lượng | Tên | Dùng để train |
|---|---:|---|:---:|
| Định danh thời gian | 2 | `date`, `timestamp_utc` (17:00 New York quy đổi UTC) | Không |
| Giá tham chiếu | 1 | `gold_close` | Không |
| Biến mục tiêu | 1 | `target_return_next_24h` | Nhãn |
| **Đặc trưng mô hình** | **39** | Bảng 2.3 | **Có** |
| Cột bằng chứng | 5 | `dxy_level`, `sp500_level`, `oil_level`, `us10y_level`, `gold_sma_50_level` | Không |

```mermaid
mindmap
  root((39 đặc trưng))
    Giá vàng - 11
      Lợi suất và động lượng
      Xu hướng so với SMA
      Biến động
      RSI và MACD
    USD - 4
      DXY
      USD thương mại rộng
    Tài sản liên thị trường - 7
      VIX và GVZ
      S&P 500
      Dầu và bạc
    Lãi suất và vĩ mô - 10
      Lợi suất danh nghĩa và thực
      Lạm phát
      Tín dụng và căng thẳng tài chính
    Lịch sự kiện - 4
      FOMC
      CPI
      NFP
    Địa chính trị - 3
      GPR tổng
      Đe doạ
      Hành động
```

### 2.3. Định nghĩa 39 đặc trưng

Ký hiệu: $P_t$ là giá đóng cửa tại phiên $t$. Cột **Dạng**: **D** = đã biến đổi (tỷ suất, thay đổi, dao động,
chuẩn hoá); **M** = giữ ở dạng mức.

| # | Tên | Định nghĩa | Ý nghĩa | Dạng |
|---:|---|---|---|:---:|
| | **Giá vàng** | | | |
| 1 | `gold_return_24h` | $P_t/P_{t-1}-1$ | Lợi suất phiên hiện tại | D |
| 2 | `gold_momentum_7d` | $P_t/P_{t-5}-1$ | Động lượng 1 tuần | D |
| 3 | `gold_momentum_20d` | $P_t/P_{t-20}-1$ | Động lượng 1 tháng | D |
| 4 | `gold_volatility_30d` | Độ lệch chuẩn 30 phiên của $\ln(P_t/P_{t-1})$ | Biến động thực | D |
| 5 | `gold_rsi_14` | RSI 14 phiên (làm trơn Wilder) | Quá mua / quá bán | D |
| 6 | `gold_macd_diff` | MACD(12,26) trừ đường tín hiệu EMA 9 | Gia tốc xu hướng (đơn vị USD) | D |
| 7 | `gold_dist_sma_20` | $P_t/SMA_{20}-1$ | Khoảng cách tới trung bình ngắn hạn | D |
| 8 | `gold_dist_sma_50` | $P_t/SMA_{50}-1$ | Khoảng cách tới trung bình trung hạn | D |
| 9 | `gold_sma_20_50_spread` | $SMA_{20}/SMA_{50}-1$ | Trạng thái xu hướng | D |
| 10 | `gold_bb_width_20` | $4\sigma_{20}/SMA_{20}$ | Độ rộng dải Bollinger | D |
| 11 | `gold_atr_14_pct` | ATR 14 phiên chia $P_t$ | Biên độ dao động tương đối | D |
| | **USD** | | | |
| 12 | `dxy_return_24h` | Thay đổi % của DXY | Sức mạnh USD trong ngày | D |
| 13 | `dxy_momentum_7d` | Thay đổi % của DXY trong 5 phiên | Xu hướng USD | D |
| 14 | `dxy_volatility_14d` | Độ lệch chuẩn 14 phiên của `dxy_return_24h` | Biến động USD | D |
| 15 | `usd_broad_return_24h` | Thay đổi % của chỉ số USD rộng | USD trên rổ tiền rộng | D |
| | **Liên thị trường** | | | |
| 16 | `vix_change_24h` | Thay đổi % của VIX | Thay đổi tâm lý lo ngại | D |
| 17 | `vix_level` | Giá trị VIX | Mức độ lo ngại | M |
| 18 | `gvz_change_24h` | Thay đổi % của GVZ | Kỳ vọng biến động giá vàng | D |
| 19 | `sp500_return_24h` | Thay đổi % của S&P 500 | Khẩu vị rủi ro | D |
| 20 | `oil_return_24h` | Thay đổi % của dầu WTI | Áp lực năng lượng | D |
| 21 | `silver_return_24h` | Thay đổi % của bạc | Nhóm kim loại quý | D |
| 22 | `gold_silver_ratio` | Giá vàng / giá bạc | Định giá tương đối | M |
| | **Lãi suất và vĩ mô** | | | |
| 23 | `us10y_yield_change_24h` | Sai phân 1 phiên của lợi suất 10 năm | Thay đổi lãi suất dài hạn | D |
| 24 | `us02y_change_5d` | Sai phân 5 phiên của lợi suất 2 năm | Kỳ vọng chính sách | D |
| 25 | `tips_real_yield` | Lợi suất thực 10 năm | Chi phí cơ hội giữ vàng | M |
| 26 | `yield_curve_slope` | Lợi suất 10 năm trừ 2 năm | Độ dốc đường cong | M |
| 27 | `fed_funds_rate` | Lãi suất quỹ liên bang | Chính sách tiền tệ | M |
| 28 | `cpi_yoy_latest` | Thay đổi % của CPI qua 252 phiên | Lạm phát năm (xấp xỉ) | M |
| 29 | `breakeven_10y` | Lạm phát hoà vốn 10 năm | Kỳ vọng lạm phát | M |
| 30 | `t5yifr_change_5d` | Sai phân 5 phiên của T5YIFR | Thay đổi kỳ vọng lạm phát dài hạn | D |
| 31 | `credit_spread_baa10y` | Chênh lệch tín dụng | Rủi ro tín dụng | M |
| 32 | `financial_stress_index` | STLFSI4 | Căng thẳng hệ thống | M |
| | **Lịch sự kiện** | | | |
| 33 | `is_fomc_day` | 1 nếu là ngày quyết định FOMC | Sự kiện chính sách | D |
| 34 | `is_cpi_day` | 1 nếu là ngày công bố CPI | Sự kiện lạm phát | D |
| 35 | `is_nfp_day` | 1 nếu là ngày công bố NFP | Sự kiện lao động | D |
| 36 | `days_to_next_event` | Số ngày tới sự kiện kế tiếp, tối đa 30 | Độ gần sự kiện | D |
| | **Địa chính trị** | | | |
| 37 | `geopolitical_risk_score` | GPR chuẩn hoá min–max mở rộng, $[0,1]$ | Rủi ro địa chính trị | D |
| 38 | `gpr_threat_score` | Thành phần đe doạ, chuẩn hoá tương tự | Rủi ro tiềm tàng | D |
| 39 | `gpr_act_score` | Thành phần hành động, chuẩn hoá tương tự | Sự kiện đã xảy ra | D |

---

## 3. Phân tích đặc trưng và thách thức của dữ liệu

### 3.1. Đặc trưng của biến mục tiêu

| Thống kê (5.951 phiên có nhãn) | Giá trị |
|---|---:|
| Trung bình | 0,0475% / phiên |
| Độ lệch chuẩn | 1,15% |
| Nhỏ nhất / lớn nhất | −10,78% / +9,03% |
| Độ lệch (skewness) | −0,36 |
| Độ nhọn vượt chuẩn (excess kurtosis) | 5,67 |
| Tỷ lệ phiên tăng | 52,78% |
| Số phiên lệch trên 3 độ lệch chuẩn | 79 (phân phối chuẩn kỳ vọng khoảng 16) |
| Tự tương quan bậc 1 của lợi suất | −0,012 |
| Tự tương quan của trị tuyệt đối lợi suất, bậc 1 / bậc 5 | 0,100 / 0,145 |

Các nhận xét chính:

1. **Tỷ lệ tín hiệu trên nhiễu rất thấp.** Trung bình (0,05%) nhỏ hơn độ lệch chuẩn (1,15%) khoảng 24 lần.
2. **Đuôi dày.** Số phiên biến động cực đoan nhiều gấp khoảng 5 lần so với phân phối chuẩn. Hàm mất mát bình phương
   dễ bị các phiên này chi phối.
3. **Lợi suất gần như không tự tương quan**, nên lợi suất quá khứ đơn thuần mang rất ít thông tin dự báo.
4. **Biến động có tính cụm.** Trị tuyệt đối của lợi suất tự tương quan dương, tức là độ biến động dễ dự báo hơn
   chiều tăng giảm.
5. **Mốc so sánh không phải 50%.** Dự báo "luôn tăng" đã đúng 52,78% số phiên.

### 3.2. Tính không dừng và thay đổi chế độ thị trường

| Giai đoạn | Số phiên | Lợi suất TB/phiên | Độ lệch chuẩn | Tỷ lệ tăng | Giá vàng đầu → cuối (USD/oz) | Lợi suất thực TB | VIX TB | Lãi suất Fed TB |
|---|---:|---:|---:|---:|---|---:|---:|---:|
| 2003–2008 | 1.472 | 0,070% | 1,28% | 52,9% | 352 → 884 | 2,01% | 18,7 | 2,97% |
| 2009–2012 | 1.006 | 0,072% | 1,20% | 56,3% | 879 → 1.675 | 0,72% | 24,0 | 0,15% |
| 2013–2018 | 1.507 | −0,014% | 0,96% | 48,2% | 1.688 → 1.278 | 0,42% | 14,8 | 0,59% |
| 2019–2021 | 757 | 0,050% | 1,05% | 55,2% | 1.281 → 1.829 | −0,37% | 21,4 | 0,87% |
| 2022–10/2026 | 1.210 | 0,074% | 1,22% | 53,9% | 1.800 → 4.008 | 1,62% | 19,1 | 3,96% |

Xu hướng, mức biến động và môi trường lãi suất thay đổi rõ rệt giữa các giai đoạn. Đây là cơ sở để hệ thống áp dụng
**học liên tục (Continual Learning)** và giám sát trôi dạt (drift).

So sánh trung bình giữa nửa đầu và nửa sau của chuỗi cho thấy các biến ở dạng mức không dừng:

| Biến | TB nửa đầu | TB nửa sau | Tự tương quan bậc 1 |
|---|---:|---:|---:|
| Giá vàng | 966 | 1.964 | 0,9997 |
| DXY | 82,9 | 98,4 | 0,9989 |
| Tỷ số vàng/bạc | 59,6 | 79,8 | 0,9973 |
| Độ dốc đường cong lợi suất | 1,61 | 0,48 | 0,9992 |
| Lợi suất thực | 1,28 | 0,74 | 0,9987 |
| Lợi suất vàng 24h | ≈ 0 | ≈ 0 | −0,011 |

Vì vậy giá thô không được dùng làm đặc trưng. Còn **9 đặc trưng dạng mức** (`vix_level`, `gold_silver_ratio`,
`tips_real_yield`, `yield_curve_slope`, `fed_funds_rate`, `cpi_yoy_latest`, `breakeven_10y`,
`credit_spread_baa10y`, `financial_stress_index`) mang ý nghĩa kinh tế ở mức tuyệt đối nhưng có rủi ro trôi phân
phối. `gold_macd_diff` tính bằng USD nên biên độ cũng lớn dần theo mức giá.

### 3.3. Mức độ liên hệ giữa đặc trưng và mục tiêu

| Đặc trưng (8 tương quan lớn nhất) | Tương quan Pearson với $y_t$ |
|---|---:|
| `vix_change_24h` | −0,060 |
| `dxy_return_24h` | −0,051 |
| `sp500_return_24h` | +0,048 |
| `tips_real_yield` | +0,033 |
| `gold_dist_sma_50` | −0,032 |
| `gpr_threat_score` | −0,030 |
| `gold_sma_20_50_spread` | −0,026 |
| `geopolitical_risk_score` | −0,026 |

Trị tuyệt đối lớn nhất là 0,060, trung vị là 0,012. Với cỡ mẫu này, ngưỡng nhiễu xấp xỉ $\pm 2/\sqrt{n} = 0{,}026$,
nên phần lớn đặc trưng không khác 0 một cách đáng kể. Ba giá trị lớn nhất cần được đọc cùng thách thức về lệch giờ
chốt giá ở mục 3.8.

### 3.4. Đa cộng tuyến

Có 10 cặp đặc trưng có $|r| > 0{,}8$:

| Cặp đặc trưng | $\lvert r \rvert$ |
|---|---:|
| `geopolitical_risk_score` – `gpr_threat_score` | 0,889 |
| `gold_rsi_14` – `gold_dist_sma_20` | 0,889 |
| `gold_rsi_14` – `gold_dist_sma_50` | 0,879 |
| `gold_momentum_20d` – `gold_dist_sma_50` | 0,869 |
| `gold_volatility_30d` – `gold_atr_14_pct` | 0,851 |
| `credit_spread_baa10y` – `financial_stress_index` | 0,824 |

Hệ quả: giá trị đóng góp (SHAP) bị chia giữa các đặc trưng tương quan. Do đó phần giải thích nên **gộp theo khái
niệm thị trường** thay vì xem từng đặc trưng riêng lẻ.

### 3.5. Dữ liệu thiếu

| Đặc trưng | Tỷ lệ thiếu | Có dữ liệu từ | Nguyên nhân |
|---|---:|---|---|
| `gvz_change_24h` | 22,28% | 05/06/2008 | Chỉ số GVZ ra đời muộn |
| `usd_broad_return_24h` | 12,06% | 04/01/2006 | Chuỗi FRED bắt đầu muộn |
| `cpi_yoy_latest` | 4,30% | 26/02/2004 | Cần đủ 252 phiên để tính thay đổi năm |
| `gold_dist_sma_50`, `gold_sma_20_50_spread` | 0,32% | 14/03/2003 | Cần đủ 50 phiên |

Số dòng đầy đủ cả 39 đặc trưng và nhãn là **4.625 / 5.952**. Phần thiếu chủ yếu mang tính **cấu trúc** (nguồn chưa tồn
tại), không phải lỗi ngẫu nhiên, nên không được điền bằng giá trị tương lai.

Ở dữ liệu thô, so với lịch giao dịch vàng, các tài sản khác chỉ thiếu từ 2 đến 5 phiên do lệch lịch nghỉ lễ
(GLD thiếu 476 phiên, chủ yếu vì ra đời từ 11/2004).

### 3.6. Giá trị cực đoan

| Biến | Giá trị cực đoan | Ngày |
|---|---:|---|
| `oil_return_24h` | −306% | 20/04/2020 (giá dầu WTI âm, −37,63 USD) |
| `vix_change_24h` | +116% | 05/02/2018 |
| `silver_return_24h` | −31,4% | 30/01/2026 |
| `gold_return_24h` | −10,8% / +9,0% | 30/01/2026 và 17/09/2008 |
| `financial_stress_index` | 9,67 (trung bình ≈ −0,05) | 17/10/2008 |

Đây là các sự kiện cần được giữ lại nếu là dữ liệu thật, nhưng cần xử lý ở tầng mô hình (hàm mất mát bền vững, cắt
ngưỡng sau chuẩn hoá). Riêng trường hợp giá dầu âm làm công thức thay đổi phần trăm mất ý nghĩa kinh tế.

### 3.7. Chất lượng của nguồn giá

- **Nối hợp đồng tương lai:** `GC=F` là chuỗi hợp đồng liên tục không điều chỉnh, nên xuất hiện bước nhảy giá khi
  chuyển hợp đồng. Đối chiếu với ETF GLD (tương quan lợi suất 0,888) có **14 phiên lệch trên 3%**.
- **Nến không đầy đủ:** 722 phiên (12%) có giá cao nhất bằng giá thấp nhất, tập trung giai đoạn 2003–2007; 194 phiên
  có khối lượng bằng 0. Điều này ảnh hưởng độ chính xác của `gold_atr_14_pct` ở giai đoạn đầu.
- **Giá lặp:** 34 phiên có giá đóng cửa trùng phiên trước.

### 3.8. Tổng hợp thách thức

| # | Thách thức | Mô tả | Biện pháp hiện có | Tồn tại / hướng cải thiện |
|---:|---|---|---|---|
| 1 | Rò rỉ do độ trễ công bố | Dữ liệu vĩ mô công bố sau ngày tham chiếu (CPI trễ trung vị 44 ngày, từ 37 đến 59 ngày) | Dịch theo ngày khả dụng; CPI dùng ngày công bố thật | Đã xử lý về mặt thời điểm |
| 2 | **Lệch giờ chốt giá giữa các thị trường** | Giá thanh toán vàng COMEX chốt khoảng 13:30 giờ New York, trong khi S&P 500, VIX, DXY chốt muộn hơn trong cùng ngày | Chưa dịch trễ các chuỗi thị trường | Xem phân tích bên dưới |
| 3 | Dữ liệu được hiệu đính | CPI, STLFSI4, GPR được tính lại lịch sử; hệ thống lưu giá trị hiện hành | CPI đã dùng đúng ngày công bố | Dùng giá trị của lần công bố đầu tiên (vintage) |
| 4 | Lệch lịch nghỉ lễ | Các thị trường nghỉ khác ngày | Neo theo lịch vàng, điền tiếp tối đa 3 phiên | — |
| 5 | Tần suất không đồng nhất | Ngày, tuần, tháng | Ghép theo thời điểm khả dụng, có giới hạn độ cũ | Chuỗi tháng thay đổi dạng bậc thang |
| 6 | Bước nhảy khi nối hợp đồng | Ảnh hưởng cả nhãn và đặc trưng giá | Cảnh báo khi lệch GLD trên 3% | Dùng chuỗi đã điều chỉnh hoặc giá giao ngay |
| 7 | Nhiễu cao, đuôi dày | Khó dự báo chiều giá | Dùng đặc trưng dừng | Đánh giá so với mốc "luôn tăng" và trung bình lịch sử |
| 8 | Thay đổi chế độ thị trường | Phân phối trôi theo thời gian | — | Học liên tục và giám sát drift (Module 3) |
| 9 | Nguồn miễn phí không có cam kết dịch vụ | Lỗi mạng, giới hạn truy cập, thay đổi định dạng | Thử lại, cô lập lỗi, giữ bản cũ | Thêm nguồn dự phòng |

**Phân tích thách thức số 2.** So sánh tương quan với mục tiêu khi dùng giá trị cùng phiên và giá trị trễ một phiên:

| Đặc trưng | Dùng giá trị phiên $t$ | Dùng giá trị phiên $t-1$ |
|---|---:|---:|
| `vix_change_24h` | −0,060 | +0,006 |
| `dxy_return_24h` | −0,051 | +0,013 |
| `sp500_return_24h` | +0,048 | +0,008 |

Ba tương quan mạnh nhất đều giảm về mức nhiễu khi trễ một phiên. Kết quả này phù hợp với giả thuyết rằng các chuỗi
thị trường phiên $t$ chứa thông tin phát sinh **sau** thời điểm chốt $P_t$, tức đã bao gồm một phần của $y_t$. Nếu
đúng, đây là rò rỉ thời gian và hiệu năng đo được sẽ cao hơn thực tế. Cần xác minh giờ chốt của dữ liệu `GC=F` từ
Yahoo Finance; biện pháp an toàn là dịch trễ một phiên đối với các chuỗi thị trường, hoặc dùng nguồn giá vàng chốt
cùng thời điểm.

---

## 4. Quy trình chuẩn hoá, xử lý và lưu trữ dữ liệu

### 4.1. Tổng quan quy trình

```mermaid
flowchart TD
    R[("1. Lớp thô<br/>SQLite")] --> A["2. Neo theo lịch giao dịch vàng<br/>chuyển dạng dài sang dạng rộng"]
    A --> B["3. Căn chỉnh point-in-time<br/>dịch độ trễ công bố, ghép lùi có giới hạn độ cũ"]
    B --> C["4. Xử lý thiếu<br/>ffill tối đa 3 phiên, không bfill"]
    C --> P["Bảng sạch theo phiên<br/>5.982 dòng"]
    P --> D["5. Tạo đặc trưng<br/>vàng, liên thị trường, vĩ mô, lịch, GPR"]
    D --> E["6. Gắn nhãn và cột bằng chứng<br/>bỏ 30 phiên khởi động"]
    E --> G{"7. Quality Gate"}
    G -- "Đạt" --> W[("8. Feature Store<br/>Parquet + CSV + manifest + phiên bản")]
    G -- "Không đạt" --> K["Giữ nguyên bản cũ<br/>ghi log lỗi"]
    W --> M2["Module 2: huấn luyện và XAI"]
    W --> UI["Agent, API, Dashboard"]
```

### 4.2. Chuẩn hoá định dạng

| Hạng mục | Quy tắc |
|---|---|
| Định dạng ngày | `YYYY-MM-DD` ở lớp thô |
| Thời gian chốt phiên | 17:00 New York, lưu dạng UTC trong `timestamp_utc` (tự xử lý giờ mùa hè) |
| Tên cột | `snake_case` tiếng Anh |
| Dạng bảng | Dữ liệu thị trường từ dạng dài (ngày, mã) chuyển sang dạng rộng (`gold_close`, `dxy_close`, …) |
| Giá | Không điều chỉnh (`auto_adjust=False`) |
| Xuất cho Module 2 | `timestamp_utc` → `timestamp`, `gold_close` → `gold_price`, `target_return_next_24h` → `target_return` |

### 4.3. Căn chỉnh point-in-time

**Bước 1 – Neo lịch.** Chỉ giữ các ngày có giá vàng. Mọi chuỗi khác được ghép vào lịch này.

**Bước 2 – Xác định ngày khả dụng.**

$$d_{\text{khả dụng}} = d_{\text{quan sát}} + \text{độ trễ công bố}$$

| Chuỗi | Độ trễ áp dụng | Giới hạn độ cũ (tolerance) |
|---|---|---|
| Chuỗi FRED theo ngày | 1 ngày | 7 ngày |
| Chỉ số căng thẳng tài chính (tuần) | 7 ngày | 21 ngày |
| Lãi suất Fed theo tháng (dự phòng) | 30 ngày | 45 ngày |
| CPI | Ngày công bố thật từ ALFRED; dự phòng 45 ngày | 60 ngày |
| GPR | 1 ngày | 7 ngày |
| GDELT (tuỳ chọn) | 1 ngày | 7 ngày |
| Lịch sự kiện | Biết trước | Ngoài phạm vi lịch thì để trống |

**Bước 3 – Ghép lùi (`merge_asof`, hướng backward).** Mỗi phiên chỉ nhận quan sát gần nhất đã khả dụng. Quan sát quá
cũ so với giới hạn được để trống, giúp phát hiện nguồn ngừng cập nhật thay vì kéo dài giá trị vô thời hạn.

```mermaid
sequenceDiagram
    participant Ref as Kỳ tham chiếu CPI
    participant Pub as Ngày công bố
    participant Day as Phiên giao dịch t
    Ref->>Pub: CPI tháng m được tính
    Note over Ref,Pub: Khoảng trễ trung vị 44 ngày tính từ đầu tháng m
    alt t trước ngày công bố
        Day->>Day: Chỉ thấy CPI tháng trước đó
    else t từ ngày công bố trở đi
        Pub-->>Day: Được dùng CPI tháng m
    end
```

### 4.4. Xử lý dữ liệu thiếu và biến đổi đặc trưng

**Xử lý thiếu**

- Giá các tài sản lệch lịch nghỉ lễ: điền tiếp (`ffill`) tối đa **3 phiên**.
- **Không** dùng `bfill` hoặc nội suy, vì cả hai đều đưa giá trị tương lai về quá khứ.
- Giá trị thiếu do cấu trúc được giữ là `NaN`; mô hình dạng cây xử lý được trực tiếp.

**Biến đổi để đạt tính dừng**

| Kỹ thuật | Áp dụng cho |
|---|---|
| Tỷ suất thay đổi | Giá vàng, DXY, S&P 500, dầu, bạc, VIX, GVZ, USD rộng |
| Sai phân (điểm %) | Lợi suất 10 năm, 2 năm, kỳ vọng lạm phát 5y5y (lãi suất có thể gần 0 hoặc âm nên không dùng tỷ lệ) |
| Tỷ lệ so với trung bình trượt | Khoảng cách SMA, độ rộng Bollinger |
| Chuẩn hoá theo giá | ATR |
| Chỉ báo bị chặn | RSI |
| Độ lệch chuẩn trượt | Biến động vàng, DXY |

**Chuẩn hoá chỉ số GPR** bằng min–max trên cửa sổ mở rộng, chỉ dùng quá khứ:

$$GPR^{*}_t = \frac{GPR_t - \min_{s \le t} GPR_s}{\max_{s \le t} GPR_s - \min_{s \le t} GPR_s}$$

Nếu dùng min–max trên toàn bộ chuỗi, giá trị cực đại trong tương lai sẽ quyết định thang đo của quá khứ.

**Không chuẩn hoá toàn cục** (z-score, min–max trên cả tập) tại Module 1. Việc co giãn phụ thuộc mô hình và phải được
ước lượng riêng trên tập huấn luyện của từng lần chia, nên được thực hiện ở tầng mô hình.

### 4.5. Kiểm soát chất lượng (Quality Gate)

```mermaid
flowchart TD
    S["Ma trận đặc trưng mới"] --> C1{"Ngày tăng dần,<br/>không trùng?"}
    C1 -- Không --> F["TỪ CHỐI xuất bản"]
    C1 -- Có --> C2{"Không có giá trị vô cực?"}
    C2 -- Không --> F
    C2 -- Có --> C3{"1.000 phiên gần nhất:<br/>mỗi đặc trưng thiếu không quá 10%?"}
    C3 -- Không --> F
    C3 -- Có --> C4{"Phiên mới nhất đủ<br/>các cột bắt buộc?"}
    C4 -- Không --> F
    C4 -- Có --> C5{"Không có lợi suất vàng<br/>vượt 20%/phiên?"}
    C5 -- Không --> F
    C5 -- Có --> C6{"GC=F lệch GLD trên 3%?"}
    C6 -- Có --> W["Ghi cảnh báo"]
    C6 -- Không --> P["XUẤT BẢN"]
    W --> P
    F --> O["Giữ bản Feature Store cũ"]
```

Sáu cột bắt buộc ở phiên mới nhất: `gold_close`, `dxy_return_24h`, `vix_change_24h`, `tips_real_yield`,
`us10y_yield_change_24h`, `geopolitical_risk_score`. Ngoài ra, ở bước báo cáo sau khi nạp, hệ thống kiểm tra thêm
miền giá trị (giá vàng, VIX, lợi suất 10 năm) và độ tươi của dữ liệu (không quá 5 ngày).

**Kiểm thử chống rò rỉ.** Bộ kiểm thử tự động thay đổi toàn bộ dữ liệu sau một mốc thời gian rồi dựng lại ma trận;
mọi đặc trưng trước mốc phải giữ nguyên. Kiểm thử này xác nhận **công thức** không nhìn về tương lai; nó không phát
hiện được sai lệch về mốc giờ của dữ liệu nguồn (mục 3.8).

### 4.6. Lưu trữ dữ liệu

Hệ thống dùng mô hình lưu trữ hai tầng, tách dữ liệu thô khỏi dữ liệu phục vụ mô hình.

```mermaid
flowchart LR
    subgraph T1["Tầng 1 - Dữ liệu thô (SQLite)"]
        direction TB
        T1a["Bảng raw_*<br/>giá, vĩ mô, vintage, GPR"]
        T1b["event_calendar, gdelt_events_daily"]
        T1c["ingest_log, unmatured_predictions"]
    end
    subgraph T2["Tầng 2 - Feature Store (file)"]
        direction TB
        T2a["features_point_in_time.parquet"]
        T2b["features_point_in_time.csv"]
        T2c["features_manifest.json"]
        T2d["versions/ - 10 bản gần nhất"]
    end
    T1 -->|"làm sạch + tạo đặc trưng + Quality Gate"| T2
    T2 -->|"export đổi tên cột"| X["features_for_m2.parquet"]
```

| Tiêu chí | Tầng 1: SQLite | Tầng 2: Parquet |
|---|---|---|
| Vai trò | Lưu đúng dữ liệu nhận được, cho phép dựng lại đặc trưng mà không tải lại | Cung cấp ma trận sẵn dùng cho huấn luyện và suy luận |
| Lý do chọn | Không cần máy chủ, có khoá chính, ghi đè idempotent | Lưu theo cột, giữ kiểu dữ liệu, đọc nhanh, gọn (khoảng 1,8 MB so với 4,7 MB của CSV) |
| Cập nhật | `INSERT OR REPLACE` theo khoá | Dựng lại toàn bộ, chỉ ghi khi đạt Quality Gate |
| Truy vết | Cột `ingested_at`, bảng `ingest_log` | Mã băm nội dung, mã phiên bản mã nguồn, kết quả kiểm tra trong manifest |
| Dung lượng | Khoảng 12 MB | Khoảng 1,8 MB |

Tệp `features_manifest.json` ghi: danh sách đặc trưng dùng để huấn luyện, cột bằng chứng, số dòng, khoảng thời gian,
mã băm nội dung, mã commit, tỷ lệ thiếu và kết quả Quality Gate. Module 2 lấy **danh sách đặc trưng từ tệp này**
để không vô tình đưa cột bằng chứng vào huấn luyện.

---

## 5. Phân chia dữ liệu

### 5.1. Nguyên tắc

Dữ liệu chuỗi thời gian **không được xáo trộn ngẫu nhiên**. K-fold ngẫu nhiên cho phép mô hình học từ tương lai để dự
đoán quá khứ. Quy tắc chung của hệ thống:

1. Tập huấn luyện luôn nằm trước tập kiểm tra theo thời gian.
2. Mọi tham số tiền xử lý chỉ được ước lượng trên tập huấn luyện.
3. Nhãn chỉ được dùng để học sau khi đã đáo hạn.

Module 1 cung cấp chuỗi dữ liệu liên tục kèm nhãn; việc chia tập được thực hiện ở Module 2 (huấn luyện theo lô) và
Module 3 (học trực tuyến).

### 5.2. Chia theo cửa sổ mở rộng (Walk-forward) — Module 2

Module 2 dùng `TimeSeriesSplit` với **5 fold**: tập huấn luyện mở rộng dần, tập kiểm tra là khối liền sau. Bảng dưới
là các mốc khi áp dụng cấu hình này lên 5.951 phiên có nhãn hiện tại:

| Fold | Huấn luyện | Số dòng | Kiểm tra | Số dòng | Tỷ lệ tăng (kiểm tra) | Độ lệch chuẩn (kiểm tra) |
|---:|---|---:|---|---:|---:|---:|
| 1 | 14/02/2003 – 12/02/2007 | 996 | 13/02/2007 – 18/01/2011 | 991 | 55,1% | 1,40% |
| 2 | 14/02/2003 – 18/01/2011 | 1.987 | 19/01/2011 – 24/12/2014 | 991 | 50,4% | 1,18% |
| 3 | 14/02/2003 – 24/12/2014 | 2.978 | 26/12/2014 – 06/12/2018 | 991 | 48,8% | 0,84% |
| 4 | 14/02/2003 – 06/12/2018 | 3.969 | 07/12/2018 – 11/11/2022 | 991 | 54,6% | 1,03% |
| 5 | 14/02/2003 – 11/11/2022 | 4.960 | 14/11/2022 – 22/10/2026 | 991 | 54,4% | 1,26% |

```mermaid
gantt
    title Walk-forward 5 fold (huấn luyện mở rộng, kiểm tra kế tiếp)
    dateFormat YYYY-MM-DD
    axisFormat %Y
    section Fold 1
    Huấn luyện :done, f1a, 2003-02-14, 2007-02-12
    Kiểm tra   :active, f1b, 2007-02-13, 2011-01-18
    section Fold 2
    Huấn luyện :done, f2a, 2003-02-14, 2011-01-18
    Kiểm tra   :active, f2b, 2011-01-19, 2014-12-24
    section Fold 3
    Huấn luyện :done, f3a, 2003-02-14, 2014-12-24
    Kiểm tra   :active, f3b, 2014-12-26, 2018-12-06
    section Fold 4
    Huấn luyện :done, f4a, 2003-02-14, 2018-12-06
    Kiểm tra   :active, f4b, 2018-12-07, 2022-11-11
    section Fold 5
    Huấn luyện :done, f5a, 2003-02-14, 2022-11-11
    Kiểm tra   :active, f5b, 2022-11-14, 2026-10-22
```

Tỷ lệ phiên tăng dao động từ 48,8% đến 55,1% giữa các fold, nên kết quả cần được **báo cáo theo từng fold** và so với
mốc cơ sở của chính fold đó, không chỉ lấy trung bình. Có thể thêm khoảng đệm 1 phiên (`gap=1`) giữa tập huấn luyện
và kiểm tra để bảo thủ hơn đối với nhãn của dòng cuối tập huấn luyện. Khi tinh chỉnh siêu tham số, dùng
`TimeSeriesSplit` lồng bên trong tập huấn luyện.

### 5.3. Chia cho học trực tuyến — Module 3

Module 3 (tự dựng bộ đặc trưng riêng từ cùng loại nguồn) chia dữ liệu thành hai đoạn:

| Đoạn | Khoảng thời gian | Mục đích |
|---|---|---|
| Khởi tạo (pretrain) | 2003 – 2008 | Khởi tạo trọng số và tinh chỉnh tham số |
| Đánh giá trực tuyến | 2009 – hiện tại | Dự báo trước, học sau (prequential) |

```mermaid
flowchart LR
    A["Pretrain<br/>2003 - 2008"] --> B["Phiên t: tạo đặc trưng<br/>chỉ từ quá khứ"]
    B --> C["Dự báo y_t"]
    C --> D["Chờ nhãn đáo hạn<br/>ở phiên t+1"]
    D --> E["Tính sai số<br/>giám sát drift"]
    E --> F["Cập nhật mô hình<br/>và thống kê chuẩn hoá"]
    F --> B
```

Trong Module 1, nhãn đáo hạn cũng theo **phiên giao dịch** (dự báo ngày thứ Sáu đáo hạn vào thứ Hai), thống nhất với
định nghĩa biến mục tiêu khi huấn luyện.

### 5.4. Phương án chia ba tập theo thời gian (đề xuất cho đánh giá cuối)

Để có một tập kiểm tra không tham gia vào bất kỳ quyết định nào, đề xuất:

| Tập | Giai đoạn | Số phiên | Tỷ lệ | Tỷ lệ tăng | Độ lệch chuẩn | Mục đích |
|---|---|---:|---:|---:|---:|---|
| Huấn luyện | 2003 – 2018 | 3.985 | 67% | 52,0% | 1,15% | Học mô hình |
| Kiểm định | 2019 – 2022 | 1.008 | 17% | 54,4% | 1,03% | Chọn đặc trưng, siêu tham số |
| Kiểm tra | 2023 – 10/2026 | 958 | 16% | 54,5% | 1,27% | Đánh giá một lần cuối |

```mermaid
gantt
    title Phương án chia theo thời gian (đề xuất)
    dateFormat YYYY-MM-DD
    axisFormat %Y
    section Dữ liệu
    Huấn luyện :done, tr, 2003-02-14, 2018-12-31
    Kiểm định  :active, va, 2019-01-01, 2022-12-31
    Kiểm tra   :crit, te, 2023-01-01, 2026-10-22
```

### 5.5. Xử lý dữ liệu thiếu khi chia tập

| Phương án | Dữ liệu dùng | Ưu điểm | Nhược điểm |
|---|---|---|---|
| Giữ toàn bộ từ 2003, để `NaN` | 5.951 phiên | Nhiều mẫu; mô hình cây xử lý được `NaN` | Phân phối thiếu khác nhau giữa các giai đoạn |
| Chỉ giữ dòng đầy đủ | 4.625 phiên | Dùng được cho mọi mô hình | Mất khoảng 22% dữ liệu |
| Bỏ đặc trưng xuất hiện muộn (GVZ, USD rộng) | Gần toàn bộ | Chuỗi dài, nhất quán | Mất hai tín hiệu |

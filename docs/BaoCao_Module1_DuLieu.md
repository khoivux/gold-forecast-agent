# MODULE 1 — DỮ LIỆU CHO HỆ THỐNG DỰ BÁO BIẾN ĐỘNG GIÁ VÀNG

> Số liệu trong tài liệu được tính trên Feature Store dựng ngày 27/11/2026 (dữ liệu đến phiên 25/11/2026) và theo mã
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

Hệ thống dự báo **log return của giá vàng ở phiên giao dịch kế tiếp**:

$$y_t = \ln\frac{P_{t+1}}{P_t}$$

trong đó $P_t$ là giá đóng cửa hợp đồng vàng tương lai COMEX ở phiên $t$.

| Yêu cầu | Nội dung |
|---|---|
| Đa nguồn | Phản ánh nhiều động lực của giá vàng: kim loại quý, lãi suất, USD, lạm phát, khẩu vị rủi ro, địa chính trị, dòng tiền và vị thế đầu tư |
| Point-in-time | Tại phiên $t$ chỉ dùng thông tin đã công bố trước thời điểm chốt giá vàng |
| Tần suất | Theo ngày, 1 dòng = 1 phiên giao dịch vàng |
| Miễn phí, tái lập được | Nguồn công khai, có script tải lại toàn bộ lịch sử |

### 1.2. Các nguồn dữ liệu

Bộ đặc trưng dùng **14 chuỗi thô** từ các nhà cung cấp sau:

| Nhà cung cấp | Chuỗi | Cách lấy | API key |
|---|---|---|---|
| Yahoo Finance | Vàng `GC=F`, bạc `SI=F`, USD Index `DX-Y.NYB`, dầu WTI `CL=F`, S&P 500 `^GSPC` | Thư viện `yfinance` | Không |
| FRED (dự phòng: Bộ Tài chính Mỹ) | Lợi suất thực 10 năm `DFII10`, lợi suất 2 năm `DGS2`, lạm phát hoà vốn `T10YIE` | `fredapi`; khi lỗi tải đường cong lợi suất của U.S. Treasury | FRED: có |
| Ngân hàng Dự trữ Liên bang New York | Lãi suất quỹ liên bang hiệu dụng (EFFR) | REST API | Không |
| Caldara & Iacoviello | Chỉ số rủi ro địa chính trị: tổng, đe doạ, hành động | Tải file Excel | Không |
| SPDR Gold Shares | Số tấn vàng quỹ GLD nắm giữ | Tải file Excel lịch sử | Không |
| CFTC | Báo cáo vị thế (Commitments of Traders) của vàng COMEX | Tải file nén theo năm | Không |

Ngoài ra hệ thống lưu thêm một số chuỗi chưa đưa vào đặc trưng (VIX, giá ETF GLD, các chuỗi vĩ mô khác, lịch
FOMC/CPI/NFP, thống kê sự kiện GDELT). Giá GLD được dùng để **đối chiếu chất lượng** giá vàng tương lai.

### 1.3. Kiến trúc thu thập

```mermaid
flowchart LR
    subgraph SRC["Nguồn công khai"]
        A["Yahoo Finance"]
        B["FRED / U.S. Treasury"]
        C["NY Fed"]
        D["GPR Index"]
        E["SPDR GLD"]
        F["CFTC"]
    end
    G["collector.py<br/>thử lại + cô lập lỗi theo nguồn"]
    DB[("SQLite<br/>market_quotes_raw.sqlite")]
    LOG[("ingest_log")]

    A --> G
    B --> G
    C --> G
    D --> G
    E --> G
    F --> G
    G --> DB
    G --> LOG
```

### 1.4. Hai chế độ thu thập

| Chế độ | Lệnh | Mục đích |
|---|---|---|
| Nạp lịch sử | `python -m scripts.backfill --start 2003-01-01` | Tải toàn bộ lịch sử, dựng Feature Store |
| Cập nhật hằng ngày | `python -m data_agent.scheduler` | Chạy lúc **00:30 giờ New York**, thứ Ba đến thứ Bảy; tải lại cửa sổ 10 ngày để bắt số liệu công bố muộn hoặc được sửa |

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

    S->>C: Kích hoạt lúc 00:30 New York
    loop Từng nguồn độc lập
        C->>API: Yêu cầu dữ liệu
        alt Thành công
            API-->>C: Dữ liệu
            C->>DB: INSERT OR REPLACE và ghi ingest_log
        else Lỗi
            C->>DB: Ghi lỗi vào ingest_log
            Note over C,DB: Giữ dữ liệu cũ, nguồn khác vẫn chạy
        end
    end
    S->>B: Dựng lại đặc trưng
    B->>DB: Đọc dữ liệu thô
    B->>Q: Kiểm tra chất lượng
    alt Đạt
        Q->>FS: Ghi bản mới (Parquet và bảng SQLite cho Module 3)
    else Không đạt
        Q-->>S: Từ chối, giữ bản cũ
    end
```

### 1.5. Cơ chế đảm bảo độ tin cậy khi thu thập

- **Thử lại có giãn cách** khi gặp lỗi mạng.
- **Cô lập lỗi theo nguồn**: một nguồn lỗi không làm dừng nguồn khác.
- **Nguồn dự phòng**: ba chuỗi lãi suất chuyển sang U.S. Treasury khi FRED lỗi; giới hạn thời gian chờ 30 giây.
- **Bỏ nến của ngày hiện tại**: đó là giá đang giao dịch, chưa phải giá chốt.
- **Ghi idempotent** theo khoá (ngày, mã) và **nhật ký nạp** cho từng nguồn.

### 1.6. Khối lượng dữ liệu thu được

| Chuỗi | Số quan sát | Khoảng thời gian |
|---|---:|---|
| Vàng | 6.005 | 02/01/2003 – 25/11/2026 |
| Bạc / DXY / dầu / S&P 500 | 6.005 / 6.029 / 6.008 / 6.014 | 2003 – 25/11/2026 |
| Lợi suất thực, 2 năm | 5.978 | 2003 – 24/11/2026 |
| Lạm phát hoà vốn | 5.979 | 2003 – 25/11/2026 |
| EFFR | 6.037 | 18/11/2002 – 25/11/2026 |
| GPR (3 cột) | 15.302 | 01/01/1985 – 23/11/2026 |
| Tấn vàng GLD | 5.539 | 18/11/2004 – 25/11/2026 |
| Vị thế CFTC (tuần) | 1.298 | 08/01/2002 – 17/11/2026 |

---

## 2. Định nghĩa các thuộc tính của dữ liệu

Dữ liệu có ba lớp: **dữ liệu thô** (SQLite) → **bảng mức thô theo phiên** (14 cột) → **Feature Store** (Parquet, kèm một bảng trong SQLite).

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
    raw_gpr {
        TEXT date PK
        REAL gprd
        REAL gprd_threat
        REAL gprd_act
        TEXT ingested_at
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
```

Bảng `raw_macro` lưu mọi chuỗi một giá trị theo dạng dài (ngày, tên chuỗi, giá trị), gồm cả `effr`, `gld_tonnes` và
`cftc_net`.

### 2.2. Bảng mức thô theo phiên (14 cột)

| Cột | Ý nghĩa | Đơn vị | Độ trễ áp dụng |
|---|---|---|---|
| `gold_price` | Giá đóng cửa vàng COMEX | USD/oz | 0 |
| `silver` | Giá bạc COMEX | USD/oz | 1 ngày |
| `real_yield` | Lợi suất TIPS 10 năm | % | 1 ngày |
| `nominal_2y` | Lợi suất trái phiếu 2 năm | % | 1 ngày |
| `effr` | Lãi suất quỹ liên bang hiệu dụng | % | 1 ngày |
| `dxy` | Chỉ số USD | điểm | 1 ngày |
| `breakeven` | Lạm phát hoà vốn 10 năm | % | 1 ngày |
| `oil` | Giá dầu WTI | USD/thùng | 1 ngày |
| `sp500` | Chỉ số S&P 500 | điểm | 1 ngày |
| `gpr`, `gpr_threat`, `gpr_act` | Rủi ro địa chính trị | điểm | 1 ngày, gộp cuối tuần |
| `gld_tonnes` | Vàng quỹ GLD nắm giữ | tấn | 1 ngày |
| `cftc_net` | (Đầu cơ mua − bán) / hợp đồng mở | tỷ lệ, [−1, 1] | 7 ngày |

### 2.3. Cấu trúc Feature Store

**5.970 dòng × 25 cột** (18/02/2003 – 25/11/2026):

| Cột | Số lượng | Dùng để train |
|---|---:|:---:|
| `date`, `timestamp` (17:00 New York quy đổi UTC) | 2 | Không |
| `gold_price` | 1 | Không (giá tham chiếu) |
| **21 đặc trưng** | **21** | **Có** |
| `target_return` | 1 | Nhãn |

```mermaid
mindmap
  root((21 đặc trưng))
    Đà giá vàng - 4
    Kim loại quý - 2
    Lãi suất thực - 2
    Chính sách tiền tệ - 3
    USD - 2
    Lạm phát - 2
    Khẩu vị rủi ro - 1
    Địa chính trị - 2
    Cầu đầu tư - 1
    Vị thế đầu cơ - 2
```

### 2.4. Định nghĩa 21 đặc trưng

Ký hiệu: $r_t = \ln(P_t/P_{t-1})$. Các chuỗi ngoài giá vàng **đã được lùi độ trễ**, nên giá trị ở dòng $t$ thuộc ngày
$t-1$ trở về trước.

| # | Đặc trưng | Định nghĩa | Ý nghĩa |
|---:|---|---|---|
| | **Đà giá vàng** | | |
| 1 | `ret_1` | $r_t$ | Vàng tăng hay giảm phiên này |
| 2 | `mom_2` | $\ln(P_t/P_{t-2})$ | Đà 2 phiên |
| 3 | `mom_5` | $\ln(P_t/P_{t-5})$ | Đà 1 tuần |
| 4 | `vol_20` | Độ lệch chuẩn 20 lợi suất gần nhất | Mức biến động |
| | **Kim loại quý** | | |
| 5 | `silver_ret_5` | $\ln(S_t/S_{t-5})$ | Xu hướng nhóm kim loại quý |
| 6 | `gold_silver_ratio_chg_5` | Thay đổi 5 phiên của $\ln(P_{t-1}/S_t)$ | Vàng mạnh riêng hay mạnh theo nhóm |
| | **Lãi suất thực** | | |
| 7 | `real_yield_diff_1` | $RY_t - RY_{t-1}$ | Cú sốc chi phí cơ hội |
| 8 | `real_yield_diff_5` | $RY_t - RY_{t-5}$ | Xu hướng chi phí cơ hội |
| | **Chính sách tiền tệ** | | |
| 9 | `y2_diff_5` | $Y^{2}_t - Y^{2}_{t-5}$ | Thay đổi kỳ vọng lãi suất |
| 10 | `fed_expect_spread` | $Y^{2}_t - EFFR_t$ | Dương: chờ tăng lãi suất; âm: chờ cắt |
| 11 | `fed_expect_spread_diff_5` | Thay đổi 5 phiên của (10) | Tốc độ đổi kỳ vọng |
| | **USD** | | |
| 12 | `dxy_ret_1` | $\ln(DXY_t/DXY_{t-1})$ | Cú sốc USD |
| 13 | `dxy_ret_5` | $\ln(DXY_t/DXY_{t-5})$ | Xu hướng USD |
| | **Lạm phát** | | |
| 14 | `breakeven_diff_5` | $BE_t - BE_{t-5}$ | Kỳ vọng lạm phát |
| 15 | `oil_ret_5` | $\ln(Oil_t/Oil_{t-5})$, bằng 0 nếu giá ≤ 0 | Áp lực năng lượng |
| | **Khẩu vị rủi ro** | | |
| 16 | `sp500_ret_5` | $\ln(SPX_t/SPX_{t-5})$ | Risk-on / risk-off |
| | **Địa chính trị** | | |
| 17 | `gpr_ratio_30` | $GPR_t$ / trung bình 30 phiên trước | Rủi ro bất thường so với nền (1 = bình thường) |
| 18 | `gpr_threat_minus_act` | Tỷ số của đe doạ trừ tỷ số của hành động | Căng thẳng đang leo thang hay đã xảy ra |
| | **Cầu đầu tư** | | |
| 19 | `gld_flow_5` | $\ln(T_t/T_{t-5})$; bằng 0 trước khi có GLD và 60 phiên đầu | Dòng tiền vào vàng vật chất |
| | **Vị thế đầu cơ** | | |
| 20 | `cftc_net` | Vị thế ròng / hợp đồng mở | Mức đặt cược vào vàng |
| 21 | `cftc_net_chg_4w` | Thay đổi 20 phiên của (20) | Đầu cơ đang tăng hay giảm cược |

---

## 3. Phân tích đặc trưng và thách thức của dữ liệu

### 3.1. Đặc trưng của biến mục tiêu

| Thống kê (5.969 phiên có nhãn) | Giá trị |
|---|---:|
| Trung bình | 0,039% / phiên |
| Độ lệch chuẩn | 1,16% |
| Nhỏ nhất / lớn nhất | −11,41% / +8,64% |
| Độ lệch (skewness) | −0,49 |
| Độ nhọn vượt chuẩn | 5,98 |
| Tỷ lệ phiên tăng | 52,74% |
| Số phiên lệch trên 3 độ lệch chuẩn | 80 (phân phối chuẩn kỳ vọng khoảng 16) |
| Tự tương quan bậc 1 | −0,013 |
| Tự tương quan của trị tuyệt đối, bậc 1 / bậc 5 | 0,102 / 0,141 |

1. **Tín hiệu trên nhiễu rất thấp**: trung bình nhỏ hơn độ lệch chuẩn khoảng 30 lần.
2. **Đuôi dày**: số phiên cực đoan nhiều gấp khoảng 5 lần phân phối chuẩn.
3. **Lợi suất gần như không tự tương quan**, trong khi **biến động có tính cụm**.
4. **Mốc so sánh không phải 50%**: dự báo "luôn tăng" đúng 52,74% số phiên.

### 3.2. Tính không dừng và thay đổi chế độ thị trường

| Giai đoạn | Số phiên | Lợi suất TB | Độ lệch chuẩn | Tỷ lệ tăng | Giá vàng đầu → cuối | Lợi suất thực TB | EFFR TB | GPR TB |
|---|---:|---:|---:|---:|---|---:|---:|---:|
| 2003–2008 | 1.469 | 0,064% | 1,29% | 53,0% | 344 → 884 | 2,01% | 2,97% | 123 |
| 2009–2012 | 1.006 | 0,065% | 1,20% | 56,3% | 879 → 1.675 | 0,72% | 0,15% | 94 |
| 2013–2018 | 1.507 | −0,018% | 0,97% | 48,2% | 1.688 → 1.278 | 0,42% | 0,59% | 110 |
| 2019–2021 | 757 | 0,045% | 1,05% | 55,2% | 1.281 → 1.829 | −0,37% | 0,87% | 96 |
| 2022–11/2026 | 1.231 | 0,055% | 1,25% | 53,6% | 1.800 → 3.536 | 1,64% | 3,96% | 164 |

Xu hướng, biến động và môi trường lãi suất thay đổi rõ giữa các giai đoạn, là cơ sở để áp dụng **học liên tục** và
phát hiện trôi dạt.

| Biến mức thô | TB nửa đầu | TB nửa sau | Tự tương quan bậc 1 |
|---|---:|---:|---:|
| Giá vàng | 967 | 1.982 | 0,9997 |
| Lợi suất thực | 1,28 | 0,75 | 0,9987 |
| EFFR | 1,53 | 2,13 | 0,9994 |
| `fed_expect_spread` | 0,32 | 0,18 | 0,990 |
| `cftc_net` | 0,32 | 0,36 | 0,991 |
| `gpr_ratio_30` | 1,00 | 1,01 | 0,397 |

Giá thô không được dùng làm đặc trưng. Hai đặc trưng giữ ở dạng mức (`fed_expect_spread`, `cftc_net`) là các đại lượng
bị chặn biên, tuy vẫn tự tương quan cao.

### 3.3. Mức độ liên hệ giữa đặc trưng và mục tiêu

| Đặc trưng (8 tương quan lớn nhất) | Tương quan Pearson với $y_t$ |
|---|---:|
| `y2_diff_5` | −0,026 |
| `silver_ret_5` | −0,024 |
| `gold_silver_ratio_chg_5` | +0,023 |
| `fed_expect_spread` | −0,022 |
| `oil_ret_5` | −0,020 |
| `gpr_ratio_30` | −0,019 |
| `dxy_ret_5` | +0,019 |
| `mom_2` | −0,018 |

Trị tuyệt đối lớn nhất là 0,026, đúng bằng ngưỡng nhiễu $2/\sqrt{n} = 0{,}026$. **Không đặc trưng đơn lẻ nào có liên hệ
tuyến tính rõ ràng với lợi suất phiên kế tiếp.** Hiệu năng mô hình vì vậy cần được so với mốc cơ sở (dự báo trung bình
lịch sử, "luôn tăng").

### 3.4. Đa cộng tuyến

| Cặp đặc trưng | $r$ |
|---|---:|
| `silver_ret_5` – `gold_silver_ratio_chg_5` | −0,874 |
| `ret_1` – `mom_2` | 0,702 |
| `y2_diff_5` – `fed_expect_spread_diff_5` | 0,688 |
| `mom_2` – `mom_5` | 0,630 |
| `mom_5` – `silver_ret_5` | 0,628 |

Hệ số phóng đại phương sai (VIF) lớn nhất thuộc `silver_ret_5` (20,1) và `gold_silver_ratio_chg_5` (11,3). Trọng số và
đóng góp giải thích của hai đặc trưng này kém ổn định, nên phần giải thích nên **gộp theo khái niệm thị trường**.

### 3.5. Dữ liệu thiếu

Sau giai đoạn khởi động (30 phiên đầu để tính mức nền GPR), **không đặc trưng nào còn ô trống**. Hai trường hợp được xử
lý có chủ đích:

- `gld_flow_5` bằng 0 trước khi quỹ GLD ra đời (11/2004) và trong 60 phiên bơm vốn ban đầu; khoảng 14% số dòng bằng 0.
- Các sai phân lãi suất bằng 0 ở 5–10% số phiên do lợi suất công bố làm tròn 2 chữ số.

### 3.6. Giá trị cực đoan

| Biến | Giá trị | Ngày |
|---|---:|---|
| `ret_1` | −11,41% / +8,64% | 30/01/2026 / 17/09/2008 |
| `silver_ret_5` | −40,5% / +26,7% | 03/02/2026 / 27/01/2026 |
| `oil_ret_5` | ±69% (log) | 04–05/2020, quanh phiên giá dầu âm |
| `gpr_ratio_30` | 0,09 – 4,86 | 04/01/2019 / 11/07/2005 |

Đây là sự kiện thật nên được giữ lại; tầng mô hình cắt ngưỡng ±3 độ lệch chuẩn sau chuẩn hoá.

### 3.7. Chất lượng nguồn

- `GC=F` là chuỗi hợp đồng liên tục không điều chỉnh, có bước nhảy khi chuyển hợp đồng. Đối chiếu với ETF GLD có
  **14 phiên lệch trên 3%**.
- 722 phiên có giá cao nhất bằng giá thấp nhất (chủ yếu 2003–2007), 194 phiên khối lượng bằng 0. Bộ đặc trưng chỉ dùng
  giá đóng cửa nên ít bị ảnh hưởng.
- Chỉ số GPR được tác giả **tính lại số liệu cũ**: so với bản chốt ngày 06/11/2026, 23–24 phiên gần đây có giá trị khác.

### 3.8. Tổng hợp thách thức

| # | Thách thức | Biện pháp | Tồn tại / hướng cải thiện |
|---:|---|---|---|
| 1 | Lệch giờ chốt giữa các thị trường: vàng COMEX chốt khoảng 13:30 New York, các chuỗi khác chốt muộn hơn | **Lùi 1 ngày mọi chuỗi trừ giá vàng** | Đánh đổi: mất thông tin cùng ngày |
| 2 | Độ trễ công bố (CFTC công bố thứ Sáu cho số liệu thứ Ba) | Lùi 7 ngày cho CFTC | — |
| 3 | Dữ liệu được hiệu đính (GPR) | Chốt bản dữ liệu cố định cho thí nghiệm | GPR không hoàn toàn point-in-time |
| 4 | Lệch lịch nghỉ lễ, phiên giá giả | Neo theo lịch vàng, bỏ 4 phiên không chốt giá, chỉ điền tiếp | — |
| 5 | Nguồn ngừng cập nhật bị che bởi điền tiếp | Quality Gate giới hạn tuổi quan sát từng nguồn | — |
| 6 | Bước nhảy khi nối hợp đồng | Cảnh báo khi lệch GLD trên 3% | Dùng chuỗi đã điều chỉnh hoặc giá giao ngay |
| 7 | Nhiễu cao, đuôi dày, tương quan yếu | Đặc trưng dạng thay đổi; nhãn chia theo biến động khi học | So sánh với mốc cơ sở |
| 8 | Đa cộng tuyến | Gộp đóng góp theo khái niệm | Gộp hoặc bỏ một trong hai đặc trưng bạc ở phiên bản sau |
| 9 | Nguồn miễn phí không cam kết dịch vụ | Thử lại, dự phòng, giữ bản cũ | Thêm nguồn dự phòng cho Yahoo |

---

## 4. Quy trình chuẩn hoá, xử lý và lưu trữ dữ liệu

### 4.1. Tổng quan

```mermaid
flowchart TD
    R[("1. Dữ liệu thô<br/>SQLite")] --> A["2. Lập lịch phiên vàng<br/>bỏ phiên không chốt giá"]
    A --> B["3. Lùi độ trễ công bố<br/>GPR gộp max cuối tuần"]
    B --> C["4. Điền tiếp (ffill)<br/>không bfill, không nội suy"]
    C --> P["Bảng mức thô 14 cột<br/>6.000 phiên"]
    P --> D["5. Tính 21 đặc trưng và nhãn"]
    D --> E["6. Bỏ giai đoạn khởi động"]
    E --> G{"7. Quality Gate"}
    G -- "Đạt" --> W[("8. Feature Store<br/>Parquet, CSV, manifest, phiên bản, bảng SQLite")]
    G -- "Không đạt" --> K["Giữ nguyên bản cũ, ghi log"]
    W --> M3["Module 3<br/>đọc bảng features_daily"]
    W --> M2["Module 2 và Agent / Dashboard"]
```

### 4.2. Chuẩn hoá định dạng

| Hạng mục | Quy tắc |
|---|---|
| Ngày | `YYYY-MM-DD` |
| Thời điểm phiên | 17:00 New York, lưu UTC trong `timestamp` (tự xử lý giờ mùa hè) |
| Giá trị thô | Làm tròn 6 chữ số thập phân |
| Tên cột | `snake_case` tiếng Anh |
| Dạng bảng | Từ dạng dài (ngày, mã) sang dạng rộng, mỗi chuỗi một cột |

### 4.3. Căn chỉnh point-in-time

**Bước 1 – Lịch chuẩn** là các ngày có giá vàng, trừ bốn phiên sàn không chốt giá (04/09/2006, 02/01/2007,
23/11/2023, 04/07/2025).

**Bước 2 – Lùi độ trễ.** Giá trị ghi ngày $d$ chỉ được dùng từ phiên đầu tiên có ngày $\ge d + \text{lag}$:

$$x^{*}_t = x_{\max\{d \,:\, d \le t - \text{lag}\}}$$

**Bước 3 – GPR cuối tuần.** Mỗi phiên lấy giá trị lớn nhất của các ngày kể từ mốc phiên trước, để tin tức thứ Sáu đến
Chủ nhật đều được phản ánh vào phiên thứ Hai.

```mermaid
sequenceDiagram
    participant T3 as Thứ Ba (chốt vị thế)
    participant T6 as Thứ Sáu (CFTC công bố)
    participant P as Phiên giao dịch t
    T3->>T6: Tổng hợp vị thế
    Note over T6: Công bố sau giờ chốt giá vàng
    alt t sớm hơn thứ Ba tuần sau
        P->>P: Dùng báo cáo của tuần trước đó
    else t từ thứ Ba tuần sau
        T6-->>P: Dùng báo cáo mới (đủ 7 ngày)
    end
```

### 4.4. Xử lý dữ liệu thiếu và biến đổi đặc trưng

- Chỉ **điền tiếp** (`ffill`); không dùng `bfill` hay nội suy vì cả hai đưa giá trị tương lai về quá khứ.
- Chuỗi bắt đầu muộn (tấn vàng GLD) được để trống trước ngày ra đời, đặc trưng tương ứng bằng 0.

| Kỹ thuật biến đổi | Áp dụng cho |
|---|---|
| Log return | Vàng, bạc, DXY, dầu, S&P 500, tấn vàng GLD |
| Sai phân (điểm %) | Lãi suất thực, lãi suất 2 năm, lạm phát hoà vốn (có thể bằng 0 hoặc âm nên không lấy tỷ lệ) |
| Chênh lệch hai lãi suất | 2 năm − EFFR |
| Tỷ số so với mức nền | GPR |
| Độ lệch chuẩn trượt | Biến động vàng |

Module 1 **không chuẩn hoá toàn cục** (z-score, min–max trên cả tập). Việc co giãn được ước lượng ở tầng mô hình, chỉ
trên dữ liệu trước tập kiểm tra.

### 4.5. Kiểm soát chất lượng

```mermaid
flowchart TD
    S["Dữ liệu mới"] --> C0{"Đủ mọi nguồn,<br/>không còn ô trống sau căn chỉnh?"}
    C0 -- Không --> F["TỪ CHỐI xuất bản"]
    C0 -- Có --> C1{"Ngày tăng dần, không trùng,<br/>không NaN / vô cực?"}
    C1 -- Không --> F
    C1 -- Có --> C2{"vol_20 lớn hơn 0 và<br/>lợi suất vàng không quá 0,20?"}
    C2 -- Không --> F
    C2 -- Có --> C3{"Mọi nguồn còn mới?<br/>7 ngày, GPR 14, CFTC 16"}
    C3 -- Không --> F
    C3 -- Có --> C4{"GC=F lệch GLD trên 3%?"}
    C4 -- Có --> W["Ghi cảnh báo"]
    C4 -- Không --> P["XUẤT BẢN"]
    W --> P
    F --> O["Giữ Feature Store và file bàn giao cũ"]
```

**Kiểm thử tự động**

| Kiểm thử | Nội dung |
|---|---|
| Theo thời điểm công bố | Mỗi giá trị ở phiên $t$ đúng là quan sát mới nhất có ngày ≤ $t$ − lag |
| Cắt dữ liệu | Bỏ dữ liệu sau một mốc không làm đổi đặc trưng trước mốc |
| Đổi dữ liệu tương lai | Sửa dữ liệu thô sau một ngày không làm đổi đặc trưng đến ngày đó |
| Đối chiếu Module 3 | Cùng đầu vào cho đúng đầu ra của bản dữ liệu đã chốt |

**Kết quả đối chiếu thực tế** (dữ liệu tải lại ngày 27/11/2026) với bản chốt 06/11/2026 của Module 3 trên 5.957 phiên
chung: **19/21 đặc trưng và nhãn khớp 100%**; `gpr_ratio_30` khớp 99,5% và `gpr_threat_minus_act` khớp 98,9% (ba cột
GPR thô khác nhau ở 23–24 phiên gần đây, phù hợp với việc nguồn tính lại số liệu).

### 4.6. Lưu trữ dữ liệu

```mermaid
flowchart LR
    subgraph T1["Tầng 1 - Dữ liệu thô (SQLite)"]
        T1a["raw_market_quotes, raw_macro, raw_gpr"]
        T1b["ingest_log, unmatured_predictions"]
    end
    subgraph T2["Tầng 2 - Feature Store"]
        T2a["features_point_in_time.parquet / csv"]
        T2b["features_manifest.json"]
        T2c["versions/ - 10 bản gần nhất"]
        T2d["bảng SQLite features_daily"]
    end
    subgraph T3["Module 3"]
        T3a["đọc bảng features_daily (chỉ đọc)"]
        T3b["CSV đối chiếu"]
    end
    T1 -->|"căn chỉnh, tạo đặc trưng, Quality Gate"| T2
    T2 --> T3
```

| Tiêu chí | SQLite | Parquet | CSV đối chiếu |
|---|---|---|---|
| Vai trò | Giữ dữ liệu thô; bảng đặc trưng là giao diện với Module 3 | Ma trận cho huấn luyện và phục vụ | Xem và đối chiếu |
| Lý do chọn | Không cần máy chủ, ghi đè idempotent | Lưu theo cột, giữ kiểu dữ liệu, gọn | Mở được bằng công cụ thông thường |
| Truy vết | `ingested_at`, `ingest_log` | Mã băm, mã commit, kết quả kiểm tra | Sinh cùng lượt dựng |
| Dung lượng | khoảng 17 MB | khoảng 1,0 MB (CSV cùng nội dung 2,9 MB) | — |

Cơ sở dữ liệu SQLite chứa cả dữ liệu thô và bảng đặc trưng `features_daily` (mỗi phiên một dòng, khoá là ngày). Bảng
này được thay toàn bộ trong một giao dịch sau khi dữ liệu qua kiểm soát chất lượng, nên bên đọc chỉ thấy bản cũ hoặc
bản mới hoàn chỉnh. Các phiên bản trước được lưu ở thư mục `versions/` dưới dạng Parquet.

---

## 5. Phân chia dữ liệu

### 5.1. Nguyên tắc

1. Không xáo trộn ngẫu nhiên: tập huấn luyện luôn nằm trước tập kiểm tra.
2. Tham số tiền xử lý chỉ ước lượng trên dữ liệu trước tập kiểm tra.
3. Nhãn chỉ dùng để học sau khi đã đáo hạn.
4. Bộ đặc trưng được chốt trước khi xem kết quả trên đoạn đánh giá.

Module 1 cung cấp chuỗi liên tục kèm nhãn; việc chia tập thực hiện ở Module 3 (và Module 2 nếu huấn luyện theo lô).

### 5.2. Các thiết kế đánh giá của Module 3

Module 3 so sánh ba cách học: **offline**, **online** và **online kết hợp continual learning**.

| Thiết kế | Phần học offline | Khởi tạo online | Đoạn kiểm tra |
|---|---|---|---|
| Tinh chỉnh tham số | 2003–2006 | 2003–2006 | 2007–2008 |
| A (chính) | 2003–2008 | 2003–2008 | 2009 – hết |
| S2012 | 2003–2012 | 2003–2008 | 2013 – hết |
| S2016 | 2003–2016 | 2003–2008 | 2017 – hết |
| S2020 | 2003–2020 | 2003–2008 | 2021 – hết |
| B | 2003–2023 | 2003–2008 | 2024 – hết |

```mermaid
gantt
    title Các thiết kế đánh giá (học offline, sau đó kiểm tra)
    dateFormat YYYY-MM-DD
    axisFormat %Y
    section A
    Học      :done, a1, 2003-02-18, 2008-12-31
    Kiểm tra :active, a2, 2009-01-01, 2026-11-06
    section S2012
    Học      :done, b1, 2003-02-18, 2012-12-31
    Kiểm tra :active, b2, 2013-01-01, 2026-11-06
    section S2016
    Học      :done, c1, 2003-02-18, 2016-12-31
    Kiểm tra :active, c2, 2017-01-01, 2026-11-06
    section S2020
    Học      :done, d1, 2003-02-18, 2020-12-31
    Kiểm tra :active, d2, 2021-01-01, 2026-11-06
    section B
    Học      :done, e1, 2003-02-18, 2023-12-31
    Kiểm tra :active, e2, 2024-01-01, 2026-11-06
```

Các quy ước đi kèm: dữ liệu thí nghiệm là bản chốt đến 06/11/2026; chuẩn hoá z-score tính một lần trên đoạn trước
kiểm tra rồi giữ nguyên, cắt ±3; nhãn học là `target_return / vol_20`.

```mermaid
flowchart LR
    A["Khởi tạo<br/>2003 - 2008"] --> B["Phiên t: đặc trưng"]
    B --> C["Dự báo y_t"]
    C --> D["Chờ nhãn đáo hạn<br/>ở phiên t+1"]
    D --> E["Tính sai số,<br/>phát hiện drift"]
    E --> F["Cập nhật mô hình"]
    F --> B
```

### 5.3. Chia theo cửa sổ mở rộng (cho mô hình huấn luyện theo lô)

Áp dụng `TimeSeriesSplit` 5 fold lên 5.969 phiên có nhãn:

| Fold | Huấn luyện | Số dòng | Kiểm tra (994 dòng) | Tỷ lệ tăng | Độ lệch chuẩn |
|---:|---|---:|---|---:|---:|
| 1 | 18/02/2003 – 21/02/2007 | 999 | 22/02/2007 – 31/01/2011 | 55,0% | 1,39% |
| 2 | → 31/01/2011 | 1.993 | 01/02/2011 – 13/01/2015 | 50,6% | 1,19% |
| 3 | → 13/01/2015 | 2.987 | 14/01/2015 – 28/12/2018 | 48,8% | 0,83% |
| 4 | → 28/12/2018 | 3.981 | 31/12/2018 – 08/12/2022 | 54,4% | 1,03% |
| 5 | → 08/12/2022 | 4.975 | 09/12/2022 – 24/11/2026 | 54,0% | 1,30% |

Tỷ lệ phiên tăng dao động 48,8–55,0% giữa các fold, nên kết quả cần báo cáo theo từng fold và so với mốc cơ sở của
chính fold đó.

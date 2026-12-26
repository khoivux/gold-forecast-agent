# DataPipeline

Thư mục `data-pipeline/`: thu thập dữ liệu, tính 21 feature không rò rỉ tương lai, lưu database, phục vụ web. Phần Agent xem [AGENT.md](AGENT.md).

## 1. Luồng xử lý

```mermaid
flowchart LR
    C["collector.py<br/>tải từng nguồn"] --> R[("Bảng thô")]
    R --> L["cleaner.py<br/>căn theo phiên vàng,<br/>lùi độ trễ"]
    L --> F["formulas.py, builder.py<br/>21 feature + nhãn"]
    F --> Q{"quality.py<br/>Quality Gate"}
    Q -->|đạt| S[("features_daily<br/>+ parquet")]
    Q -->|không đạt| O["giữ bản cũ"]
    S --> M["model_client.py<br/>báo ocl-xai học"]
```

| Thư mục, file | Việc |
|---|---|
| `data_agent/` | Thu thập, làm sạch, kiểm tra, lưu trữ, lịch chạy, lịch sử dự báo |
| `features/` | `formulas.py` (21 công thức), `builder.py`, `export.py` |
| `config/concepts.yaml` | Danh sách, thứ tự feature và 10 concept; phải khớp `ocl-xai/final/config/concepts.yaml` |
| `api/main.py`, `frontend/web/` | API và trang web cổng 3333 |
| `frontend/app.py` | Giao diện Streamlit (tuỳ chọn) |
| `scripts/` | Nạp lịch sử, chuyển sang PostgreSQL, bật PostgreSQL |

## 2. Nguồn dữ liệu

| Chuỗi | Nguồn | Mã | Độ trễ áp dụng |
|---|---|---|---|
| Giá vàng | Yahoo Finance | `GC=F` | 0 |
| Bạc, DXY, dầu WTI, S&P 500 | Yahoo Finance | `SI=F`, `DX-Y.NYB`, `CL=F`, `^GSPC` | 1 ngày |
| Lợi suất thực 10 năm, lợi suất 2 năm, lạm phát kỳ vọng 10 năm | FRED, dự phòng U.S. Treasury | `DFII10`, `DGS2`, `T10YIE` | 1 ngày |
| Lãi suất EFFR | NY Fed | EFFR | 1 ngày |
| Rủi ro địa chính trị (3 chỉ số) | Caldara & Iacoviello | `GPRD*` | 1 ngày, lấy max cuối tuần |
| Tấn vàng quỹ GLD | SPDR Gold Shares | GLD archive | 1 ngày |
| Vị thế đầu cơ | CFTC COT | `088691` | 7 ngày |

Dữ liệu lấy từ 2003 vì lợi suất thực và lạm phát kỳ vọng trên FRED chỉ có từ 02/01/2003. Bảng feature bắt đầu ngày 18/02/2003, phiên đầu tiên đủ 21 feature. Riêng GLD có từ 18/11/2004; trước đó `gld_flow_5` = 0. Hệ thống không thu thập bài báo.

## 3. 21 feature

P là giá vàng, r = ln(P_t / P_{t−1}). Các chuỗi khác đã lùi độ trễ trước khi tính.

| Concept | Feature | Ý nghĩa |
|---|---|---|
| Market Momentum | `ret_1`, `mom_2`, `mom_5` | Lợi suất log 1, 2, 5 phiên |
| | `vol_20` | Độ lệch chuẩn của r trong 20 phiên |
| Precious Metals | `silver_ret_5` | Lợi suất log 5 phiên của bạc |
| | `gold_silver_ratio_chg_5` | Thay đổi 5 phiên của ln(vàng/bạc) |
| Real Yield Pressure | `real_yield_diff_1`, `real_yield_diff_5` | Thay đổi lợi suất thực 1, 5 phiên |
| Monetary Policy | `y2_diff_5` | Thay đổi lợi suất 2 năm trong 5 phiên |
| | `fed_expect_spread`, `fed_expect_spread_diff_5` | Lợi suất 2 năm trừ EFFR, và thay đổi 5 phiên |
| USD Strength | `dxy_ret_1`, `dxy_ret_5` | Lợi suất log DXY 1, 5 phiên |
| Inflation Pressure | `breakeven_diff_5` | Thay đổi lạm phát kỳ vọng 5 phiên |
| | `oil_ret_5` | Lợi suất log dầu 5 phiên (0 nếu giá ≤ 0) |
| Risk Sentiment | `sp500_ret_5` | Lợi suất log S&P 500 trong 5 phiên |
| Geopolitical Risk | `gpr_ratio_30` | GPR chia trung bình 30 phiên trước |
| | `gpr_threat_minus_act` | Tỉ số đe doạ trừ tỉ số hành động |
| Investment Demand | `gld_flow_5` | Thay đổi log lượng vàng GLD trong 5 phiên |
| Speculative Positioning | `cftc_net` | (mua − bán của nhóm đầu cơ) / tổng vị thế mở |
| | `cftc_net_chg_4w` | Thay đổi 20 phiên của `cftc_net` |

**Nhãn:** `target_return` = ln(P_{t+1} / P_t); dòng cuối để trống vì phiên kế tiếp chưa chốt. Bộ feature đã đóng băng từ 09/11/2026: không thêm, bớt hay sửa công thức ở riêng module này.

## 4. Chống rò rỉ dữ liệu

1. Mọi chuỗi trừ giá vàng lùi ít nhất 1 ngày, CFTC lùi 7 ngày.
2. Chỉ điền tiến (`ffill`); không điền lùi, không nội suy.
3. Bỏ nến của ngày đang giao dịch.
4. Quality Gate chạy trước khi ghi. Thiếu nguồn, có NaN hoặc vô cực, `vol_20` ≤ 0, |`ret_1`| > 0,20, hoặc nguồn quá hạn (7 ngày; GPR 14; CFTC 16) thì giữ bản cũ.
5. `tests/test_leakage.py` và `tests/test_features.py` phải đạt 100%.

## 5. Lưu trữ

Có `DATABASE_URL` thì dùng PostgreSQL, không thì SQLite `data/raw/market_quotes_raw.sqlite`; tên bảng như nhau.

| Bảng | Nội dung |
|---|---|
| `raw_market_quotes`, `raw_macro`, `raw_gpr` | Dữ liệu thô dùng cho feature |
| `raw_macro_vintage`, `event_calendar`, `gdelt_events_daily` | Lưu thô, không sinh feature |
| `features_daily` | 21 feature, giá vàng, nhãn; thay cả bảng trong một giao dịch |
| `forecast_history` | Mỗi phiên một dự báo, giải thích, và kết quả thật tự điền sau |
| `ingest_log` | Nhật ký từng lần tải |

Bản parquet, CSV và manifest nằm ở `data/processed/`.

## 6. API cổng 3333

| Endpoint | Trả về |
|---|---|
| `GET /` | Trang web |
| `GET /api/v1/candles` | Nến giá vàng |
| `GET /api/v1/forecast-history` | Lịch sử dự báo và dải ±1 độ lệch chuẩn |
| `GET /api/v1/dashboard` | Dự báo và giải thích, chuyển tiếp từ `ocl-xai` |
| `GET /api/v1/market/latest`, `/market/history` | Feature phiên mới nhất, các phiên trước |
| `POST /api/v1/chat` | Hỏi Agent |

## 7. Lệnh (chạy trong `data-pipeline/`)

```powershell
.venv\Scripts\python.exe -m scripts.backfill              # tải lại toàn bộ lịch sử
.venv\Scripts\python.exe -m data_agent.scheduler --once   # cập nhật phiên mới
.venv\Scripts\python.exe -m data_agent.forecast_history   # lưu dự báo mới nhất
.venv\Scripts\python.exe -m streamlit run frontend\app.py --server.port 3335
```

## 8. Giới hạn

- `GC=F` là hợp đồng nối, có bước nhảy khi chuyển kỳ hạn.
- Tác giả GPR hiệu đính lại lịch sử và chỉ cập nhật mỗi thứ Hai, nên chuỗi này không hoàn toàn đúng theo thời điểm công bố.
- `silver_ret_5` và `gold_silver_ratio_chg_5` tương quan mạnh (|r| ≈ 0,87), nên đóng góp của từng feature kém ổn định.

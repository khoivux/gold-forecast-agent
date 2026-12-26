# Data Catalog — Module 1

> Hiện trạng dữ liệu của M1 sau khi chuyển sang **bộ 21 feature của Module 3** (2026-11-27). Danh sách và thứ tự
> feature lấy từ `config/concepts.yaml`; danh sách cột train lấy từ `data/processed/features_manifest.json`
> (`model_features`). Lịch sử thay đổi: `CHANGELOG_M1.md`. Tài liệu thiết kế cũ nằm ở `docs/luu_tru/data-pipeline/`.

---

## 1. Luồng dữ liệu

```
Nguồn công khai
   │  data_agent/collector.py  (mỗi nguồn chạy độc lập, lỗi ghi vào ingest_log)
   ▼
SQLite  data/raw/market_quotes_raw.sqlite                       ← data_agent/storage.py
   │  data_agent/cleaner.py  (lịch phiên vàng, lùi độ trễ, chỉ ffill, GPR gộp max cuối tuần)
   ▼
Bảng mức thô theo phiên (14 cột, giống gold_daily.csv của M3)
   │  features/formulas.py → features/builder.py → data_agent/quality.py  (Quality Gate: fail ⇒ giữ bản cũ)
   ▼
Feature Store  data/processed/features_point_in_time.{parquet,csv} + features_manifest.json + versions/
   │            + bảng SQLite features_daily (cùng database với dữ liệu thô)
   │  features/export.py
   ▼
File CSV: data/processed/m3/ (Module 3 đọc bảng SQLite features_daily)  M1 Agent / API / Streamlit đọc parquet
```

Chạy: `python -m scripts.backfill` (toàn bộ lịch sử) · `python -m data_agent.scheduler [--once]`
(00:30 New York, thứ Ba–thứ Bảy) · `python -m scripts.export_for_m3` (chỉ xuất file cho M3).
Đổi thư mục xuất bằng `M3_EXPORT_DIR` trong `.env`.

---

## 2. Nguồn dữ liệu của 21 feature

| Cột panel | Nguồn | Mã / series | Lag (ngày) | Bảng SQLite (khoá) | Feature sinh ra |
|---|---|---|---|---|---|
| `gold_price` | Yahoo Finance | `GC=F` | 0 | `raw_market_quotes` (`gold`) | `ret_1`, `mom_2`, `mom_5`, `vol_20`, `gold_silver_ratio_chg_5`, nhãn |
| `silver` | Yahoo | `SI=F` | 1 | `raw_market_quotes` (`silver`) | `silver_ret_5`, `gold_silver_ratio_chg_5` |
| `dxy` | Yahoo | `DX-Y.NYB` | 1 | `raw_market_quotes` (`dxy`) | `dxy_ret_1`, `dxy_ret_5` |
| `oil` | Yahoo | `CL=F` | 1 | `raw_market_quotes` (`oil`) | `oil_ret_5` |
| `sp500` | Yahoo | `^GSPC` | 1 | `raw_market_quotes` (`sp500`) | `sp500_ret_5` |
| `real_yield` | FRED, dự phòng U.S. Treasury | `DFII10` | 1 | `raw_macro` (`tips_real_yield`) | `real_yield_diff_1`, `real_yield_diff_5` |
| `nominal_2y` | FRED, dự phòng U.S. Treasury | `DGS2` | 1 | `raw_macro` (`us02y`) | `y2_diff_5`, `fed_expect_spread`, `fed_expect_spread_diff_5` |
| `breakeven` | FRED, dự phòng U.S. Treasury | `T10YIE` | 1 | `raw_macro` (`breakeven_10y`) | `breakeven_diff_5` |
| `effr` | NY Fed markets API | EFFR | 1 | `raw_macro` (`effr`) | `fed_expect_spread`, `fed_expect_spread_diff_5` |
| `gpr`, `gpr_threat`, `gpr_act` | Caldara & Iacoviello | `GPRD*` | 1, max cuối tuần | `raw_gpr` | `gpr_ratio_30`, `gpr_threat_minus_act` |
| `gld_tonnes` | SPDR Gold Shares | GLD historical archive | 1 | `raw_macro` (`gld_tonnes`) | `gld_flow_5` |
| `cftc_net` | CFTC COT legacy | hợp đồng `088691` | 7 | `raw_macro` (`cftc_net`) | `cftc_net`, `cftc_net_chg_4w` |

**Lưu thô nhưng không sinh feature:** VIX và ETF GLD (`raw_market_quotes`; GLD dùng đối chiếu roll trong Quality
Gate); `us10y`, `fed_funds_rate`, `cpi`, `dff`, `credit_spread_baa10y`, `financial_stress_index`, `gvz`, `usd_broad`,
`t5yifr`, `epu_daily` (`raw_macro`); `raw_macro_vintage`; `event_calendar`; `gdelt_events_daily`
(`scripts/ingest_gdelt_events.py`). Bảng `news_evidence`, `kg_nodes`, `kg_edges` là dữ liệu cũ, code không còn dùng.

Bảng phụ: `ingest_log` (mỗi lần nạp: nguồn, số dòng, lỗi), `unmatured_predictions` (dự báo chờ đáo hạn).

**Lưu ý nguồn**
- `GC=F` là hợp đồng nối không điều chỉnh roll (bước nhảy đầu tháng 2/4/6/8/10/12).
- Collector bỏ nến Yahoo của ngày hiện tại ở New York (giá đang giao dịch).
- GPR được tác giả hiệu đính lại lịch sử nên không hoàn toàn point-in-time.
- CFTC trả 403 cho User-Agent giả trình duyệt; collector tự khai tên `DATN-module1-data/1.0`.
- `fredapi` không đặt timeout: collector đặt 30 giây, sau 2 chuỗi lỗi liên tiếp thì chuyển sang Treasury.

---

## 3. Feature Store

`features_point_in_time.parquet` (+ `.csv`), mỗi dòng = một phiên vàng, bắt đầu từ phiên đầu đủ 21 feature
(18/02/2003). Cột: `date`, `timestamp` (17:00 New York → UTC), `gold_price`, **21 feature**, `target_return`.

**Nhãn:** `target_return` = ln(P_{t+1} / P_t); dòng cuối trống vì phiên kế tiếp chưa chốt.

**Bảng SQLite `features_daily`** (khoá `date`): cùng cột với parquet, thêm `built_at`. Mỗi lần publish thay cả bảng
trong một giao dịch nên chỉ giữ bản mới nhất (bản cũ xem `versions/`). Đọc bằng `storage.read_features()`.

### 3.1. 21 feature

Ký hiệu: P = giá vàng; r_t = ln(P_t / P_{t−1}). Chuỗi ngoài giá vàng **đã lùi độ trễ**, nên ở dòng t giá trị của
chúng thuộc ngày t−1 (CFTC: báo cáo đã công bố, ≥ 7 ngày).

| # | Concept | Feature | Công thức (trên bảng đã căn) |
|---:|---|---|---|
| 1 | Market Momentum | `ret_1` | r_t |
| 2 | | `mom_2` | ln(P_t / P_{t−2}) |
| 3 | | `mom_5` | ln(P_t / P_{t−5}) |
| 4 | | `vol_20` | độ lệch chuẩn (ddof=1) của 20 r gần nhất |
| 5 | Precious Metals | `silver_ret_5` | ln(S_t / S_{t−5}) |
| 6 | | `gold_silver_ratio_chg_5` | ln(P_{t−1}/S_t) − giá trị đó 5 phiên trước |
| 7 | Real Yield Pressure | `real_yield_diff_1` | RY_t − RY_{t−1} |
| 8 | | `real_yield_diff_5` | RY_t − RY_{t−5} |
| 9 | Monetary Policy | `y2_diff_5` | 2Y_t − 2Y_{t−5} |
| 10 | | `fed_expect_spread` | 2Y_t − EFFR_t |
| 11 | | `fed_expect_spread_diff_5` | thay đổi 5 phiên của (10) |
| 12 | USD Strength | `dxy_ret_1` | ln(DXY_t / DXY_{t−1}) |
| 13 | | `dxy_ret_5` | ln(DXY_t / DXY_{t−5}) |
| 14 | Inflation Pressure | `breakeven_diff_5` | BE_t − BE_{t−5} |
| 15 | | `oil_ret_5` | ln(Oil_t / Oil_{t−5}); 0 nếu giá ≤ 0 |
| 16 | Risk Sentiment | `sp500_ret_5` | ln(SPX_t / SPX_{t−5}) |
| 17 | Geopolitical Risk | `gpr_ratio_30` | GPR_t / trung bình 30 phiên trước (không gồm t) |
| 18 | | `gpr_threat_minus_act` | tỉ số của threat − tỉ số của act |
| 19 | Investment Demand | `gld_flow_5` | ln(T_t / T_{t−5}); 0 trước khi có GLD và 60 phiên đầu |
| 20 | Speculative Positioning | `cftc_net` | (long − short đầu cơ) / open interest |
| 21 | | `cftc_net_chg_4w` | thay đổi 20 phiên của (20) |

Công thức được **chép nguyên từ Module 3** (bộ đã đóng băng) và kiểm bằng test đối chiếu; không sửa riêng ở M1.

### 3.2. Vấn đề đã biết (kế thừa từ bộ của M3)

- `silver_ret_5` và `gold_silver_ratio_chg_5` đa cộng tuyến mạnh (|r| ≈ 0,87); trọng số/SHAP của hai feature kém ổn định.
- `y2_diff_5` ~ `fed_expect_spread_diff_5` và `ret_1` ~ `mom_2` tương quan ≈ 0,7.
- Tương quan từng feature với nhãn đều rất nhỏ (cỡ ngưỡng nhiễu).

---

## 4. Quy tắc chống rò rỉ (bắt buộc)

1. Không `bfill`, không `interpolate`, không `shift(−k)` ngoài dòng tính nhãn.
2. Giá trị ghi ngày d chỉ dùng từ phiên ≥ d + lag (bảng mục 2). Mọi chuỗi trừ giá vàng có lag ≥ 1.
3. GPR: mỗi phiên lấy max các ngày kể từ mốc phiên trước (thứ Hai gồm cả cuối tuần).
4. Forward fill không giới hạn (giống M3), nên nguồn ngừng cập nhật bị chặn ở Quality Gate theo tuổi quan sát cuối:
   7 ngày (mặc định), GPR 14, CFTC 16.
5. Bỏ 4 phiên sàn không chốt giá: 2006-09-04, 2007-01-02, 2023-11-23, 2025-07-04.
6. Quality Gate chạy **trước** khi ghi: thiếu nguồn, còn ô trống, feature có NaN/inf, `vol_20` ≤ 0,
   |`ret_1`| > 0,20, nguồn quá hạn ⇒ giữ Feature Store và file M3 cũ.
7. Kiểm bằng `pytest`: `tests/test_leakage.py` (kiểm theo thời điểm công bố), `tests/test_features.py`
   (cắt dữ liệu, đổi dữ liệu tương lai, đối chiếu snapshot của M3).

## Lịch sử dự báo (`forecast_history`)

Mỗi phiên một dòng, ghi sau mỗi lần ocl-xai dự báo (`python -m data_agent.forecast_history`, đã nằm trong `run_project.py`): `as_of`, `p1`/`p2`/`p3`, `expected_return`, `direction`, khoảng tin cậy 95%, `uncertainty`, `gold_price`, `implied_price`, `drift_detected`, `contexts` (JSON concept + bằng chứng), `natural_language`, `llm_used`, `origin` (`live` hoặc `log_import`) và `actual_return` (tự điền khi phiên kế tiếp có giá, lấy từ `features_daily.target_return`). Chạy lại cùng một phiên thì thay dòng, không mất `actual_return`. Dòng nhập từ `forecast_log.csv` (`--import-log`) chỉ có số, không có concept và lời giải thích.

## PostgreSQL (từ 2026-12-03)

Trong `data-pipeline/.env`: `DATABASE_URL=postgresql://user:password@localhost:5432/goldai`. Có biến này thì data-pipeline ghi và ocl-xai đọc từ PostgreSQL; để trống thì cả hai dùng file SQLite `data/raw/market_quotes_raw.sqlite` như cũ.

- Cài driver (cả hai venv): `pip install "psycopg[binary]"`.
- Server portable trên máy này nằm ở `%LOCALAPPDATA%\PostgreSQL-portable`, chỉ nghe `localhost`. Sau khi khởi động máy, trong `data-pipeline`: `powershell -ExecutionPolicy Bypass -File scripts\postgres.ps1` (`stop`, `status`).
- Chuyển dữ liệu cũ (một lần): `python -m scripts.migrate_to_postgres` (không sửa file SQLite, không ghi đè bảng đã có dữ liệu).
- Chạy test trên PostgreSQL: đặt `TEST_DATABASE_URL` trỏ tới database thử (`goldai_test`).
- File SQLite cũ không còn được cập nhật khi đã đặt `DATABASE_URL`.

Tên bảng và cột giữ nguyên như SQLite; cột số kiểu `DOUBLE PRECISION`, ngày và thời điểm vẫn là `TEXT`.

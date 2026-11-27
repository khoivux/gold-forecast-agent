# Data Catalog — Module 1

> Hiện trạng dữ liệu của M1 (cập nhật 2026-11-27), viết theo code hiện tại. Nguồn sự thật cho danh sách cột train là
> `data/processed/features_manifest.json` (`model_features`). Lịch sử thay đổi: `CHANGELOG_M1.md`.
> Tài liệu thiết kế cũ (đặc tả, kế hoạch 8 tuần, hướng dẫn nguồn, biên bản chốt feature) nằm ở `archive/`.

---

## 1. Luồng dữ liệu

```
APIs (yfinance, FRED, ALFRED, GPR, lịch Fed/BLS)
   │  data_agent/collector.py  (mỗi nguồn chạy độc lập, lỗi được ghi vào ingest_log)
   ▼
SQLite  data/raw/market_quotes_raw.sqlite        ← data_agent/storage.py
   │  data_agent/cleaner.py  (neo lịch vàng, publication lag, merge_asof có tolerance, ffill ≤ 3, KHÔNG bfill)
   ▼
Panel sạch point-in-time
   │  features/*.py  →  features/builder.py  →  data_agent/quality.py (Quality Gate: fail ⇒ giữ bản cũ)
   ▼
Feature Store  data/processed/features_point_in_time.{parquet,csv} + features_manifest.json + versions/
   │  features/export.py (đổi tên cột theo quy ước M2)
   ▼
M2 (train + SHAP)          M1 Agent / API / Streamlit đọc trực tiếp parquet
```

Chạy: `python -m scripts.backfill` (toàn bộ lịch sử) · `python -m data_agent.scheduler [--once]` (17:30 NY, T2–T6) ·
`python -m scripts.export_for_m2`.

---

## 2. Nguồn dữ liệu thô

| # | Nguồn | Mã / series | Thư viện | Key | Tần suất | Lag áp dụng | Bảng SQLite (tên cột) |
|---|---|---|---|---|---|---|---|
| 1 | Vàng COMEX (liên tục) | `GC=F` | yfinance | Không | Ngày (OHLC) | 0 (neo lịch) | `raw_market_quotes` (`gold`) |
| 2 | Dollar Index | `DX-Y.NYB` | yfinance | Không | Ngày | 0, ffill ≤ 3 | `raw_market_quotes` (`dxy`) |
| 3 | VIX | `^VIX` | yfinance | Không | Ngày | 0, ffill ≤ 3 | `raw_market_quotes` (`vix`) |
| 4 | S&P 500 | `^GSPC` | yfinance | Không | Ngày | 0, ffill ≤ 3 | `raw_market_quotes` (`sp500`) |
| 5 | Dầu WTI | `CL=F` | yfinance | Không | Ngày | 0, ffill ≤ 3 | `raw_market_quotes` (`oil`) |
| 6 | Bạc COMEX | `SI=F` | yfinance | Không | Ngày | 0, ffill ≤ 3 | `raw_market_quotes` (`silver`) |
| 7 | ETF vàng GLD (đối chiếu roll GC=F, không là feature) | `GLD` | yfinance | Không | Ngày | — | `raw_market_quotes` (`gld`) |
| 8 | Lợi suất 10Y | `DGS10` | fredapi | `FRED_API_KEY` | Ngày | 1 ngày | `raw_macro` (`us10y`) |
| 9 | Lợi suất 2Y | `DGS2` | fredapi | có | Ngày | 1 ngày | `raw_macro` (`us02y`) |
| 10 | Lợi suất thực TIPS 10Y | `DFII10` | fredapi | có | Ngày | 1 ngày | `raw_macro` (`tips_real_yield`) |
| 11 | Breakeven 10Y | `T10YIE` | fredapi | có | Ngày | 1 ngày | `raw_macro` (`breakeven_10y`) |
| 12 | Kỳ vọng lạm phát 5y5y | `T5YIFR` | fredapi | có | Ngày | 1 ngày | `raw_macro` (`t5yifr`) |
| 13 | Fed funds hiệu dụng | `DFF` | fredapi | có | Ngày | 1 ngày | `raw_macro` (`dff`) |
| 14 | Fed funds (tháng, dự phòng) | `FEDFUNDS` | fredapi | có | Tháng | 30 ngày | `raw_macro` (`fed_funds_rate`) |
| 15 | CPI | `CPIAUCSL` + ALFRED vintage | fredapi | có | Tháng | Ngày công bố thật (dự phòng 45 ngày) | `raw_macro` (`cpi`), `raw_macro_vintage` |
| 16 | Credit spread BAA−10Y | `BAA10Y` | fredapi | có | Ngày | 1 ngày | `raw_macro` (`credit_spread_baa10y`) |
| 17 | Financial Stress Index | `STLFSI4` | fredapi | có | Tuần | 7 ngày | `raw_macro` (`financial_stress_index`) |
| 18 | Gold volatility (GVZ) | `GVZCLS` | fredapi | có | Ngày | 1 ngày | `raw_macro` (`gvz`) |
| 19 | USD trọng số thương mại rộng | `DTWEXBGS` | fredapi | có | Ngày | 1 ngày | `raw_macro` (`usd_broad`) |
| 20 | Economic Policy Uncertainty | `USEPUINDXD` | fredapi | có | Ngày | 1 ngày | `raw_macro` (`epu_daily`) — chỉ dùng khi bật `USE_NEWS_FEATURES` |
| 21 | Geopolitical Risk (Caldara & Iacoviello) | `GPRD`, `GPRD_THREAT`, `GPRD_ACT` | requests (file .xls) | Không | Ngày | 1 ngày | `raw_gpr` |
| 22 | Lịch FOMC | federalreserve.gov | requests | Không | Sự kiện | Biết trước | `event_calendar` (`fomc`) |
| 23 | Lịch CPI / NFP | FRED release dates | fredapi | có | Sự kiện | Biết trước | `event_calendar` (`cpi`, `nfp`) |
| 24 | GDELT 1.0 Events (tuỳ chọn) | file daily `.export.CSV.zip` | requests | Không | Ngày | 1 ngày | `gdelt_events_daily` |

Bảng phụ: `ingest_log` (mỗi lần nạp: nguồn, số dòng, lỗi), `unmatured_predictions` (dự báo chờ đáo hạn để đẩy nhãn
sang M3). Các bảng raw có cột `ingested_at`. Bảng `news_evidence`, `kg_nodes`, `kg_edges` là dữ liệu cũ — code không
còn đọc/ghi.

**Lưu ý nguồn:** `GC=F` là hợp đồng nối không điều chỉnh roll (bước nhảy ở đầu tháng 2/4/6/8/10/12) — Quality Gate
đối chiếu với `GLD` (`cross_check_gold`). GPR được tác giả hiệu đính lại lịch sử nên không hoàn toàn point-in-time.

---

## 3. Feature Store

File `data/processed/features_point_in_time.parquet` (+ `.csv` cùng nội dung), mỗi dòng = một phiên giao dịch vàng.
Bỏ 30 phiên đầu (warm-up rolling). Bản hiện có: 5.952 phiên, 2003-02-14 → 2026-10-23, 48 cột:

- 4 cột hệ thống: `date`, `timestamp_utc` (17:00 New York → UTC), `gold_close`, `target_return_next_24h`
- **39 model features** (mục 3.1)
- 5 cột evidence `*_level` — **không dùng để train** (mục 3.2)

`features_manifest.json`: `model_features`, `evidence_columns`, `content_hash`, `git_sha`, số dòng, khoảng ngày,
tỉ lệ null 1.000 phiên gần nhất, kết quả Quality Gate. `versions/`: 10 bản parquet gần nhất theo hash.

### 3.1. 39 model features

Ký hiệu: P = giá đóng cửa; mọi phép tính chỉ dùng dữ liệu đến hết phiên t. Cột "Dạng": **D** = biến đổi dừng
(return/change/oscillator/tỉ lệ so với MA); **M** = mức (chưa biến đổi dừng, xem 3.3).

| Nhóm (concept) | Feature | Công thức | Dạng |
|---|---|---|---|
| Market Momentum | `gold_return_24h` | P_t / P_{t−1} − 1 | D |
| | `gold_momentum_7d` | P_t / P_{t−5} − 1 | D |
| | `gold_momentum_20d` | P_t / P_{t−20} − 1 | D |
| | `gold_rsi_14` | RSI Wilder 14 (0–100) | D |
| | `gold_macd_diff` | EMA12 − EMA26 − signal EMA9 (đơn vị USD) | D |
| Trend | `gold_dist_sma_20` | P_t / SMA20 − 1 | D |
| | `gold_dist_sma_50` | P_t / SMA50 − 1 | D |
| | `gold_sma_20_50_spread` | SMA20 / SMA50 − 1 | D |
| Volatility | `gold_volatility_30d` | std 30 phiên của ln(P_t/P_{t−1}) | D |
| | `gold_bb_width_20` | 4·std20(P) / SMA20 | D |
| | `gold_atr_14_pct` | ATR Wilder 14 (OHLC vàng) / P_t | D |
| USD | `dxy_return_24h` | DXY_t / DXY_{t−1} − 1 | D |
| | `dxy_momentum_7d` | DXY_t / DXY_{t−5} − 1 | D |
| | `dxy_volatility_14d` | std 14 phiên của `dxy_return_24h` | D |
| | `usd_broad_return_24h` | % thay đổi `DTWEXBGS` | D |
| Safe-Haven / rủi ro | `vix_change_24h` | % thay đổi VIX | D |
| | `vix_level` | VIX (bị chặn ~10–80) | M |
| | `sp500_return_24h` | % thay đổi S&P 500 | D |
| | `gvz_change_24h` | % thay đổi GVZ | D |
| Hàng hoá & kim loại | `oil_return_24h` | % thay đổi WTI | D |
| | `silver_return_24h` | % thay đổi bạc | D |
| | `gold_silver_ratio` | P_vàng / P_bạc | M |
| Lãi suất & chính sách | `us10y_yield_change_24h` | Δ1 phiên `us10y` (điểm %) | D |
| | `us02y_change_5d` | Δ5 phiên `us02y` | D |
| | `tips_real_yield` | `DFII10` | M |
| | `yield_curve_slope` | `us10y` − `us02y` | M |
| | `fed_funds_rate` | `DFF` (dự phòng `FEDFUNDS`) | M |
| Lạm phát | `cpi_yoy_latest` | % thay đổi 252 phiên của CPI đã căn ngày công bố | M |
| | `breakeven_10y` | `T10YIE` | M |
| | `t5yifr_change_5d` | Δ5 phiên `T5YIFR` | D |
| Căng thẳng tài chính | `credit_spread_baa10y` | `BAA10Y` | M |
| | `financial_stress_index` | `STLFSI4` | M |
| Địa chính trị | `geopolitical_risk_score` | GPRD chuẩn hoá min–max mở rộng (0–1) | D |
| | `gpr_threat_score` | GPRD_THREAT chuẩn hoá như trên | D |
| | `gpr_act_score` | GPRD_ACT chuẩn hoá như trên | D |
| Lịch sự kiện | `is_fomc_day` | 1 nếu phiên là ngày họp FOMC | D |
| | `is_cpi_day` | 1 nếu ngày công bố CPI | D |
| | `is_nfp_day` | 1 nếu ngày công bố NFP | D |
| | `days_to_next_event` | số ngày tới sự kiện FOMC/CPI/NFP kế tiếp (cắt ở 30) | D |

**Target** (`target_return_next_24h`) = P_{t+1} / P_t − 1 (phiên kế tiếp); dòng cuối là NaN vì chưa đáo hạn. Chỉ dùng
để train, không bao giờ là input.

### 3.2. Cột evidence (không train)

`dxy_level`, `sp500_level`, `oil_level`, `us10y_level`, `gold_sma_50_level` — mức thô để M2/Agent diễn giải
("DXY đang ở 104"). `vix_level` là model feature dù có hậu tố `_level`.

### 3.3. Feature tuỳ chọn (mặc định tắt, `USE_NEWS_FEATURES=true`)

`gdelt_tone_mean`, `gdelt_goldstein_mean`, `gdelt_conflict_share`, `gdelt_rus_usa_conflict_share` (GDELT Events,
từ 2018) và `epu_zscore` (z-score mở rộng của EPU). Không có trong bản parquet hiện tại.

### 3.4. Vấn đề đã biết

- 9 feature dạng **M** trái nguyên tắc "model dùng feature dừng"; nên đổi sang Δ/z-score nếu M2 dùng mô hình tuyến tính.
- `export_for_m2` xuất kèm `date` và 5 cột `*_level`; M2 phải lấy danh sách cột train từ `features_manifest.json`.
- Tên cột nội bộ (`timestamp_utc`, `gold_close`, `target_return_next_24h`) được đổi thành `timestamp`, `gold_price`,
  `target_return` ở bản export.

---

## 4. Quy tắc chống rò rỉ (bắt buộc)

1. Không `bfill`, không `interpolate`, không `shift(−k)` ngoài target.
2. `ffill` tối đa 3 phiên (`FFILL_LIMIT`), chỉ cho giá các tài sản lệch lịch nghỉ lễ.
3. Mỗi chuỗi vĩ mô dịch theo ngày khả dụng (lag ở mục 2) rồi `merge_asof(direction="backward")` với **tolerance**:
   daily 7 ngày, tuần 21, CPI 60, FEDFUNDS 45 — quá hạn ⇒ NaN để Quality Gate bắt nguồn ngừng cập nhật.
4. CPI dùng ngày công bố thật từ ALFRED; GPR, GDELT dùng từ phiên t+1.
5. Chuẩn hoá GPR bằng min/max mở rộng (chỉ quá khứ).
6. Quality Gate (`data_agent/quality.py`) chạy **trước** khi ghi; fail ⇒ giữ Feature Store cũ.
7. Kiểm bằng `pytest` (`tests/test_leakage.py`, `tests/test_pipeline_p0.py`: đổi dữ liệu tương lai không được làm đổi
   feature quá khứ).

# 🎯 CHỐT FEATURE M1 → M2 & ĐÁNH GIÁ KHẢ THI `concepts.yaml`

> ⚠️ **Cập nhật 2026-11-27:** M1 đã **bỏ `news_evidence`** (GDELT DOC + FinBERT/lexicon), `get_top_news()`, intent tin tức của Agent và nút Event/Entity từ bài báo trong Knowledge Graph. Các mục bên dưới nói về bài báo, `russia_us_conflict_intensity`, `news_sentiment_mean`, `news_volume` là **lịch sử thiết kế, không còn hiệu lực**. Toàn bộ **Knowledge Graph** (`knowledge_graph/`, `kg_nodes`/`kg_edges`, tool KG) và Evidence Store cũng đã bỏ. Xem `docs/CHANGELOG_M1.md` (2026-11-27).

> **Ngày:** 2026-10-06 · **Phạm vi:** Module 1 (Data) ↔ Module 2 (ML + XAI)
> **Nguồn đã đọc:** `module-2/flow_M2_.md`, `module-2/m1_m2_full_analysis.md`, `module-2/config/concepts.yaml`,
> `module-2/CONCEPT.md`, `module-1/data_catalog.md`, `module-1/features/*.py`, `module-1/data_agent/config.py`

---

## 0. TÓM TẮT QUYẾT ĐỊNH (TL;DR)

| # | Quyết định | Lý do |
|:-:|---|---|
| 1 | **Tần suất = DAILY** (1 dòng = 1 phiên, chốt 17:00 New York), horizon = phiên kế tiếp (~24h) | Toàn bộ nguồn M1 (yfinance daily, FRED, GPR, GDELT) là daily. yfinance 1h chỉ có ~730 ngày, macro/GPR không có hourly → **hourly không khả thi** |
| 2 | **Model dùng feature dừng (stationary)**: return, change, oscillator, ratio, khoảng cách tới MA | Tránh model học "mức giá" (non-stationary) → overfit, sai khi giá vàng vượt vùng train |
| 3 | **Evidence dùng thêm cột mức thô `*_level`** (loại khỏi training) | Giải quyết xung đột "returns vs raw" ở §6.2 của `m1_m2_full_analysis.md` |
| 4 | **Tên cột theo convention M1** (`gold_rsi_14`, `dxy_return_24h`...) — M2 sửa YAML | M1 đã có data thật 22 features; đổi YAML rẻ hơn đổi pipeline |
| 5 | Export đúng quy ước AGENTS.md: `timestamp`, `gold_price`, `target_return` | Hiện M1 xuất `timestamp_utc`, `gold_close`, `target_return_next_24h` → lệch quy ước |
| 6 | **Bộ feature chốt = 22 (có sẵn) + 13 (bổ sung Tier 2) = 35 model features + 5 evidence columns** | Đủ 11 concept, ~5.9k dòng daily → tỉ lệ dòng/feature ≈ 170 (an toàn) |
| 7 | **Loại bỏ** `social_buzz`, `momentum_1h/6h`, `macro_surprise`; **thay bằng proxy** cho `fed_speech_score`, `crisis_indicator`, `sanctions_score` | Không có nguồn miễn phí / không khả thi với dữ liệu daily |

---

# PHẦN 1 — CHỐT DANH SÁCH FEATURE

## 1.1. Hiện trạng

| Hạng mục | M2 kỳ vọng (sample data + YAML) | M1 thực tế (`features_point_in_time.parquet`) |
|---|---|---|
| Tần suất | Hourly | **Daily** |
| Số feature | 28 (+ 6 event-driven trong YAML) | **22** (`builder.py`; `data_catalog.md` ghi 26 cột gồm cả date/timestamp/target/gold_close) |
| Kiểu giá trị | Mức thô (`dxy=98.4`, `sma_7=$1402`) | Return / change / oscillator |
| Tên cột thời gian / target | `timestamp`, `gold_price`, `target_return` | `timestamp_utc`, `gold_close`, `target_return_next_24h` |
| Khớp tên hoàn toàn | — | 1/28 (`news_volume`) |

## 1.2. Tier 1 — GIỮ NGUYÊN 22 feature M1 đang có ✅

| Feature | Concept (YAML mới) | Unit evidence | Ghi chú |
|---|---|---|---|
| `gold_return_24h` | Market Momentum | `percent` | thay `momentum_24h` |
| `gold_momentum_7d` | Market Momentum | `percent` | |
| `gold_rsi_14` | Market Momentum | `rsi` | thay `rsi_14` |
| `gold_macd_diff` | Market Momentum | `raw` | thay `macd`, `macd_signal` (histogram đã gộp cả 2) |
| `gold_volatility_30d` | Volatility | `percent` | thay `volatility_24h/72h` |
| `dxy_return_24h` | USD Weakness | `percent` | thay `dxy` |
| `dxy_momentum_7d` | USD Weakness | `percent` | |
| `dxy_volatility_14d` | USD Weakness | `percent` | |
| `vix_change_24h` | Safe-Haven Demand | `percent` | thay `vix` |
| `sp500_return_24h` | Safe-Haven Demand | `percent` | thay `sp500` |
| `oil_return_24h` | Energy & Inflation | `percent` | thay `crude_oil` |
| `silver_return_24h` | Precious Metals | `percent` | concept mới |
| `gold_silver_ratio` | Precious Metals | `raw_value` | concept mới |
| `us10y_yield_change_24h` | Real Yield Pressure | `raw` (điểm %) | **không** dùng `percent` (đã là điểm %, ×100 sẽ sai) |
| `tips_real_yield` | Real Yield Pressure | `raw_value` | **real yield đúng nghĩa** — YAML hiện chưa có |
| `yield_curve_slope` | Real Yield Pressure | `raw_value` | |
| `fed_funds_rate` | Real Yield Pressure | `raw_value` | thay `fed_rate` |
| `cpi_yoy_latest` | Energy & Inflation | `percent` | concept mới |
| `geopolitical_risk_score` | Geopolitical Risk | `gpr_scale` [0,1] | thay `gpr_index` — **phải sửa thresholds** |
| `russia_us_conflict_intensity` | Geopolitical Risk | `conflict_scale` [0,1] | thay `conflict_intensity` |
| `news_sentiment_mean` | Market Sentiment | `raw` | thay `sentiment_score` |
| `news_volume` | Market Sentiment | `raw_value` | khớp sẵn — đổi template "bài/giờ" → "bài/ngày" |

## 1.3. Tier 2 — BỔ SUNG 13 feature (ưu tiên, từ dữ liệu đã có hoặc FRED miễn phí) 🟡

| # | Feature mới | Công thức | Concept | Dữ liệu nguồn | Effort |
|:-:|---|---|---|---|:-:|
| 1 | `gold_dist_sma_20` | `close / SMA20 − 1` | Trend Indicators | `gold_close` có sẵn | 🟢 15' |
| 2 | `gold_dist_sma_50` | `close / SMA50 − 1` | Trend Indicators | có sẵn | 🟢 15' |
| 3 | `gold_sma_20_50_spread` | `SMA20 / SMA50 − 1` (golden/death cross) | Trend Indicators | có sẵn | 🟢 15' |
| 4 | `gold_momentum_20d` | `pct_change(20)` | Market Momentum | có sẵn | 🟢 5' |
| 5 | `gold_bb_width_20` | `4·std20 / SMA20` | Volatility | có sẵn | 🟢 15' |
| 6 | `gold_atr_14_pct` | `ATR14 / close` | Volatility | `high/low` có trong `raw_market_quotes`, cleaner chưa pivot | 🟡 1h |
| 7 | `vix_level` | VIX close (bị chặn 10–80, gần dừng) | Safe-Haven Demand | `vix_close` có sẵn | 🟢 5' |
| 8 | `breakeven_10y` | FRED `T10YIE` | Energy & Inflation | **đã collect** nhưng chưa đưa vào feature | 🟢 5' |
| 9 | `us02y_change_5d` | `us02y.diff(5)` — proxy kỳ vọng chính sách Fed | Real Yield Pressure | `us02y` có sẵn | 🟢 5' |
| 10 | `gpr_threat_score` / `gpr_act_score` | expanding min-max của `gprd_threat`, `gprd_act` | Geopolitical Risk | đã lưu trong `raw_gpr`, cleaner chỉ đọc `gprd` | 🟡 45' |
| 11 | `financial_stress_index` | FRED `STLFSI4` (weekly, lag 7d) | Financial Stress | FRED miễn phí | 🟡 30' |
| 12 | `credit_spread_baa10y` | FRED `BAA10Y` (daily, lag 1d) | Financial Stress | FRED miễn phí | 🟢 15' |

> [!NOTE]
> #10 là 2 cột → tổng Tier 2 = **13 cột**; nếu bỏ `gold_atr_14_pct` (tuỳ chọn) còn 12. Tổng effort Tier 2: **~4–5 giờ** code + test.

## 1.4. Evidence-only columns — KHÔNG đưa vào model 📎

Dùng để Evidence Mapper hiển thị con số "người đọc hiểu" (DXY = 98.4 thay vì −0.012).

| Cột | Ý nghĩa | Dùng cho evidence của |
|---|---|---|
| `dxy_level` | DXY close | `dxy_return_24h`, `dxy_momentum_7d` |
| `sp500_level` | S&P 500 close | `sp500_return_24h` |
| `oil_level` | WTI close ($/barrel) | `oil_return_24h` |
| `us10y_level` | Lợi suất 10Y (%) | `us10y_yield_change_24h` |
| `gold_sma_50_level` | SMA50 giá vàng ($) | `gold_dist_sma_50` |

> [!IMPORTANT]
> M2 phải thêm rule loại trừ cột hậu tố `_level` trong `models/data_utils.py` (`exclude_cols`). Nếu không, model sẽ học trên mức thô non-stationary.

## 1.5. Tier 3 — LOẠI BỎ hoặc THAY PROXY ❌

| Feature YAML cũ | Quyết định | Lý do | Thay bằng |
|---|---|---|---|
| `sma_7/24/72`, `ema_12/26` | ❌ Loại (dạng mức) | Non-stationary, đơn vị "giờ" vô nghĩa với daily | `gold_dist_sma_20/50`, `gold_sma_20_50_spread` |
| `momentum_1h`, `momentum_6h` | ❌ Loại | Không có dữ liệu intraday | `gold_return_24h`, `gold_momentum_7d/20d` |
| `macd`, `macd_signal` | 🔄 Gộp | Histogram = macd − signal, đủ thông tin | `gold_macd_diff` |
| `volatility_72h` | 🔄 Thay | | `gold_volatility_30d`, `gold_atr_14_pct` |
| `social_buzz` | ❌ Loại | Twitter/X API trả phí, Reddit API giới hạn; không có lịch sử | — |
| `sanctions_score` | 🔄 Proxy (Tier 3, tuỳ chọn) | Không có index chuẩn; tin quá thưa | Gộp vào lexicon `russia_us_conflict_intensity` (đã có từ "sanction") |
| `fed_speech_score` | 🔄 Proxy | Cần scrape FOMC + classifier hawkish/dovish → 2–3 ngày, rủi ro cao | `us02y_change_5d` (thị trường đã "định giá" giọng điệu Fed) |
| `macro_surprise` | ❌ Loại | Cần dữ liệu consensus (Bloomberg/Investing — trả phí/cấm scrape) | — |
| `crisis_indicator` | 🔄 Proxy chuẩn học thuật | | `financial_stress_index` (STLFSI4), `credit_spread_baa10y` |

## 1.6. Bộ feature cuối cùng theo concept (35 model features)

```
USD Weakness          : dxy_return_24h, dxy_momentum_7d, dxy_volatility_14d                       (3)
Real Yield Pressure   : tips_real_yield, us10y_yield_change_24h, yield_curve_slope,
                        fed_funds_rate, us02y_change_5d                                             (5)
Safe-Haven Demand     : vix_change_24h, vix_level, sp500_return_24h                                 (3)
Energy & Inflation    : oil_return_24h, cpi_yoy_latest, breakeven_10y                               (3)
Precious Metals       : silver_return_24h, gold_silver_ratio                                        (2)
Market Momentum       : gold_return_24h, gold_momentum_7d, gold_momentum_20d,
                        gold_rsi_14, gold_macd_diff                                                 (5)
Trend Indicators      : gold_dist_sma_20, gold_dist_sma_50, gold_sma_20_50_spread                   (3)
Volatility            : gold_volatility_30d, gold_bb_width_20, gold_atr_14_pct                      (3)
Market Sentiment      : news_sentiment_mean, news_volume                         [event-driven]     (2)
Geopolitical Risk     : geopolitical_risk_score, gpr_threat_score, gpr_act_score,
                        russia_us_conflict_intensity                             [event-driven]     (4)
Financial Stress      : financial_stress_index, credit_spread_baa10y                                (2)
                                                                                         TỔNG  = 35*
```
\* 35 = 22 (Tier 1) + 13 (Tier 2); tối thiểu 34 nếu bỏ `gold_atr_14_pct`. Mọi feature đều có công thức & nguồn rõ ràng.

---

# PHẦN 2 — ĐÁNH GIÁ KHẢ THI `concepts.yaml`

## 2.1. Đánh giá theo từng concept

| Concept (YAML hiện tại) | Feature YAML | M1 có? | Khả thi | Hành động |
|---|---|:-:|:-:|---|
| USD Weakness | `dxy` | ⚠️ dạng return | ✅ Cao | Đổi tên → `dxy_*`; template `percent` |
| Real Yield Pressure | `us_10y_yield`, `fed_rate` | ⚠️ đổi tên | ✅ Cao | Thêm `tips_real_yield` (đúng "real yield"), `yield_curve_slope`, `us02y_change_5d` |
| Safe-Haven Demand | `vix`, `sp500` | ⚠️ dạng return | ✅ Cao | `vix_change_24h`, `vix_level`, `sp500_return_24h` |
| Energy Market | `crude_oil` | ⚠️ dạng return | ✅ Cao | Mở rộng thành **Energy & Inflation** (+CPI, breakeven) |
| Market Momentum | `rsi_14`, `momentum_*`, `macd*` | ⚠️ một phần | ✅ Cao | Đổi tên, bỏ 1h/6h |
| Trend Indicators | `sma_*`, `ema_*` | ❌ | ✅ Cao (Tier 2) | Thay bằng khoảng cách tới MA |
| Volatility | `volatility_*`, `bb_width` | ⚠️ một phần | ✅ Cao (Tier 2) | `gold_volatility_30d` + BB width + ATR |
| Market Sentiment | `sentiment_score`, `news_volume`, `social_buzz` | ⚠️ thưa | 🟡 **Thấp cho training** | Bỏ `social_buzz`; đánh dấu event-driven (xem 2.3) |
| Geopolitical Risk | `gpr_index`, `conflict_intensity`, `sanctions_score` | ⚠️ khác scale | ✅ Trung bình–Cao | **Sửa thresholds**, thêm threat/act |
| Financial News Impact | `fed_speech_score`, `macro_surprise`, `crisis_indicator` | ❌ | 🔴 **Không khả thi nguyên bản** | Đổi thành **Financial Stress** với proxy FRED |
| *(mới)* Precious Metals | — | ✅ có sẵn | ✅ Cao | Thêm concept cho `silver_return_24h`, `gold_silver_ratio` (đang "mồ côi") |

**Tổng kết:** 8/10 concept khả thi ngay sau khi đổi tên/bổ sung Tier 2; 1 concept khả thi nhưng yếu (Sentiment); 1 concept phải thiết kế lại (Financial News → Financial Stress).

## 2.2. Lỗi cấu trúc trong YAML cần sửa (không chỉ đổi tên)

| # | Lỗi | Hậu quả | Sửa |
|:-:|---|---|---|
| 1 | Template `raw_value` cho cột return (`"DXY ở mức {value:.1f}"`) | Hiển thị "DXY ở mức −0.0" → **vô nghĩa** | Dùng `unit: percent` + câu "tăng/giảm X%" |
| 2 | `gpr_index` thresholds `75/50` trong khi M1 scale **[0,1]** | GPR **không bao giờ** đạt "cao" → XAI luôn nói "ổn định" | Hiệu chỉnh theo phân vị dữ liệu thật (đề xuất p90 ≈ high, p75 ≈ moderate; tạm `0.35/0.20` – cần đo lại) |
| 3 | `conflict_intensity` thresholds `60/30`, scale thực **[0,1]** | Tương tự | `0.6 / 0.3` |
| 4 | Template "bài/giờ", "SMA 7h", "Momentum 1h" | Sai đơn vị sau khi chốt daily | "bài/ngày", "7 phiên", "20 phiên" |
| 5 | `percent` cho `us10y_yield_change_24h` (nếu áp nhầm) | ×100 → "+5%" thay vì "+0.05 điểm %" | Dùng `raw` với `"{value:+.2f} điểm %"` |
| 6 | `positive_direction` khai báo nhưng code chưa dùng | Không lỗi, nhưng mất cơ hội diễn giải chiều tác động | Phase 2: Context Engine dùng để gắn nhãn "hỗ trợ/cản trở vàng" |
| 7 | Không có validator YAML ↔ parquet | Sai tên = feature bị bỏ qua âm thầm | Thêm `scripts/validate_concepts.py` (xem §3) |
| 8 | Không có cơ chế lấy giá trị hiển thị từ cột khác | Không dùng được `*_level` | Thêm trường tuỳ chọn `display_feature` (cần sửa ~10 dòng `xai/evidence.py`) |

## 2.3. Rủi ro lớn: news features quá thưa ⚠️

- `news_evidence` chỉ có **163 bài** (GDELT DOC API chỉ trả ~3 tháng gần nhất).
- Feature matrix có ~5.9k dòng (từ 2003) → **> 97% dòng** `news_sentiment_mean = 0`, `news_volume = 0`.
- Hệ quả: model gần như không học được gì từ news; SHAP ≈ 0 → Market Sentiment hầu như không bao giờ xuất hiện trong giải thích, và **phân phối train ≠ inference** (inference luôn có tin).

| Phương án | Mô tả | Effort | Khuyến nghị |
|---|---|:-:|:-:|
| A. Giữ, đánh dấu event-driven | `is_event_driven: true`, default 0 | 5' | ✅ Ngắn hạn |
| B. Dùng news làm **evidence**, không làm feature | Agent/LLM trích tiêu đề bài báo khi giải thích concept Geopolitical/Sentiment | 1–2h | ✅ **Chính** |
| C. Backfill GDELT GKG qua BigQuery (free 1TB/tháng) | Lấy tone/volume daily từ 2015 | 1–2 ngày | 🟡 Nếu còn thời gian |
| D. Cắt train window về giai đoạn có news | Mất gần hết dữ liệu | — | ❌ |

## 2.4. Đánh giá tổng thể

| Tiêu chí | Điểm | Nhận xét |
|---|:-:|---|
| Kiến trúc YAML (gom SHAP + template) | ⭐⭐⭐⭐ | Hợp lý, linh hoạt, không cần sửa code khi thêm feature |
| Khớp dữ liệu thực M1 | ⭐ | 1/28 khớp tên; sai scale & đơn vị |
| Khả thi sau khi sửa theo tài liệu này | ⭐⭐⭐⭐ | 10/11 concept có dữ liệu thật |
| Rủi ro còn lại | 🟡 | News thưa, thresholds GPR cần hiệu chỉnh từ data |

---

# PHẦN 3 — PHƯƠNG ÁN ĐỀ XUẤT

## 3.1. So sánh 3 phương án

| | **A. M2 tự thích nghi** | **B. Contract-first (KHUYẾN NGHỊ)** | **C. Chuyển sang hourly** |
|---|---|---|---|
| Nội dung | M2 chỉ đổi tên YAML theo 22 cột M1 | M1 bổ sung Tier 2 + `*_level` + đổi tên export; M2 viết lại YAML + validator | M1 thu thập lại dữ liệu 1h |
| Effort | ~0.5 ngày | ~2 ngày (chia đôi M1/M2) | > 1 tuần |
| Concept đầy đủ | 6/10 (thiếu Trend, Stress, nửa Volatility) | **11/11** | — |
| Evidence đọc được | Chỉ dạng % | % + mức thô | — |
| Rủi ro | Giải thích nghèo nàn | Thấp | 🔴 yfinance 1h chỉ 730 ngày; macro/GPR không có hourly |
| Kết luận | Dùng làm bước 1 để unblock | ✅ **Chọn** | ❌ Loại |

## 3.2. Kế hoạch triển khai phương án B

```mermaid
graph LR
    S1["B1 - Chốt contract<br/>(tài liệu này)"] --> S2["B2 - M1: export chuẩn<br/>timestamp, gold_price, target_return"]
    S2 --> S3["B3 - M1: Tier 2 + level cols"]
    S1 --> S4["B4 - M2: viết lại concepts.yaml v2"]
    S3 --> S5["B5 - Validator YAML vs parquet"]
    S4 --> S5
    S5 --> S6["B6 - M2: train trên data thật<br/>+ hiệu chỉnh thresholds"]
    S6 --> S7["B7 - Cập nhật FeaturesInput API"]
```

| Bước | Việc | Ai | File | Effort | Ưu tiên |
|:-:|---|:-:|---|:-:|:-:|
| B1 | Thống nhất tài liệu này | M1+M2 | — | 30' | 🔴 |
| B2 | Export cột `timestamp`, `gold_price`, `target_return` (giữ alias cũ 1 thời gian) | M1 | `features/builder.py` | 30' | 🔴 |
| B3a | Trend/Momentum/Volatility Tier 2 (#1–5) | M1 | `features/gold_features.py` | 1h | 🔴 |
| B3b | `vix_level`, `breakeven_10y`, `us02y_change_5d` | M1 | `gold_features.py`, `macro_features.py` | 30' | 🔴 |
| B3c | Thêm FRED `STLFSI4`, `BAA10Y` vào `FRED_SERIES` + feature | M1 | `data_agent/config.py`, `macro_features.py` | 45' | 🟡 |
| B3d | Cleaner đọc `gprd_threat/act` → 2 feature | M1 | `data_agent/cleaner.py`, `sentiment_features.py` | 45' | 🟡 |
| B3e | Pivot `high/low` → `gold_atr_14_pct` | M1 | `cleaner.py`, `gold_features.py` | 1h | 🟢 |
| B3f | Cột evidence `*_level` | M1 | `builder.py` | 20' | 🔴 |
| B4 | Viết lại `concepts.yaml` v2 (draft §3.3) | M2 | `config/concepts.yaml` | 1h | 🔴 |
| B4b | `exclude_cols` loại `*_level`; `display_feature` trong evidence | M2 | `models/data_utils.py`, `xai/evidence.py` | 1h | 🔴 |
| B5 | Validator: mọi feature YAML ∈ parquet, mọi feature parquet (trừ `_level`) ∈ YAML | M2 | `scripts/validate_concepts.py` | 45' | 🟡 |
| B6 | Train lại (TimeSeriesSplit), đo phân vị GPR/conflict → set thresholds | M2 | — | 2h | 🔴 |
| B7 | Cập nhật Pydantic `FeaturesInput` = 34–35 feature | M2 | `api/xai_routes.py` | 30' | 🟡 |
| B8 | Cập nhật `CONCEPT.md`, `data_catalog.md` | M1+M2 | — | 20' | 🟢 |

**Tổng:** M1 ≈ 5h · M2 ≈ 6h → hoàn tất trong ~2 ngày làm việc.

## 3.3. Draft `concepts.yaml` v2 (trích các concept thay đổi chính)

```yaml
concepts:

  USD Weakness:
    description: "USD suy yếu → hỗ trợ giá vàng (vàng định giá bằng USD)"
    positive_direction: gold_bearish_when_up      # DXY tăng → vàng giảm
    features: [dxy_return_24h, dxy_momentum_7d, dxy_volatility_14d]
    evidence_templates:
      dxy_return_24h:
        positive: "DXY tăng +{abs_pct:.2f}% trong phiên (về {display:.1f})"
        negative: "DXY giảm -{abs_pct:.2f}% trong phiên (về {display:.1f})"
        unit: percent
        display_feature: dxy_level                 # cần sửa evidence.py
      dxy_momentum_7d:
        positive: "DXY tăng +{abs_pct:.2f}% trong 1 tuần"
        negative: "DXY giảm -{abs_pct:.2f}% trong 1 tuần"
        unit: percent
      dxy_volatility_14d:
        positive: "Biến động DXY 14 ngày = {abs_pct:.2f}%"
        negative: "Biến động DXY 14 ngày = {abs_pct:.2f}%"
        unit: percent

  Real Yield Pressure:
    description: "Lợi suất thực giảm → giảm chi phí cơ hội giữ vàng"
    positive_direction: gold_bearish_when_up
    features: [tips_real_yield, us10y_yield_change_24h, yield_curve_slope,
               fed_funds_rate, us02y_change_5d]
    evidence_templates:
      tips_real_yield:
        positive: "Lợi suất thực TIPS 10Y = {value:.2f}%"
        negative: "Lợi suất thực TIPS 10Y âm ({value:.2f}%) — rất hỗ trợ vàng"
        unit: raw_value
      us10y_yield_change_24h:
        positive: "Lợi suất 10Y tăng {value:+.2f} điểm %"
        negative: "Lợi suất 10Y giảm {value:+.2f} điểm %"
        unit: raw
      us02y_change_5d:
        positive: "Lợi suất 2Y tăng {value:+.2f} điểm % / tuần (kỳ vọng Fed diều hâu)"
        negative: "Lợi suất 2Y giảm {value:+.2f} điểm % / tuần (kỳ vọng Fed bồ câu)"
        unit: raw
      # yield_curve_slope, fed_funds_rate: raw_value tương tự

  Trend Indicators:
    description: "Vị trí giá vàng so với các đường trung bình động"
    positive_direction: trend_following
    features: [gold_dist_sma_20, gold_dist_sma_50, gold_sma_20_50_spread]
    evidence_templates:
      gold_dist_sma_50:
        positive: "Giá vàng cao hơn SMA50 +{abs_pct:.2f}% (xu hướng tăng)"
        negative: "Giá vàng thấp hơn SMA50 -{abs_pct:.2f}% (xu hướng giảm)"
        unit: percent
      gold_sma_20_50_spread:
        positive: "SMA20 nằm trên SMA50 (+{abs_pct:.2f}%) — golden cross"
        negative: "SMA20 nằm dưới SMA50 (-{abs_pct:.2f}%) — death cross"
        unit: percent

  Geopolitical Risk:
    description: "Rủi ro địa chính trị → nhu cầu vàng trú ẩn tăng"
    positive_direction: gold_bullish
    is_event_driven: true
    features: [geopolitical_risk_score, gpr_threat_score, gpr_act_score,
               russia_us_conflict_intensity]
    default_values: {russia_us_conflict_intensity: 0.0}
    evidence_templates:
      geopolitical_risk_score:
        high: "⚠️ Rủi ro địa chính trị CAO (GPR = {value:.2f})"
        moderate: "Rủi ro địa chính trị tăng (GPR = {value:.2f})"
        low: "Địa chính trị ổn định (GPR = {value:.2f})"
        unit: gpr_scale                 # thang [0,1]
        thresholds: {high: 0.35, moderate: 0.20}   # TẠM — hiệu chỉnh theo p90/p75 ở B6
      russia_us_conflict_intensity:
        high: "⚠️ Căng thẳng Nga–Mỹ CAO ({value:.2f})"
        moderate: "Có tín hiệu căng thẳng Nga–Mỹ ({value:.2f})"
        low: "Không có xung đột siêu cường đáng kể"
        unit: conflict_scale
        thresholds: {high: 0.6, moderate: 0.3}

  Financial Stress:                     # thay "Financial News Impact"
    description: "Căng thẳng hệ thống tài chính → dòng tiền trú ẩn vào vàng"
    positive_direction: gold_bullish
    features: [financial_stress_index, credit_spread_baa10y]
    evidence_templates:
      financial_stress_index:
        high: "⚠️ Chỉ số căng thẳng tài chính St. Louis Fed CAO ({value:.2f})"
        moderate: "Căng thẳng tài chính trên trung bình ({value:.2f})"
        low: "Hệ thống tài chính ổn định ({value:.2f})"
        unit: stress_scale              # STLFSI: 0 = bình thường
        thresholds: {high: 1.0, moderate: 0.0}
      credit_spread_baa10y:
        positive: "Chênh lệch tín dụng BAA–10Y = {value:.2f} điểm %"
        negative: "Chênh lệch tín dụng BAA–10Y = {value:.2f} điểm %"
        unit: raw_value

  Precious Metals:                      # concept mới
    description: "Diễn biến kim loại quý cùng nhóm & định giá tương đối vàng/bạc"
    positive_direction: context_dependent
    features: [silver_return_24h, gold_silver_ratio]
    evidence_templates:
      silver_return_24h:
        positive: "Giá bạc tăng +{abs_pct:.2f}%"
        negative: "Giá bạc giảm -{abs_pct:.2f}%"
        unit: percent
      gold_silver_ratio:
        positive: "Tỷ lệ Vàng/Bạc = {value:.1f}"
        negative: "Tỷ lệ Vàng/Bạc = {value:.1f}"
        unit: raw_value
```

> [!WARNING]
> `display_feature` và `unit: stress_scale` **chưa được hỗ trợ** trong `xai/evidence.py` hiện tại. Nếu M2 chưa sửa code, bỏ `display_feature` và dùng `thresholds` (logic threshold-based đã có) — YAML vẫn chạy được.

## 3.4. Tiêu chí hoàn thành (Definition of Done)

- [ ] `features_point_in_time.parquet` có `timestamp`, `gold_price`, `target_return` + 34–35 feature + 5 cột `*_level`
- [ ] Validator báo 0 feature "mồ côi" (có trong parquet nhưng không thuộc concept) và 0 feature "ma" (có trong YAML nhưng không có trong parquet)
- [ ] Train bằng `TimeSeriesSplit` trên data thật, Directional Accuracy > baseline 50%
- [ ] `/explain` trả evidence đọc được (không còn "DXY ở mức -0.0")
- [ ] Thresholds GPR/conflict được hiệu chỉnh từ phân vị thực và ghi vào YAML

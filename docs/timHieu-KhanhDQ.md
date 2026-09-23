# KIẾN TRÚC HỆ THỐNG — AI Agent dự đoán giá vàng với Online/Continual Learning và XAI

> Tài liệu kiến trúc đầy đủ: nguồn dữ liệu → định dạng → luồng hoạt động → model → continual learning → XAI → công nghệ.
> Bổ sung cho [README.md](README.md) (mục tiêu & phạm vi) và [`docs/`](docs/).
>
> Cập nhật: 2026-09-23 · Các con số trong §1 đã được **kiểm chứng thực tế** bằng cách gọi API trong ngày này.

---

## Mục lục

1. [Nguồn dữ liệu](#1-nguồn-dữ-liệu)
2. [Định dạng dữ liệu](#2-định-dạng-dữ-liệu)
3. [Target và căn giờ](#3-target-và-căn-giờ)
4. [Feature](#4-feature)
5. [Chống data leakage](#5-chống-data-leakage)
6. [Chia dữ liệu](#6-chia-dữ-liệu)
7. [Tầng model](#7-tầng-model)
8. [Online learning](#8-online-learning)
9. [Continual learning](#9-continual-learning)
10. [Drift detection](#10-drift-detection)
11. [XAI](#11-xai)
12. [Agent & LLM](#12-agent--llm)
13. [Kiến trúc tiến trình & schema](#13-kiến-trúc-tiến-trình--schema)
14. [Công nghệ](#14-công-nghệ)
15. [Cấu trúc repository](#15-cấu-trúc-repository)
16. [Ma trận thí nghiệm](#16-ma-trận-thí-nghiệm)
17. [Quyết định còn mở & rủi ro](#17-quyết-định-còn-mở--rủi-ro)

---

## 1. Nguồn dữ liệu

### 1.1. Nguồn chính — miễn phí, không cần API key ✅ đã kiểm chứng 23/09/2026

| Chuỗi | Mã / URL | Nguồn | Có từ | Số phiên ≥2004 | Publication lag |
|---|---|---|---|---|---|
| **Vàng PM fix** | `prices.lbma.org.uk/json/gold_pm.json` | LBMA | 1968-04-01 | 5.698 | ~0 |
| Vàng AM fix | `.../gold_am.json` | LBMA | 1968-01-02 | 5.742 | ~0 |
| Bạc | `.../silver.json` | LBMA | 1968-01-02 | 5.742 | ~0 |
| **Real yield 10Y** | `DFII10` | FRED | **2003-01-02** | 5.684 | 1 ngày |
| Nominal 10Y | `DGS10` | FRED | 1962 | 5.684 | 1 ngày |
| Breakeven inflation | `T10YIE` | FRED | 2003 | 5.685 | 1 ngày |
| VIX | `VIXCLS` | FRED | 1990 | 5.749 | 1 ngày |
| Dầu WTI | `DCOILWTICO` | FRED | 1986 | 5.501 | **~1 tuần** ⚠️ |
| EUR/USD | `DEXUSEU` | FRED | 1999 | 5.694 | 1 ngày |
| USD/JPY | `DEXJPUS` | FRED | 1971 | 5.694 | 1 ngày |
| GBP/USD | `DEXUSUK` | FRED | 1971 | — | 1 ngày |
| Cổ phiếu | `NASDAQCOM` | FRED | 1971 | 5.716 | 1 ngày |
| CPI | `CPIAUCSL` | FRED | 1947 | tháng | **2–6 tuần** |
| Thất nghiệp | `UNRATE` | FRED | 1948 | tháng | 2–4 tuần |
| Fed funds rate | `FEDFUNDS` | FRED | 1954 | tháng | 2–4 tuần |

**Cấu trúc LBMA JSON:** `{"d":"2026-09-22","v":[4329.55, 3240.67, 3780.13]}` → `v = [USD, GBP, EUR]`, đơn vị USD/troy oz.

**URL tải FRED (không cần key):** `https://fred.stlouisfed.org/graph/fredgraph.csv?id=<MÃ>`

### 1.2. Bốn cạm bẫy đã phát hiện khi kiểm chứng

| # | Phát hiện | Xử lý |
|---|---|---|
| 1 | **FRED đã gỡ bỏ chuỗi giá vàng** — `GOLDAMGBD228NLBM`, `GOLDPMGBD228NLBM` không còn tồn tại (nhiều tutorial cũ vẫn dùng) | Lấy vàng trực tiếp từ LBMA |
| 2 | **FRED `SP500` chỉ có 10 năm** (2016→nay) do giới hạn bản quyền | Dùng `NASDAQCOM` (1971) làm đại diện cổ phiếu |
| 3 | **`DCOILWTICO` trễ ~1 tuần** (mới nhất 15/09 khi VIX đã có 21/09) | Khai báo `publication_lag`; không để bar mới nhất bị chặn vì chờ dầu |
| 4 | **Yahoo Finance trả HTTP 429** (rate limit) | Chỉ dùng làm nguồn phụ cho `^GSPC`, `DX-Y.NYB`. Không phụ thuộc |

### 1.3. Lịch giao dịch

Đếm thật trên LBMA 2004–2025: **250,7 phiên/năm** (thấp nhất 248, cao nhất 252).

```
365 ngày − 104 ngày cuối tuần = 261 ngày trong tuần − ~10 ngày nghỉ lễ ≈ 251 phiên
```

**LBMA nghỉ theo lịch Anh, FRED theo lịch Mỹ** → lệch nhau 2–6%. Inner join làm mất 551 dòng (5.873 → 5.322).

→ **Quy tắc: lấy lịch của vàng làm lịch chuẩn** (5.698 phiên từ 2004), các chuỗi khác `ffill` kèm cờ `staleness_bars`. Không inner join.

### 1.4. Đánh đổi độ dài dữ liệu ✅ đã tính thực tế

Nút thắt là `DFII10` (real yield TIPS, chỉ từ 2003).

| Kịch bản | Bắt đầu | Số dòng |
|---|---|---|
| **A. Đầy đủ, có TIPS real yield** | 2003-01 | **5.949** |
| C. Thay real yield bằng xấp xỉ `DGS10 − CPI YoY`, giữ VIX | 1990-01 | **9.210** |
| D. Bỏ cả TIPS và VIX | 1986-01 | 10.213 |
| E. Tối giản (vàng + lãi suất + FX) | 1971-01 | 13.991 |

→ **Chọn A làm mặc định**, để độ dài cửa sổ thành tham số trong `configs/`, và **chạy A vs C như một thí nghiệm** (real yield chính xác trên 6k dòng, hay xấp xỉ trên 9,2k dòng?).

### 1.5. Giá vàng Việt Nam ✅ đã kiểm chứng

| Nguồn | Kết quả |
|---|---|
| SJC `sjc.com.vn/GoldPrice/Services/PriceService.ashx` | ✅ Chạy, nhưng **chỉ giá hiện tại**. Đã thử 3 endpoint lịch sử — đều trả về snapshot hôm nay |
| Vietcombank `vietcombank.com.vn/api/exchangerates?date=YYYY-MM-DD` | ✅ **Tra được theo từng ngày** → dựng được lịch sử USD/VND |
| FRED USD/VND | ❌ Không có |

Đo ngày 22–23/09/2026:

| | |
|---|---|
| Vàng thế giới (LBMA PM) | 4.329,55 USD/oz |
| Quy đổi (tỉ giá VCB 26.210; 1 lượng = 1,20565 oz) | 136.814.155 VND/lượng |
| SJC bán ra | 145.500.000 VND/lượng |
| **Premium** | **+8.685.845 VND = +6,35%** |
| Spread mua–bán SJC | 3.000.000 VND = 2,11% |

**Kết luận: giá VN KHÔNG làm target chính.** Lý do: premium 6,35% do chính sách/nguồn cung nội địa quyết định, không do DXY/real yield/VIX → phá vỡ câu chuyện XAI; spread 2,11% lớn hơn biến động ngày của vàng thế giới (1,13%); giá bị lượng tử hoá theo bước 100–200k và nhiều ngày không đổi → return có nhiều giá trị đúng bằng 0; can thiệp hành chính là sự kiện chính sách, không phải concept drift; **và không có lịch sử miễn phí**.

**Hai cách dùng giá VN có giá trị:**

- **(A) Mô hình hai tầng:** `Giá_VN = Giá_thế_giới × USD/VND × 1,20565 + premium`, dự đoán premium bằng model riêng với feature nội địa + mùa vụ (Tết, cưới hỏi).
- **(B) Tập kiểm chứng drift có ground truth:** các can thiệp chính sách vàng ở VN **có ngày tháng công khai** → chạy detector trên chuỗi premium rồi đo độ trễ phát hiện và precision/recall so với ngày sự kiện thật. Phần lớn nghiên cứu drift detection không có ground truth; đây là lợi thế riêng.

⏰ **Việc gấp:** không có lịch sử → cách duy nhất là **thu thập từ hôm nay**. Mỗi ngày trì hoãn mất vĩnh viễn một điểm. Từ nay tới bảo vệ được ~45–60 điểm.

---

## 2. Định dạng dữ liệu

Online/continual đặt ra 6 yêu cầu mà ML theo lô không có:

| Yêu cầu | Hệ quả về format |
|---|---|
| Trả lời được *"tại thời điểm T, hệ thống biết gì?"* | **Bitemporal** |
| Phát lại y hệt nhiều tháng sau | **Append-only** + snapshot hash |
| Label đến **sau** feature `h` bar | **Nhật ký sự kiện**, không phải bảng `(X, y)` |
| Tập feature đổi theo thời gian | `feature_set_version` trên mỗi bản ghi |
| Replay buffer lấy mẫu theo regime | Lưu kèm `segment_id`, `weight` |
| Phân biệt "nghỉ lễ" với "thu thập lỗi" | Cờ chất lượng + `staleness_bars` |

### 2.1. Bitemporal — quyết định quan trọng nhất

```text
ts_event      : sự kiện nói về thời điểm nào     (CPI tháng 8)
ts_available  : mình biết được nó lúc nào        (công bố 11/09)
```

Mọi truy vấn của stream có dạng `WHERE ts_available <= T` — **đó là toàn bộ cơ chế chống leakage**.

Hệ quả: số liệu vĩ mô được điều chỉnh (revision) thì **lưu thành dòng mới, không ghi đè**. CPI tháng 8 bản công bố đầu và bản điều chỉnh là hai dòng cùng `ts_event`, khác `ts_available`.

### 2.2. Append-only

Tầng raw **chỉ thêm, không sửa/xoá**. Đính chính = dòng mới với `ts_available` mới + cờ `supersedes`. Tầng feature **luôn tính lại được** từ raw bằng hàm tất định (chỉ là cache, không phải nguồn sự thật).

### 2.3. Ba tầng, ba dạng

```text
RAW — dạng dài (long)
  ts_event, ts_available, source, series_id, value, quality_flag
  → chịu được nhiều tần suất, dữ liệu đến trễ, thêm nguồn mới không cần đổi schema

FEATURE — dạng rộng (wide)
  ts_event, ts_available, f_1..f_n, feature_set_version, is_imputed_mask, staleness_bars
  → sinh ra từ RAW bằng as-of join (merge_asof, direction="backward", trên ts_available)

STREAM — nhật ký sự kiện (xem §2.4)
```

As-of join là chỗ point-in-time được thực thi → **file đáng viết test nhất trong project**.

### 2.4. Stream là nhật ký sự kiện, không phải bảng `(X, y)`

Ba thứ xuất hiện ở ba thời điểm khác nhau:

```text
t        OBSERVATION   x_t đủ điều kiện (mọi ts_available ≤ t)
t        PREDICTION    ŷ_t + model_version
t + h    LABEL         y_t mới biết  → giờ mới ghép được thành cặp huấn luyện
```

Cặp `(x, y)` được **lắp ráp về sau**, không tồn tại sẵn.

### 2.5. Cờ chất lượng

| Tình huống | Cờ | Xử lý |
|---|---|---|
| Thị trường nghỉ | `NO_SESSION` | Không tạo bar giả |
| Thu thập lỗi | `FETCH_FAILED` | Thử lại; vẫn hỏng thì đánh dấu, **không ffill âm thầm** |
| Dữ liệu tần suất thấp (CPI) | `STALE` | ffill hợp lệ + `staleness_bars` |

`staleness_bars` nên là **một feature thật** — hợp lệ point-in-time, và có ý nghĩa kinh tế ("số liệu CPI này đã cũ 25 ngày"). Với continual learning còn một lý do nữa: khi drift xảy ra, phải phân biệt *thị trường đổi chế độ* với *nguồn dữ liệu hỏng* — không có cờ thì hai thứ trông y hệt nhau và hệ thống sẽ retrain vì một lỗi API.

### 2.6. Định dạng vật lý

| Dữ liệu | Định dạng | Lý do |
|---|---|---|
| Raw lịch sử | **Parquet**, phân vùng `year/month` | Nén, giữ dtype, đọc theo cột |
| Feature | Parquet (cache) | Tính lại được |
| Nhật ký stream | **SQLite (WAL)** → PostgreSQL | Ghi từng dòng, giao dịch |
| Replay buffer | **npz** | Lấy mẫu nhanh, checkpoint gọn |
| Model + metadata | MLflow artifacts | |

**Không dùng CSV ở đâu cả** — mất dtype, mất timezone, float bị làm tròn âm thầm.

### 2.7. Tái lập

Mỗi run ghi vào MLflow: **hash nội dung các file parquet đã dùng** + khoảng thời gian + `feature_set_version` + git commit. Không cần DVC.

---

## 3. Target và căn giờ

### 3.1. Định nghĩa target

```python
h = 1 phiên (mặc định)
y_t = log(GoldPM[t+1]) − log(GoldPM[t])     # log return, regression
d_t = sign(y_t)                              # direction, classification (phụ)
```

Mở rộng: `h ∈ {1, 3, 5, 10}` phiên — **mỗi horizon là một model riêng**, không trộn trong cùng target.

### 3.2. Vì sao chọn LBMA PM fix

| Loại giá | Vấn đề |
|---|---|
| Spot XAU/USD | Thị trường 24h **không có giá đóng cửa tự nhiên** — mỗi nhà cung cấp cắt một giờ khác nhau, còn khác nhau theo bid/ask |
| COMEX futures | Contango + hiệu ứng đảo hợp đồng → gián đoạn nhân tạo |
| **LBMA PM fix** | **Đấu giá tại một thời điểm xác định**, công khai, trích dẫn được. Miễn phí, lịch sử 1968 |

Với thiết kế cực nhạy cảm về leakage, **dấu thời gian chính xác là lợi thế quyết định**.

### 3.3. AM và PM khác nhau đáng kể ✅ đã đo (5.698 phiên, 2004–2026)

| Chỉ số | Giá trị |
|---|---|
| Chênh lệch tuyệt đối AM→PM trung bình | **0,46%** |
| Phân vị 95% | 1,31% |
| Lớn nhất | 4,75% |
| Độ lệch chuẩn log-return/phiên | ~1,13% |
| **Tương quan return tính trên AM vs trên PM** | **0,663** |

→ Khoảng 40% biến động một ngày xảy ra giữa hai lần fix. Tương quan chỉ 0,663 nghĩa là **hai chuỗi target thực sự khác nhau**. Chọn PM, nêu rõ, và **kiểm tra độ bền trên AM**.

### 3.4. Căn giờ — phần quan trọng nhất

PM fix chốt **15:00 London = 10:00 ET**, tức **trước** khi thị trường Mỹ đóng cửa (16:00 ET).

```text
ngày t                                              ngày t+1
──┬──────────────┬────────────────┬──────────────────┬────────
  │              │                │                  │
  10:00 ET       16:15 ET         ~18:00 ET          10:00 ET
  PM fix(t)      VIX/NASDAQ       FRED công bố       PM fix(t+1)
  (đã biết)      close (đã biết)  yield (đã biết)        ↑
                                  │                      │
                                  └─── DỰ ĐOÁN ─────────┘
                              thời điểm dự đoán       TARGET
```

- **Thời điểm dự đoán:** sau khi phiên Mỹ ngày `t` đóng và FRED đã công bố yield.
- **Target:** PM fix ngày `t+1`.
- **Horizon thực tế ≈ 18 giờ**, không phải "1 ngày" chung chung.

Nếu đặt thời điểm dự đoán *tại* PM fix(t), mọi feature Mỹ phải lùi thêm một ngày (chỉ được dùng close của `t−1`) → mất một ngày thông tin không cần thiết.

---

## 4. Feature

### 4.1. Luật tối cao: mọi feature phải bất biến theo thang giá

**Model cây không ngoại suy được.** Cây học ngưỡng cắt từ vùng giá trị lúc train; nếu giá ra ngoài vùng đó thì mọi mẫu bị đẩy xuống cùng một nhánh → **dự đoán thành hằng số**. Model không kém đi, nó chết hẳn, và online learning không cứu được vì cấu trúc cây đã cố định.

| ❌ Chết theo thời gian | ✅ Bất biến theo thang giá |
|---|---|
| `gold_price = 1850` | `log_return_1d`, `return_5d` |
| `dxy_level = 104` | `dxy_return`, `dxy_zscore_60d` |
| `us10y = 3.8` | `us10y_change_5d`, `yield_zscore` |
| `vix = 18` | `vix_change`, `vix_percentile_252d` |
| `ma_20 = 1840` | `price / ma_20 − 1` |

Quy tắc: **return, tỉ số, z-score theo cửa sổ trượt, hoặc percentile rank.** RSI, MACD chuẩn hoá, khoảng cách tới MA đều thoả.

→ Test bắt buộc: với mỗi feature, so phân phối giai đoạn đầu vs cuối; lệch nhiều bậc độ lớn thì feature không hợp lệ.

### 4.2. Nhóm feature và ánh xạ concept

Mỗi feature khai báo trong `features/registry.py` gồm: tên, nguồn, công thức, window, lag, **concept**.

| Nhóm | Feature | Concept |
|---|---|---|
| Gold | log return 1/5/10d, realized vol, RSI, MACD, `price/MA−1`, momentum | Market Momentum |
| USD | DXY (hoặc tổ hợp EUR/JPY/GBP) return, vol, momentum, z-score | USD Weakness |
| Rates | real yield change, nominal yield change, breakeven change, curve slope | Real Yield Pressure, Monetary Policy |
| Risk | VIX change & percentile, equity return, equity drawdown | Safe-Haven Demand, Risk Sentiment |
| Commodities | oil return, silver return, gold/silver ratio | Inflation Pressure |
| Macro | CPI YoY, unemployment change, Fed rate change, `staleness_bars` | Inflation Pressure, Monetary Policy |
| News *(tuỳ chọn)* | sentiment mean/std, event category, geopolitical risk | Safe-Haven Demand |

8 concept: `USD Weakness`, `Real Yield Pressure`, `Safe-Haven Demand`, `Inflation Pressure`, `Monetary Policy`, `Market Momentum`, `Risk Sentiment`, `Central Bank Demand`.

### 4.3. Hai bộ dữ liệu vì news không có lịch sử dài

| Bộ | Phạm vi | Feature | Dùng cho |
|---|---|---|---|
| **A — dài** | 2004 → 2026, ~5.700 dòng | Chỉ feature số | **Toàn bộ thí nghiệm chính** |
| B — ngắn | 2015/2022 → 2026 | A + news sentiment | Mở rộng: "thêm news có cải thiện không?" |

News trở thành **phần mở rộng có kiểm chứng**, không phải điều kiện tiên quyết chặn cả đề tài.

---

## 5. Chống data leakage

| # | Quy tắc | Thực thi |
|---|---|---|
| L1 | Không shuffle, không random split | walk-forward expanding window |
| L2 | **Purge + embargo** ≥ `h` bar giữa train và test | `evaluation/splitters.py` |
| L3 | Rolling feature chỉ dùng quá khứ | không `center=True`; `.shift(1)` trước khi ghép |
| L4 | Preprocessing fit **chỉ trên train fold** | bọc trong `sklearn.Pipeline` |
| L5 | Macro dùng **point-in-time** (release date) | `publication_lag`; ưu tiên FRED ALFRED vintages |
| L6 | `ffill` chỉ forward, **không** `bfill`/interpolate hai chiều | test |
| L7 | Mọi timestamp UTC + `ts_available_utc` | §2.1, §3.4 |
| L8 | Không tạo feature từ target hoặc dữ liệu tương lai | review registry |
| L9 | Online: **test-then-train**, chỉ train sau khi label đáo hạn tại `t+h` | `prequential.py` + `training_log` |
| L10 | Không tune hyperparameter/ngưỡng trên test cuối | nested/rolling validation |
| L11 | Không dùng chuỗi macro đã điều chỉnh hồi tố như thể có real-time | ghi rõ nếu không lấy được vintage |
| L12 | Normalize theo statistics toàn bộ dataset là leakage | rolling/expanding, running normalizer (Welford) |
| L13 | **Residual hybrid:** phần dư huấn luyện `g` phải tính từ dự đoán **out-of-fold** của `f` | nếu in-sample thì phần dư nhỏ giả tạo → `g` học sai phân bố lỗi |
| L14 | **SHAP background dataset chỉ lấy từ quá khứ** | dùng `tree_path_dependent` (không cần tập nền) |
| L15 | Cửa sổ tham chiếu của explanation drift là **cửa sổ quá khứ cố định**, không phải trung bình toàn kỳ | |

### 5.1. Test bắt buộc — `tests/test_leakage.py`

- **Shift test:** dịch target lùi 1 bar → metric phải xấu đi đáng kể. Không đổi ⇒ nghi leakage.
- **Future-null test:** set dữ liệu sau `t` = NaN → vẫn tạo được feature tại `t`.
- **Split integrity:** `max(train.ts) + h <= min(test.ts)`.
- **Fit-scope:** preprocessing không được fit trên index của test.
- **Batch/stream equivalence:** `build_batch(df)` và `build_one(state, row)` phải **bằng nhau** trên cùng timestamp (chống training/serving skew).
- **Perfect-score guard:** directional accuracy > 0,65 hoặc R² > 0,3 trên test → **fail build** kèm cảnh báo điều tra leakage.
- **Audit query:** `SELECT * FROM training_log WHERE ts_trained < ts_event + h` phải trả về **0 dòng** — một câu truy vấn chứng minh không leakage cho hội đồng.

---

## 6. Chia dữ liệu

```text
2004 ──────────── 2016 │ 2017 ─────────── 2025-12 │ 2026-03 ── nay │ nay ── bảo vệ
   ĐOẠN 1               │   ĐOẠN 2                 │   ĐOẠN 3      │  ĐOẠN 4
   ~3.200 bar           │   ~2.250 bar             │   ~140 bar    │  ~45 bar
                    purge h                    purge h
```

| Đoạn | Nhiệm vụ |
|---|---|
| **1. Lịch sử nền** | Train offline, gieo replay buffer, lập tập thi theo regime |
| **2. Corpus thí nghiệm** | **Toàn bộ RQ2/RQ3**: prequential, drift, forgetting, explanation drift. Tinh chỉnh ngưỡng **chỉ ở đây** |
| **3. Holdout khoá** | **Chạy đúng một lần, ở cuối**, sau khi mọi tham số đóng băng |
| **4. Live thật** | Data Agent tự thu thập. Chứng minh đường ống chạy thật |

### 6.1. Phát lại lịch sử *chính là* online learning

Tính hợp lệ đến từ **giao thức** (dự đoán trước, train sau, tôn trọng độ trễ label, không nhìn tương lai), **không** từ việc dữ liệu có đến theo thời gian thật hay không.

→ Đề tài **không bị giới hạn bởi 8 tuần**. Đoạn 2 cho ~2.250 bước cập nhật và 6–10 sự kiện drift thật.

### 6.2. Cơ chế khoá holdout

```python
HOLDOUT_START = "2026-03-01"   # trong configs/

def load(split, unlock_holdout=False):
    if split == "holdout" and not unlock_holdout:
        raise RuntimeError("Holdout bị khoá. Chỉ mở khi mọi tham số đã đóng băng và commit.")
```

Quy ước: **commit toàn bộ config và ghi git hash vào báo cáo trước khi mở khoá.** Nếu sau đó có chỉnh, phải nói rõ trong báo cáo — trung thực hơn giấu.

Holdout vẫn chạy ở **chế độ continual** (hệ thống vẫn học trong 140 bar đó). "Holdout" nghĩa là chưa bao giờ dùng nó để *chọn tham số*.

---

## 7. Tầng model

### 7.1. Bốn model, ba chế độ

| Model | Vai trò | Ghi chú |
|---|---|---|
| **Naive random walk** | **Tham chiếu bắt buộc** | `predict → 0`. Không có nó thì "RMSE = 0,89%" là con số vô nghĩa. Cũng là cảm biến của perfect-score guard |
| **Ridge** | Linear baseline | Ngoại suy được; SHAP dạng đóng |
| **RandomForest → ARF** | Tree baseline | ARF có drift detector gắn trong từng cây |
| **LightGBM** | **Model chính** | Tương thích `shap.TreeExplainer`; là model của đường XAI |

Skill score: `1 − RMSE_model / RMSE_naive`. Directional accuracy 52% chỉ có nghĩa khi đặt cạnh 50%.

*(Đã cân nhắc và loại: MLP/DL — xem §17.)*

### 7.2. Liên kết offline ↔ online: ba tầng

```text
  L1 tham số  ──► copy trọng số            chỉ khi cùng lớp giả thuyết
  L2 dữ liệu  ──► replay lịch sử qua stream   mọi model
  L3 dự đoán  ──► f đóng băng + g online      mọi model
```

| Họ model | L1 | L2 | L3 |
|---|---|---|---|
| Ridge → SGD | ✅ copy `coef_` trực tiếp | ✅ | ✅ |
| RF → ARF | ❌ cấu trúc cây không chuyển được | ✅ warm-up | ✅ |
| LightGBM | ⚠️ chỉ `refit()` giá trị lá | ⚠️ tốn kém | ✅ **chính** |

**L1 cụ thể (Ridge):**
```python
ridge = Ridge(alpha=1.0).fit(X_train, y_train)
sgd = SGDRegressor(learning_rate="constant", eta0=1e-4)   # KHÔNG dùng invscaling
sgd.fit(X_train[:1], y_train[:1],
        coef_init=ridge.coef_, intercept_init=np.atleast_1d(ridge.intercept_))
```
⚠️ **Bẫy:** `learning_rate="invscaling"` (mặc định) làm eta → 0 sau vài nghìn bước → **model đông cứng**, và bạn sẽ tưởng "online learning không có tác dụng". Phải dùng `constant`/`adaptive` + reset eta khi drift.

### 7.3. Kiến trúc chính: Residual Hybrid

```python
class ResidualHybrid:
    def predict(self, x):
        return self.f.predict(x) + self.g.predict(x)      # f = LightGBM ĐÓNG BĂNG

    def learn(self, x, y):                                 # chỉ khi label đáo hạn
        self.g.partial_fit(x, y - self.f.predict(x))       # g học phần dư
```

Ba lợi ích:
1. **Không thể quên kiến thức cũ** — `f` bị đóng băng theo nghĩa đen.
2. **XAI chính xác và rẻ** — SHAP có tính cộng: `SHAP_tổng = SHAP_f + SHAP_g` (TreeExplainer chính xác + dạng đóng). Xem §11.3.
3. `‖g‖` theo thời gian là **một chỉ báo drift độc lập, miễn phí**: phần dư càng lớn ⇒ `f` càng lỗi thời.

Biến thể tổ hợp thứ hai (không cần train thêm): **dynamic weight** `ŷ = w·f + (1−w)·g`, với `w` tính từ prequential error gần đây.

### 7.4. Hai tốc độ học

```text
        ┌──────── SLOW (offline, chỉ khi drift) ────────┐
        ▼                                               │
   f (đóng băng) ──┐                                    │
                   ├──► ŷ ──► lỗi ──► drift detector ───┤
   g (FAST) ───────┘                       │            │
     ▲                                     │      drift! → train lại f trên
     └── partial_fit mỗi bar ◄──────────────┘      recent ∪ replay, reset g về 0
```

Khi `f` được thay mới, **reset `g` về 0** — phần dư đã được `f` mới hấp thụ, không reset thì cộng hai lần.

---

## 8. Online learning

### 8.1. Trừu tượng hoá nguồn stream — quyết định kiến trúc quan trọng nhất

```python
class StreamSource(ABC):
    def __iter__(self) -> Iterator[Bar]: ...

class HistoricalReplaySource(StreamSource):   # THÍ NGHIỆM: 5.700 bar trong vài phút
class LiveSource(StreamSource):               # DEMO: 1 bar/ngày từ Data Agent
```

Cùng một `learner_loop`, chỉ khác nguồn. Không tách như vậy thì phần thí nghiệm và phần demo thành hai hệ thống rời rạc.

### 8.2. Vòng lặp

```python
def learner_loop(source, model, detectors, db, cfg):
    state = db.load_state()
    for bar in source:
        if bar.ts <= state.last_processed_ts:
            continue                                    # idempotent sau restart

        x = feature_builder.build_one(bar)              # CÙNG code với build_batch
        y_hat = model.predict(x)                        # DỰ ĐOÁN TRƯỚC
        db.insert_prediction(bar.ts, y_hat, model.version)

        for row in db.fetch_matured(bar.ts, cfg.h):     # label vừa đáo hạn
            model.partial_fit(row.x, row.y_true)        # TRAIN SAU
            detectors.update(err=abs(row.y_true - row.y_hat))
            db.mark_trained(row.id)

        if detectors.drift_confirmed():
            continual.run(db, model)                    # §9

        state.last_processed_ts = bar.ts
        db.save_state(state)
        if should_checkpoint(): save_checkpoint(model)
```

Ba dòng quan trọng nhất: `continue` (đúng một lần), `predict` trước `partial_fit` (chống leakage), `build_one` dùng chung code với `build_batch` (chống skew).

### 8.3. Hàng đợi label delay được lưu bền

Bảng `predictions` **chính là** hàng đợi, không phải cấu trúc trong RAM. Cột `trained` (0/1) giữ tính đúng-một-lần qua mọi lần restart.

### 8.4. Feature contract — chỗ hỏng nhiều nhất trong thực tế

Bốn thứ bắt buộc dùng **một nguồn duy nhất** cho cả batch và stream:

| Thành phần | Yêu cầu |
|---|---|
| `FeatureBuilder` | Một class, có `build_batch(df)` và `build_one(state, row)` + **test bằng nhau** |
| Scaler | Lấy từ offline sang, cập nhật bằng **running statistics** (Welford), không refit |
| Target + label delay | Cùng định nghĩa `h`, cùng hàng đợi |
| Mốc bàn giao `t0` | Offline train ≤ `t0`; stream bắt đầu từ `t0 + 1`. Ghi `t0` vào MLflow. Chồng lấn 1 bar = leakage |

---

## 9. Continual learning

### 9.1. Online ≠ continual

```text
Online:    có dữ liệu mới → cập nhật model
Continual: có dữ liệu mới → (1) QUYẾT ĐỊNH có cập nhật không
                            (2) cập nhật trên dữ liệu NÀO
                            (3) chỉ nhận nếu ĐẠT CỬA KIỂM
                            (4) ĐO xem đã quên gì
```

Continual learning về bản chất là **một máy trạng thái điều phối việc train**, không phải một thuật toán học. **Không có thư viện nào làm phần này** — đây là phần tự viết, và là đóng góp của đề tài.

### 9.2. Ba họ phương pháp khả dụng (sau khi loại DL)

| Họ | Áp dụng cho | Cơ chế |
|---|---|---|
| **Replay / rehearsal** | Cả 3 model | Trộn mẫu regime cũ vào tập train candidate |
| **Regularization về trọng số cũ** | Chỉ Ridge/SGD | `+ λ‖w − w_champion‖²` — bản rút gọn của EWC, không cần DL |
| **Ensemble / thay thế bộ phận** | ARF, ensemble version | ARF tự thay cây đã drift |

### 9.3. Máy trạng thái

```text
        ┌──────────────────────────────────────────────┐
        ▼                                              │
   ┌─────────┐  WARNING    ┌──────────────┐            │
   │ MONITOR │ ──────────► │  PRE-ARMED   │            │
   │ online  │ ◄────────── │ gom cửa sổ   │            │
   │ update  │  hết cảnh báo│ mới, refit rẻ│            │
   └─────────┘             └──────┬───────┘            │
        ▲            DRIFT xác nhận│                   │
        │                          ▼                   │
        │                   ┌─────────────┐            │
        │                   │  RETRAIN    │            │
        │                   │ candidate = │            │
        │                   │ recent ∪    │            │
        │                   │ replay      │            │
        │                   └──────┬──────┘            │
        │                          ▼                   │
        │                   ┌─────────────┐            │
        │                   │ VALIDATE +  │            │
        │                   │  SHADOW     │            │
        │                   └──┬───────┬──┘            │
        │   REJECT (ghi log)   │       │ PASS          │
        └──────────────────────┘       ▼               │
                                ┌──────────┐           │
                                │ PROMOTE  │───────────┘
                                │ v_n→v_n+1│
                                └──────────┘
```

Hai mức cảnh báo là thứ làm nó thực dụng: **warning → cập nhật rẻ, drift xác nhận → retrain đắt.**

| Model | WARNING (rẻ) | DRIFT xác nhận (đắt) |
|---|---|---|
| Ridge/SGD | reset `eta0`, tiếp tục `partial_fit` | train lại với `λ‖w−w_champ‖²` + replay |
| **ARF** | *tự động* (khởi tạo cây nền) | *tự động* (cây nền thay cây drift) — chỉ cần cấu hình |
| LightGBM | `Booster.refit()` — giữ cấu trúc, cập nhật giá trị lá | retrain candidate đầy đủ |

### 9.4. Thành phần tập huấn luyện candidate — phần cốt lõi nhất

```text
D_candidate = W_recent (N_r mẫu gần nhất)  ∪  S_replay (N_p mẫu từ buffer)
w_i = max(floor, exp(−λ · tuổi_i))                      # floor > 0
```

Tỉ lệ `N_r : N_p` là **núm điều chỉnh giữa thích nghi và ghi nhớ** — ablate nó là một thí nghiệm gọn và thuyết phục:

| Cấu hình | Kỳ vọng |
|---|---|
| 100 : 0 (không replay) | thích nghi nhanh nhất, **quên nhiều nhất** ← baseline thất bại |
| 70 : 30 | điểm cân bằng |
| 50 : 50 | bảo thủ, chậm thích nghi |

### 9.5. Replay buffer: phân tầng theo regime

Reservoir sampling thuần cho phân phối đều theo thời gian — nhưng cần **đảm bảo mỗi chế độ thị trường đều có mặt**. Cách hay nhất, miễn phí: **để chính drift detector cắt lịch sử thành segment**.

```text
mỗi lần D2 báo drift → đóng segment hiện tại, mở segment mới
buffer giữ quota cố định cho từng segment (ví dụ 500 mẫu/segment)
segment quá cũ → giảm quota nhưng KHÔNG xoá hẳn (floor)
```

```text
replay_buffer.npz
  X (N,F) float32 | y (N,) | ts (N,) int64 | segment_id (N,) int16 | weight (N,) float32

exam_sets/segment_{k}.parquet   ← lát giữ riêng mỗi regime, KHÔNG BAO GIỜ vào buffer
```

Tách vật lý `exam_sets/` ra thư mục riêng khó vô tình trộn vào train hơn nhiều so với chỉ dựa vào một cột cờ.

### 9.6. Cửa kiểm promotion

```python
accept = (
    rmse_cand_recent < rmse_champ_recent * (1 - delta)      # delta=0.02: tốt hơn rõ rệt
    and
    rmse_cand_exam   < rmse_champ_exam   * (1 + epsilon)    # epsilon=0.05: không quên quá
)
```

Nếu tập thi cũng nằm trong tập train thì phép đo forgetting vô nghĩa. Áp purge/embargo cho cả tập thi.

**Shadow mode:** candidate chạy song song `K = 20` bar mà không được dùng để trả kết quả; chỉ promote nếu vẫn thắng trong giai đoạn shadow. Chặn candidate thắng validation nhờ may mắn.

### 9.7. Đo forgetting — thiếu phần này thì không gọi là continual learning

| Metric | Cách tính |
|---|---|
| **Backward transfer (BWT)** | Trung bình trên regime cũ của `perf(sau cập nhật) − perf(khi nó còn là hiện tại)`. Âm = đã quên |
| **Forgetting** | `max_t perf(regime i, tại t) − perf(regime i, hiện tại)` |
| **Recovery time** | Số bar từ drift đến khi rolling error về trong X% mức trước drift |
| **Số lần retrain / false alarm** | Chi phí vận hành |

### 9.8. Năm phản mẫu

1. Retrain mỗi bar → chỉ đốt CPU và quên liên tục.
2. Retrain **chỉ** trên cửa sổ gần đây → cách nhanh nhất gây catastrophic forgetting.
3. Promote không qua cửa kiểm → model xấu đi mà không ai biết.
4. Chạy detector trên **giá thô** thay vì **chuỗi lỗi** → báo drift mỗi lần giá lập đỉnh, vô nghĩa.
5. Tinh chỉnh `delta/epsilon/adwin_delta` trên giai đoạn test cuối → leakage L10.

---

## 10. Drift detection

> **Mọi detector chỉ ăn một chuỗi số một chiều và tìm điểm gãy.** Việc khó là **chọn đúng chuỗi số**, không phải chọn detector.

| Loại | Chuỗi số đưa vào | Cần label? | Vai trò |
|---|---|---|---|
| **D1 — feature drift** | giá trị từng feature / PSI theo cửa sổ | ❌ | PRE-ARM |
| **D2 — error drift** | `|y − ŷ|` chuẩn hoá, hoặc đúng/sai hướng (0/1) | ✅ **trễ `h` bar** | **TRIGGER CHÍNH THỨC** |
| **D3 — correlation drift** | corr trượt đã Fisher-z hoá | một phần | PRE-ARM + báo cáo |
| **D4 — explanation drift** | JS divergence giữa 2 phân phối concept | ❌ | PRE-ARM + **RQ3** |

⚠️ **Không `if D1 or D2 or D3 or D4: retrain`** — false alarm sẽ làm hệ thống retrain liên tục. Chỉ **D2** được phép chuyển sang RETRAIN.

### 10.1. D2 — chi tiết

```python
adwin = ADWIN(delta=0.002)                        # hai phía
ph    = PageHinkley(delta=0.005, threshold=50)    # MỘT phía — hợp hơn, chỉ quan tâm lỗi TĂNG
err = min(abs(y_t - y_hat) / SCALE, 1.0)          # SCALE = 3×std lỗi trên train
```

⚠️ **Phải chuẩn hoá lỗi về `[0,1]`** — cận Hoeffding của ADWIN giả định chuỗi bị chặn; đưa lỗi thô (0,0001 → 0,05) vào thì ngưỡng vô nghĩa.

**Mẹo dùng DDM cho hồi quy:** directional accuracy **chính là chuỗi nhị phân** → `ddm.add_element(1 - correct)`. DDM có sẵn hai mức warning (μ+2σ) / drift (μ+3σ), khớp thẳng vào §9.3.

### 10.2. D1 — hai công cụ, hai mục đích

- **Real-time (pre-arm):** KSWIN từng feature.
- **Theo lô (báo cáo):** PSI — chuẩn công nghiệp tài chính. `PSI < 0,1` ổn định | `0,1–0,25` vừa | `> 0,25` mạnh.

⚠️ **Bẫy so sánh bội:** 20 feature × α=0,05 ⇒ kỳ vọng 1 báo nhầm mỗi bước. Phải hạ α (Bonferroni 0,05/20 = 0,0025) **và** chỉ kích hoạt khi **≥30% số feature** drift.

### 10.3. D3 — đúng cách

Không dùng ngưỡng thô `|Δcorr| > 0,3` (phương sai của corr phụ thuộc độ lớn của chính nó). Dùng **Fisher z**:

```python
z = np.arctanh(r)                                  # r = corr trượt 60 phiên
stat = (z_cur - z_ref) / np.sqrt(1/(n_cur-3) + 1/(n_ref-3))
drift = abs(stat) > 2.58                           # p < 0.01
```

Phân biệt: corr **đồng thời** (không cần label, có ngay — tín hiệu sớm) vs corr **dự báo** (trễ `h`, nhưng đúng với thứ model học — dùng cho báo cáo). Theo dõi cả hai.

### 10.4. D4 — và lập luận cho RQ3

```python
c = gộp |SHAP| theo concept → chuẩn hoá thành phân phối (tổng = 1)
jsd = jensenshannon(p_ref, p_cur, base=2) ** 2     # ∈ [0,1], vừa khít yêu cầu chuẩn hoá
```

> **D2 cần label ⇒ luôn trễ `h` bar. D1 và D4 KHÔNG cần label ⇒ có ngay.**
>
> Nên explanation drift về nguyên tắc **có thể báo trước cả khi error drift còn chưa tính được.**

Đây là giả thuyết cụ thể, kiểm chứng được: chạy `trigger = D2` vs `trigger = D2 ∪ D4`, so số lần retrain, độ trễ phát hiện, hiệu năng cuối.

### 10.5. Bốn quy tắc vận hành

| Quy tắc | Vì sao |
|---|---|
| **Warm-up** ~200 mẫu trước khi cho phép báo | Chưa có thống kê tham chiếu thì báo bừa |
| **Cooldown** ~50 bar + **reset detector sau retrain** | Không reset thì báo lại ngay trên dữ liệu đã xử lý |
| **Persistence** ≥ 3 bar mới xác nhận | Lọc gai nhiễu một điểm |
| Ghi nhận **bất đối xứng độ trễ** | §10.4 |

### 10.6. Kiểm chứng detector trước khi tin (bắt buộc)

```python
stream = np.r_[np.random.normal(0, 1.0, 1000),
               np.random.normal(0.5, 2.0, 1000)]   # điểm gãy đã biết tại t=1000
# đo delay = t_báo − 1000; đo false alarm trên chuỗi dừng hoàn toàn
```

Chạy trên lưới `delta ∈ {0.001, 0.002, 0.01, 0.05}` → vẽ **delay ↔ false alarm**. Vừa chọn tham số, vừa là một hình đẹp cho báo cáo. **Không chọn tham số bằng cách nhìn giai đoạn test cuối** (L10).

---

## 11. XAI

### 11.1. Ba mức giải thích

| Mức | Trả lời | Pha |
|---|---|---|
| **M1 — giải thích một dự đoán** | "Vì sao hôm nay dự đoán +1,8%?" | Online (mỗi bar) |
| **M2 — giải thích một model** | "Model này nhìn chung dựa vào concept nào?" | Offline + mỗi lần promote |
| **M3 — giải thích *sự thay đổi*** | "Model đã học được gì khác sau lần drift này?" | **Chỉ có ở Continual** |

**M3 là phần mới** — không tồn tại nếu model tĩnh.

### 11.2. Cơ chế và chi phí theo pha

| Pha | Model | Cơ chế | Chi phí/mẫu |
|---|---|---|---|
| Offline | LightGBM | `TreeExplainer` — **chính xác tuyệt đối** | ~1–5 ms |
| Offline/Online | Ridge/SGD | dạng đóng `w_j·(x_j − x̄_j)` | ~0 |
| Online | **ARF** | ❌ không có TreeExplainer → `KernelExplainer` hoặc surrogate | **~1–5 s** ⚠️ |
| Continual | champion vs candidate | so sánh hai profile M2 | theo lô |

### 11.3. Residual hybrid làm XAI vừa chính xác vừa rẻ

```text
ŷ = f_offline(x) + g_online(x)
⇒ SHAP_tổng = SHAP_f (TreeExplainer, chính xác) + SHAP_g (dạng đóng, ~0)
```

**Toàn bộ hệ thống lai được giải thích chính xác, không xấp xỉ, trong vài milisecond.** Và tách tự nhiên thành hai phần dễ kể:

```text
SHAP_f → "nền tảng dài hạn: USD Weakness, Real Yield Pressure"
SHAP_g → "điều chỉnh gần đây: Safe-Haven Demand đang được tăng trọng số"
```

→ **Đường XAI chạy trên LightGBM + residual.** ARF nằm trong ma trận so sánh *độ chính xác*, nhưng giải thích ARF là **xấp xỉ** và phải nói rõ trong báo cáo.

| Cách | Tổng thời gian cho 5.000 bar × 11 cấu hình |
|---|---|
| TreeExplainer + linear | **~2–5 phút** ✅ |
| KernelExplainer cho ARF mọi bar | hàng giờ mỗi run ❌ → **lấy mẫu thưa mỗi 5–10 bar** |

### 11.4. Context Engine

Gộp SHAP theo **8 concept** (§4.2). Đóng góp của concept = **tổng SHAP** của các feature thuộc nó (giữ cả dấu và độ lớn). V1: mapping rule-based. V2 (tuỳ chọn): học trọng số từ dữ liệu.

### 11.5. Ba công dụng ở pha continual

**(a) Explanation drift monitor (D4)** — §10.4.

**(b) Giải thích quyết định promote** — xuất bảng diff cho mỗi lần thay champion:

```text
                  Champion v7   Candidate v8    Δ
USD Weakness          38%           24%       −14
Safe-Haven Demand     12%           31%       +19
Real Yield            31%           26%        −5
Momentum              19%           19%         0
```

Trả lời *"model đã học được gì từ lần drift này?"* — không phải "tốt hơn bao nhiêu %". Ghi vào MLflow mỗi version ⇒ cuối project có câu chuyện liền mạch về sự tiến hoá của model.

**(c) Phát hiện forgetting bằng explanation** — chạy candidate trên tập thi regime cũ, so explanation với explanation champion từng cho trên chính regime đó. Explanation sụp đổ **có thể xuất hiện trước khi RMSE kịp xấu đi**. Miễn phí vì đã tính SHAP rồi.

### 11.6. Đánh giá XAI

- **Faithfulness:** ablate nhóm feature của 1 concept → prediction đổi theo hướng tương ứng.
- **Consistency:** input gần giống nhau → explanation ổn định.
- **Concept correctness:** feature có thật sự phản ánh concept được gán?
- **Explanation drift:** bảng contribution theo tuần/tháng — **experiment chính của đề tài**.
- **Human evaluation:** so feature-level vs context-level trên 4 tiêu chí (dễ hiểu / hợp lý / đủ evidence / giúp hiểu prediction).

### 11.7. Ranh giới quan trọng

| Hợp lệ | Sai |
|---|---|
| Explanation drift **làm trigger retrain** (XAI can thiệp vào *điều khiển việc học*) — RQ3 | Đưa SHAP **vào `X`** làm feature (vòng lặp tự tham chiếu + mở đường leakage) |

---

## 12. Agent & LLM

### 12.1. Luồng

```text
X(t) ─► Model ─► ŷ(t) ─┐
  └─► SHAP ─────────────┤
                        ▼
              Context Engine ─► Evidence builder ─► explanation.json
                                                          │
                                                          ▼
                                                  LLM (LangGraph)
                                                          │
                                                          ▼
                                                 văn bản tiếng Việt
```

### 12.2. Hợp đồng dữ liệu `explanation.json`

Schema trong `xai/schema.py` (Pydantic), chứa: prediction, khoảng tin cậy, top concepts + contribution, top features + SHAP, evidence (giá trị thật + thay đổi), drift status, model version, disclaimer.

**LLM chỉ được diễn giải các trường này.** Guardrails:
- Không tạo con số mới, không ngoại suy.
- Không dùng từ ngữ nhân quả khi chỉ có tương quan → "model dựa nhiều nhất vào…".
- Luôn kèm uncertainty + "không phải lời khuyên đầu tư".

### 12.3. Tool của Agent

`get_prediction()`, `get_explanation()`, `get_market_data()`, `get_drift_status()`, `get_model_history()`.

**LLM không bao giờ sinh số dự đoán.** Vai trò: natural language generation, tool orchestration, summarization, Q&A.

---

## 13. Kiến trúc tiến trình & schema

### 13.1. Hai tiến trình

```text
┌───────────────────────────────────────────────┐
│ TIẾN TRÌNH 1 — LEARNER (stateful, DUY NHẤT)   │
│ vòng lặp §8.2                                 │
│ state trong RAM: model, ADWIN window,          │
│   replay buffer, normalizer, delay queue       │
│ checkpoint định kỳ + lúc shutdown              │
└──────────────────┬────────────────────────────┘
                   │ ghi
                   ▼
           ┌───────────────┐
           │   DATABASE    │ ← ranh giới duy nhất giữa hai tiến trình
           └───────┬───────┘
                   │ chỉ đọc
┌──────────────────▼────────────────────────────┐
│ TIẾN TRÌNH 2 — API + UI (stateless)           │
│ FastAPI + Streamlit. KHÔNG train.             │
└───────────────────────────────────────────────┘
```

⚠️ **Chỉ được có đúng MỘT tiến trình learner.** Hai instance cùng train → mẫu học hai lần, state detector sai, và **bug này im lặng, không crash**.

### 13.2. Schema

```sql
learner_state(run_id PK, last_processed_ts, checkpoint_path, updated_at);

observations(obs_id PK, ts_event, ts_available, features_blob,
             feature_set_version, quality_flag, staleness_bars);

predictions(pred_id PK, obs_id FK, ts_pred, horizon_h, model_version,
            y_hat, y_true,          -- NULL cho tới khi đáo hạn
            matured_at, trained INTEGER DEFAULT 0);   -- chống train hai lần

training_log(obs_id, ts_trained, model_version_before);  -- bằng chứng kiểm toán

drift_events(ts, detector, level, statistic, action_taken);
explanations(ts, model_version, concept, contribution, evidence_json);
model_versions(version, trained_from_ts, trained_to_ts, feature_list_json,
               metrics_json, explanation_profile_json, promoted_at);
```

### 13.3. Khả năng khôi phục

- **Watermark** `last_processed_ts` → đúng một lần sau restart.
- **Checkpoint** `joblib.dump({model, buffer, normalizer, delay_queue})`.
- ⚠️ **Detector CapyMOA rất có thể KHÔNG pickle được** (object Java qua JPype). Cách xử lý vừa đơn giản vừa đúng đắn: **không lưu state detector, lưu chuỗi số đã feed**, rồi dựng lại khi khởi động:

```python
for e in db.fetch_recent_errors(limit=ADWIN_MAX_WINDOW):
    adwin.add_element(e)        # dựng lại state trong ~ms
```

Lợi ích phụ: chuỗi lỗi trở thành **dữ liệu kiểm toán được**, dùng lại đúng nó cho §10.6. Nếu thấy phiền → dùng **River cho detector** (thuần Python, pickle được), giữ CapyMOA cho ARF.

---

## 14. Công nghệ

### 14.1. Bản đồ thư viện theo thành phần

| Thành phần | Thư viện | Tự viết |
|---|---|---|
| Model offline | sklearn, LightGBM | — |
| Online ARF | **CapyMOA** | Adapter numpy ↔ Instance |
| Online tuyến tính | sklearn `SGDRegressor` | Vòng lặp label delay |
| **Drift detector** | **CapyMOA** `drift.detectors` (fallback River) | Logic phân tầng warning/drift |
| Drift report (D1) | **Evidently** | — |
| XAI | **SHAP** | Context Engine, Evidence builder |
| Versioning | **MLflow** Model Registry (alias champion/challenger) | Lớp bọc mỏng ~80 dòng |
| `replay.py` | numpy | **toàn bộ** ~80 dòng |
| `retraining.py` | sklearn/LightGBM `sample_weight` | ~100 dòng |
| `promotion.py` | — | **toàn bộ** ~80 dòng |
| `forgetting.py` | numpy | **toàn bộ** ~60 dòng |
| `state_machine.py` | — | **toàn bộ** ~150 dòng |

Tổng tự viết ~**550–700 dòng**, phần lớn là logic điều kiện đơn giản.

### 14.2. Vì sao không có thư viện continual learning sẵn

Avalanche, Continuum, Sequoia, deep-river đều xây cho **mạng neural, thị giác, class-incremental** — giả định có `nn.Module`, task boundary rõ, nhãn lớp. Không dùng được cho hồi quy tabular streaming. CapyMOA/River thì ngược lại: cho model + detector, nhưng **cố tình không có** tầng "khi nào retrain, train trên gì, có promote không" — vì đó là quyết định của hệ thống. **Đúng chỗ trống đó là chỗ luận văn nằm.**

### 14.3. Hạ tầng

| Thành phần | Dùng | **Đừng dùng** | Vì sao |
|---|---|---|---|
| Lập lịch | **APScheduler** trong chính tiến trình learner | Airflow, Prefect, Dagster | Learner cần giữ state trong RAM; orchestrator chạy task rời rạc là sai mô hình |
| Vận chuyển "stream" | **một bảng DB** + watermark | Kafka, Redis Streams | Nhịp là 1 bar/ngày, không phải 10.000 event/giây |
| Lưu trữ | **SQLite (WAL)** → PostgreSQL | — | Một writer duy nhất |
| Dữ liệu lịch sử | **Parquet** | CSV | Giữ dtype, nén |
| Config | **pydantic-settings** + `configs/*.yaml` | hardcode | |
| Secrets | `.env` + `.gitignore` | commit key | |
| API | **FastAPI + Pydantic** | Flask | Pydantic ràng buộc schema |
| UI | **Streamlit** | React | Tiết kiệm thời gian cho ML/XAI |
| Log | `structlog`/JSON + MLflow metrics | `print()` | Cần truy vết từng bước stream |
| Đóng gói | venv + `run_learner.py` | Docker/K8s | Chỉ cần nếu thật sự deploy |

**Không đưa vào:** Kafka, Airflow, Redis, Feast, Ray, Kubernetes. Mỗi cái thêm vài ngày setup và **không trả lời thêm một RQ nào**. Nếu hội đồng hỏi về khả năng mở rộng, trả lời bằng **thiết kế** (hai tiến trình, watermark, state khôi phục được), không bằng việc đã cài Kafka.

### 14.4. Dependency

```txt
capymoa>=0.8            # ARF + drift detectors (CẦN JDK 11+)
river>=0.21             # fallback nếu CapyMOA vướng Java
scikit-learn>=1.4
lightgbm>=4.3
shap>=0.45
mlflow>=2.12
evidently>=0.4
fastapi pydantic pydantic-settings streamlit
pandas numpy pyarrow pyyaml apscheduler structlog pytest
```

⚠️ **CapyMOA cần JDK + `JAVA_HOME`** (chạy trên MOA/Java qua JPype). Trên Windows đây là bước setup thật → **spike 1 buổi trước khi thiết kế quanh nó**: cài JDK, import được, chạy ARF trên dữ liệu giả, chạy detector trên chuỗi có điểm gãy, và **feed từng instance trong vòng lặp tự viết** (không dùng `prequential_evaluation` có sẵn — nó train ngay sau predict, với `h > 1` bar là **leakage**).

---

## 15. Cấu trúc repository

```text
DATN/
├── configs/                    # sources.yaml, features.yaml, models.yaml, continual.yaml, drift.yaml
├── data/
│   ├── raw/                    # parquet, phân vùng year/month, APPEND-ONLY
│   ├── processed/
│   ├── exam_sets/              # lát giữ riêng mỗi regime — KHÔNG BAO GIỜ vào replay buffer
│   └── loader.py               # 4 split + cơ chế khoá holdout
├── data_agent/
│   ├── sources/                # lbma.py, fred.py, sjc.py, vietcombank.py, yahoo.py
│   ├── collector.py  scheduler.py  quality.py
├── features/
│   ├── registry.py             # tên, nguồn, công thức, window, lag, concept
│   ├── builder.py              # build_batch() + build_one() — MỘT nguồn sự thật
│   └── normalizer.py           # Welford running statistics
├── models/
│   ├── base.py                 # interface chung + adapter sklearn/CapyMOA
│   ├── naive.py  ridge.py  random_forest.py  lightgbm_model.py
│   ├── hybrid.py               # ResidualHybrid + DynamicWeight
│   └── train.py  predict.py
├── evaluation/
│   ├── splitters.py            # walk-forward + purge + embargo
│   ├── prequential.py          # test-then-train + label delay queue
│   ├── metrics.py  reports.py
├── online_learning/
│   ├── stream_source.py        # HistoricalReplaySource | LiveSource
│   └── learner_loop.py
├── continual_learning/
│   ├── state_machine.py        # bộ điều phối — viết SAU CÙNG
│   ├── triggers.py  replay.py  retraining.py
│   ├── promotion.py  forgetting.py  model_registry.py
├── xai/
│   ├── shap_explainer.py  context_engine.py  concept_mapper.py
│   ├── evidence.py  schema.py  llm_explanation.py
│   └── explanation_drift.py
├── agent/                      # graph.py, tools.py, prompts.py
├── api/main.py
├── frontend/app.py
├── experiments/                # một script cho mỗi thí nghiệm §16
├── tests/                      # test_leakage.py, test_features.py, test_drift.py, test_stream_batch_equiv.py
├── notebooks/                  # chỉ explore, KHÔNG nằm trong đường chạy production
├── docs/
├── run_learner.py
└── requirements.txt
```

---

## 16. Ma trận thí nghiệm

### 16.1. Ma trận chính — 9 run

| | Static | Online | Continual (drift + replay) |
|---|---|---|---|
| Naive | tham chiếu | — | — |
| Ridge | 1 | 1 | 1 |
| RF / ARF | 1 | 1 | 1 |
| LightGBM | 1 | 1 (refit lá) | 1 |

Cộng: **Residual hybrid** (1 run mới, `g` streaming rất nhanh) + **Dynamic weight** (**0 run mới** — tái dùng dự đoán đã log) → **~11 dòng kết quả, ~10 lần train**.

Toàn bộ là **một vòng lặp config**, không phải 9 lần làm việc:
```python
for family in [Naive, Ridge, RandomForest, LightGBM]:
    for regime in [STATIC, ONLINE, CONTINUAL]:
        run(family, regime, horizon=1, seed=42)
```

### 16.2. Ba quy tắc chặn nổ tổ hợp

1. **Hybrid chỉ làm trên một họ** (LightGBM) — 3 họ × 2 biến thể là 6 cấu hình không thêm insight.
2. **Cố định `h = 1 phiên`** cho ma trận chính. Quét 4 horizon → 9 thành 36. Horizon sensitivity chỉ trên champion, ở cuối.
3. **Seed chỉ nhân cho champion** — ma trận chính 1 seed; champion + biến thể continual chạy 5 seed, báo mean ± std.

Với 5.700 dòng, LightGBM fit < 1 giây → toàn bộ ma trận chạy trong vài phút. **Nút cổ chai là thời gian viết harness và kiểm tra leakage, không phải compute.**

### 16.3. Thí nghiệm phụ

| # | Thí nghiệm | Trả lời |
|---|---|---|
| E1 | `train_years ∈ {3, 10, 22}` × `decay_λ ∈ {0, 0.005, 0.02}` | Lịch sử dài có giúp không? Cần giảm trọng số cũ bao nhiêu? |
| E2 | Bộ A (real yield TIPS, 6k dòng) vs bộ C (xấp xỉ, 9,2k dòng) | Chính xác hay nhiều dữ liệu quan trọng hơn? |
| E3 | `N_r : N_p ∈ {100:0, 70:30, 50:50}` | Replay chống quên được bao nhiêu? |
| E4 | `trigger = D2` vs `D2 ∪ D4` | **RQ3** — explanation drift có phải tín hiệu sớm? |
| E5 | Feature theo mức giá vs feature dừng (LightGBM) | Hình dự đoán **nằm ngang phẳng lì** — chứng minh tại sao phải dùng feature dừng |
| E6 | Lưới `delta` của detector → delay ↔ false alarm | Chọn tham số detector |
| E7 | Human eval: explanation feature-level vs context-level | **RQ1** |
| E8 | Detector trên premium VN vs ngày sự kiện chính sách đã biết | Drift detection **có ground truth** |
| E9 | Kiểm tra độ bền target trên AM fix thay vì PM | Kết luận có phụ thuộc lựa chọn fix không? |

### 16.4. Báo cáo phải có kết quả âm

Nếu continual learning **không** cải thiện, hoặc gây instability, hoặc model không thắng naive — **phải nêu rõ**. Trung thực về kết quả âm có giá trị hơn một bảng số đẹp không kiểm chứng được.

---

## 17. Quyết định còn mở & rủi ro

### 17.1. Đã chốt

| Quyết định | Lý do |
|---|---|
| Target = **LBMA gold PM fix**, log return, `h = 1 phiên` | Dấu thời gian chính xác, chính thức, miễn phí, lịch sử 1968 |
| Dữ liệu **từ 2004** (kịch bản A), độ dài là tham số | 5.949 dòng, đủ mọi feature số; nút thắt là `DFII10` (2003) |
| **Không dùng giá vàng VN làm target chính** | Premium 6,35% do chính sách; spread 2,11% > biến động ngày; không có lịch sử |
| Bộ model: **Naive + Ridge + RandomForest/ARF + LightGBM** | Naive là bắt buộc để bảng so sánh có nghĩa |
| Kiến trúc chính: **Residual hybrid** (LightGBM đóng băng + online learner) | Không quên + SHAP cộng tính, chính xác & rẻ |
| **CapyMOA ưu tiên**, River fallback | Yêu cầu đề tài. ⚠️ `docs/final_document.md` §13 ghi River → **cần sửa docs cho khớp** |
| **Bỏ DL** (MLP, LSTM, Transformer) | Xem 17.2 |
| Đường XAI chạy trên **LightGBM**, không phải ARF | TreeExplainer chính xác & nhanh; ARF phải xấp xỉ |
| Feature **bắt buộc bất biến theo thang giá** | Model cây không ngoại suy được |

### 17.2. Đã cân nhắc và loại: Deep Learning

Đã xem xét thêm MLP tabular (mở ra thí nghiệm EWC vs replay — văn liệu continual learning kinh điển đều là gradient-based). **Quyết định: không làm.** Lý do: 5.700 dòng thì GBDT gần như luôn thắng DL trên dữ liệu bảng; phương sai theo seed lớn với tỉ lệ nhiễu/tín hiệu của return vàng; SHAP chậm và kém ổn định hơn; và phần đóng góp chính (context-level XAI + continual learning) **không được lợi gì thêm**.

Hệ quả: mất họ phương pháp **regularization-based CL** trên mạng neural, nhưng vẫn giữ được bản rút gọn trên Ridge/SGD (`λ‖w − w_champ‖²`) — xem §9.2.

### 17.3. Còn mở — cần hỏi GVHD

- [ ] **Phạm vi news/sentiment:** có bắt buộc làm NLP pipeline, hay bộ A (chỉ feature số) là đủ? *(Open Question đang treo trong `docs/implementation_plan.md`)*
- [ ] Trọng số chấm điểm nghiêng về **độ chính xác dự đoán** hay **XAI + continual learning**?
- [ ] Nếu model không thắng naive baseline thì có bị coi là thất bại, hay chỉ cần phân tích trung thực?
- [ ] Có chấp nhận **nguồn dữ liệu bên thứ ba** (webgia, giavang.net) cho lịch sử giá vàng VN — chất lượng và điều khoản không rõ ràng?
- [ ] Có yêu cầu deploy thật (server chạy liên tục) hay chỉ cần demo local?
- [ ] Mốc khoá holdout: **2026-03-01** hay lùi về **2026-01-01** (được thêm ~45 bar, trọn năm dương lịch)?

### 17.4. Còn mở — cần hỏi nhóm

- [ ] Chốt KhanhDQ là Member mấy trong `docs/implementation_plan.md`?
- [ ] Ai giữ API key (OpenAI)? Lưu ở `.env`, không commit.
- [ ] **Chốt `explanation.json` schema TRƯỚC khi ai code** — đây là hợp đồng giữa Member 1 và Member 2.
- [ ] Git flow: branch theo member hay theo feature? Ai review?

### 17.5. Rủi ro và phương án dự phòng

| Rủi ro | Xác suất | Phương án |
|---|---|---|
| **CapyMOA vướng JDK trên Windows** | Trung bình | → River (thuần Python, `learn_one/predict_one` hợp vòng lặp từng mẫu hơn). **Spike ngay tuần này** |
| Detector CapyMOA không pickle được | Cao | Dựng lại state từ chuỗi lỗi trong DB (§13.3) — nên làm bất kể |
| Không model nào thắng naive | Trung bình | Vẫn còn nguyên RQ1/RQ3. Đổi sang dự đoán **hướng** hoặc **biến động** với horizon dài hơn; báo cáo trung thực |
| Yahoo 429 / đổi API | Cao | Đã không phụ thuộc — nguồn chính là LBMA + FRED |
| Không có lịch sử vàng VN | Chắc chắn | Thu thập từ hôm nay; giá VN chỉ là mở rộng (§1.5) |
| Hết thời gian | Trung bình | Thứ tự MVP ở README §10. Continual ở mức "detect → retrain → validate → register" là **đã đạt MVP** |

### 17.6. Thứ tự triển khai

```text
0. ⏰ Script thu thập SJC + Vietcombank hằng ngày        ← LÀM NGAY, mỗi ngày chậm là mất dữ liệu
1. Spike CapyMOA (JDK, ARF, detector, vòng lặp từng instance)
2. data_agent/sources/ (LBMA + FRED) → raw parquet bitemporal
3. features/registry.py + builder.py + test tính dừng + test batch≡stream
4. evaluation/splitters.py + prequential.py + tests/test_leakage.py   ← chặn lỗi phá cả đề tài
5. models/base.py + 4 model → ma trận Static (§16.1)
6. online_learning/ (StreamSource + learner_loop) → cột Online
7. xai/ (SHAP → Context Engine → Evidence → explanation.json)
8. continual_learning/: replay → triggers → retraining → promotion → forgetting → state_machine
9. Kiểm chứng detector bằng drift giả (§10.6)
10. Cột Continual + thí nghiệm phụ E1–E9
11. agent/ + api/ + frontend/
12. Mở khoá holdout MỘT LẦN → viết báo cáo
```

Bước 4 là chốt chặn quan trọng nhất: **không có splitter đúng và leakage test thì mọi con số sau đó đều vô nghĩa.**

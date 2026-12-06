# 📋 Tổng hợp: Giao tiếp M1 ↔ M2, Data Flow & Concept Explain

> **Branch:** `fix/module1-module2-compatibility` | **Ngày:** 2026-10-04

---

## MỤC LỤC

| Phần | Nội dung |
|:---:|---|
| **1** | [Features lúc train lấy ở đâu? Luồng data M1 → M2](#1-features-lúc-train-lấy-ở-đâu) |
| **2** | [Giao tiếp M1 ↔ M2 — 4 cách với ưu nhược điểm](#2-giao-tiếp-m1--m2--4-cách) |
| **3** | [`concepts.yaml` là gì? Giải phẫu từng trường](#3-conceptsyaml-là-gì) |
| **4** | [Luồng hoạt động 6 bước — từ input đến output](#4-luồng-hoạt-động-6-bước) |
| **5** | [Ý nghĩa & đóng góp từng feature](#5-ý-nghĩa-từng-feature) |
| **6** | [Phân tích lỗi không tương thích](#6-lỗi-không-tương-thích) |

---

# 1. FEATURES LÚC TRAIN LẤY Ở ĐÂU?

## 1.1. Tổng quan 2 giai đoạn

Hệ thống có **2 giai đoạn** hoạt động khác nhau, feature đến từ **nguồn khác nhau**:

```mermaid
graph TD
    subgraph "GIAI ĐOẠN 1: TRAINING (offline, 1 lần)"
        A1["M1: Thu thập dữ liệu<br/>Yahoo Finance, FRED,<br/>GDELT, GPR Index"]
        A2["M1: Feature Engineering<br/>RSI, MACD, Returns,<br/>Volatility, Sentiment"]
        A3["M1: Xuất Parquet<br/>features_point_in_time.parquet<br/>2.172 rows × 26 cols"]
        A4["M2: Load Parquet<br/>data_utils.load_dataset()"]
        A5["M2: Tạo target<br/>target_return = shift(-1)"]
        A6["M2: Train 6 models<br/>TimeSeriesSplit"]
        A7["M2: Save best model<br/>saved_models/*.joblib"]

        A1 --> A2 --> A3
        A3 -->|"📁 FILE trên disk"| A4
        A4 --> A5 --> A6 --> A7
    end

    subgraph "GIAI ĐOẠN 2: INFERENCE (online, mỗi giờ/ngày)"
        B1["M1: Thu thập dữ liệu<br/>real-time"]
        B2["M1: Tính features<br/>cho thời điểm hiện tại"]
        B3["M1: Gọi API M2<br/>POST /explain"]
        B4["M2: Load model<br/>từ .joblib"]
        B5["M2: Predict + SHAP<br/>+ Context Engine"]
        B6["M2: Trả JSON<br/>Explanation Object"]
        B7["M1: Agent hiển thị<br/>cho người dùng"]

        B1 --> B2 --> B3
        B3 -->|"🌐 REST API"| B4
        B4 --> B5 --> B6
        B6 -->|"🌐 REST API"| B7
    end

    A7 -.->|"Model đã train"| B4
```

## 1.2. Giai đoạn Training — Features lấy từ FILE

### Bước 1: M1 tạo Feature Store (Parquet file)

**File M1:** [`features/builder.py`](file:///D:/DATN/module-1/features/builder.py)

```python
# M1 builder.py — tổng hợp tất cả features
feats = pd.concat([
    build_gold_features(panel),        # RSI, MACD, returns, volatility
    build_market_features(panel),      # DXY, VIX, S&P, Oil, Silver
    build_macro_features(panel),       # Yield, CPI, Fed rate
    build_sentiment_features(panel),   # GPR, conflict, sentiment, news
], axis=1)
feats["target_return_next_24h"] = panel["gold_close"].shift(-1) / panel["gold_close"] - 1
feats.to_parquet("data/processed/features_point_in_time.parquet")
```

**Output:** File `features_point_in_time.parquet` — 2.172 rows × 26 columns

### Bước 2: M2 load Parquet → Train

**File M2:** [`models/data_utils.py`](file:///D:/DATN/module-2/models/data_utils.py) → [`models/train.py`](file:///D:/DATN/module-2/models/train.py)

```python
# M2 data_utils.py — load data
df = pd.read_parquet("data/processed/features_point_in_time.parquet")  # hoặc CSV
df = df.sort_values('timestamp').reset_index(drop=True)

# Tạo target
df['target_return'] = (future_price - df['gold_price']) / df['gold_price']

# Lấy feature columns (loại trừ timestamp, target, gold_price)
feature_cols = [col for col in df.columns if col not in exclude_cols]

# M2 train.py — train tất cả 6 models
for model_name, factory_fn in MODEL_REGISTRY.items():
    for train_idx, test_idx in TimeSeriesSplit(n_splits=5):
        model = factory_fn()
        model.fit(X_train, y_train)     # ← FEATURES VÀO ĐÂY
    joblib.dump(best_model, "saved_models/xgboost_best.joblib")
```

> [!IMPORTANT]
> **Lúc training, M2 dùng TẤT CẢ columns trong parquet làm features** (trừ `timestamp`, `gold_price`, `target_return`). Model **không biết** column nào thuộc concept nào — nó chỉ thấy 24 con số input → 1 con số output. `concepts.yaml` **hoàn toàn không liên quan** đến training.

### Bước 2b: M2 đang dùng Sample Data (tự sinh)

> [!WARNING]
> Hiện tại M1 chưa bàn giao parquet thật, nên M2 **tự tạo dữ liệu giả** bằng [`scripts/generate_sample_data.py`](file:///D:/DATN/module-2/scripts/generate_sample_data.py). Data này có 28 features với tên **theo convention M2** (e.g., `dxy`, `rsi_14`, `macd`), **KHÔNG khớp** với tên M1 sẽ dùng (`dxy_return_24h`, `gold_rsi_14`, `gold_macd_diff`).

```python
# M2 generate_sample_data.py — tạo data với TÊN M2
df = pd.DataFrame({
    'gold_price': gold_price,
    'sma_7': sma_7, 'sma_24': sma_24, 'sma_72': sma_72,    # M1 KHÔNG CÓ
    'ema_12': ema_12, 'ema_26': ema_26,                      # M1 KHÔNG CÓ
    'rsi_14': rsi_14,                        # M1 gọi: gold_rsi_14
    'macd': macd,                            # M1 gọi: gold_macd_diff (khác nghĩa)
    'dxy': dxy,                              # M1 gọi: dxy_return_24h (khác nghĩa)
    'us_10y_yield': yield_10y,               # M1 gọi: us10y_yield_change_24h
    'sentiment_score': sentiment,            # M1 gọi: news_sentiment_mean
    # ...
})
```

## 1.3. Giai đoạn Inference — Features lấy qua API

### M1 gọi M2 API:

```python
# M1 Agent gọi POST /explain
import httpx
response = httpx.post("http://localhost:8000/explain", json={
    "dxy_return_24h": -0.012,        # ← M1 tính real-time
    "us10y_yield_change": -0.05,
    "vix_change": 0.15,
    "sp500_return_24h": -0.01,
    "gold_rsi_14": 53.44,
    "oil_return_24h": 0.02,
    # ...
})
explanation = response.json()  # ← Explanation Object
```

### M2 API nhận và xử lý:

**File M2:** [`api/xai_routes.py`](file:///D:/DATN/module-2/api/xai_routes.py#L37-L47)

```python
# M2 xai_routes.py — Pydantic schema (HIỆN TẠI SẼ REJECT vì tên lệch!)
class FeaturesInput(BaseModel):
    dxy_return_24h: float           # ← Phải khớp tên M1 gửi
    us10y_yield_change: float
    vix_change: float
    sp500_return_24h: float = 0.0
    gold_rsi_14: float = 50.0
    oil_return_24h: float = 0.0
    # ⚠️ Schema này có 8 fields, nhưng model train trên 28 features → THIẾU
```

## 1.4. Tóm tắt: Feature đến từ đâu?

| Giai đoạn | Feature nguồn | Cách giao tiếp | File liên quan |
|---|---|---|---|
| **Training** | M1 Parquet file → M2 load | 📁 **File trên disk** (copy/share) | M1: `builder.py` → M2: `data_utils.py` |
| **Inference** | M1 tính real-time → gửi M2 | 🌐 **REST API** (POST /explain) | M1: Agent → M2: `xai_routes.py` |
| **Explain** | SHAP tính từ model + data | Internal M2 | M2: `shap_explainer.py` |
| **Evidence** | Feature values + YAML templates | Internal M2 | M2: `evidence.py` + `concepts.yaml` |

---

# 2. GIAO TIẾP M1 ↔ M2 — 4 CÁCH

## Cách 1: YAML Config File (hiện tại M2 đang dùng)

```
M1: Thêm feature → Sửa concepts.yaml (shared file) → Git commit
M2: concept_mapper.py đọc YAML lúc runtime → Context Engine gom SHAP
```

| ✅ Ưu điểm | ❌ Nhược điểm |
|---|---|
| Đơn giản, human-readable | Không validate tự động — sai YAML = silent failure |
| Git diff dễ review | Sync thủ công — M1 quên sửa YAML → lỗi không biết |
| Không cần infrastructure thêm | M1 phải hiểu cấu trúc YAML của M2 |
| Phù hợp dự án nhỏ, DATN | Thiếu schema validation |

## Cách 2: Database (SQLAlchemy / SQLite)

```
M1: INSERT feature mới vào bảng feature_registry
M2: SELECT concept mapping từ DB thay vì đọc YAML
```

| ✅ Ưu điểm | ❌ Nhược điểm |
|---|---|
| Validate qua SQL constraint | Over-engineering cho DATN |
| Tracking ai thêm gì, khi nào | Cần build Admin API |
| Tích hợp DB hiện có | Khó đọc hơn YAML |
| M1 tự đăng ký → M2 tự nhận | Template JSON trong DB khó review |

## Cách 3: Shared Python Package (Feature Contract)

```
shared_contracts/feature_contract.py → M1 import validate, M2 import mapping
```

| ✅ Ưu điểm | ❌ Nhược điểm |
|---|---|
| Type-safe (Pydantic validate) | Coupling cao — import dependency |
| Single source of truth | Thay đổi cần cả 2 bên cập nhật |
| IDE autocomplete, dễ test | Evidence template dạng code, khó đọc |
| CI/CD integration tự nhiên | Phải rebuild khi thay đổi |

## Cách 4: REST API Feature Registry

```
M1: POST /registry/features đăng ký feature mới
M2: GET /registry/concepts lấy mapping
```

| ✅ Ưu điểm | ❌ Nhược điểm |
|---|---|
| Hoàn toàn loose-coupled | Over-engineering nghiêm trọng |
| Dynamic runtime | Cần chạy thêm 1 service |
| Validation API real-time | Network dependency |
| Production-ready | Không thực tế cho 2-3 người |

### So sánh nhanh:

| Tiêu chí | YAML | Database | Python Package | REST API |
|---|:---:|:---:|:---:|:---:|
| Phức tạp | ⭐ | ⭐⭐ | ⭐⭐ | ⭐⭐⭐⭐ |
| Validation | ❌ | ✅ | ✅✅ | ✅✅ |
| Phù hợp DATN | ✅✅ | ✅ | ✅✅ | ❌ |
| Git review | ✅✅ | ❌ | ✅ | ❌ |

> [!TIP]
> **Gợi ý:** Giữ **YAML** (dễ đọc) + thêm **Python validator** nhỏ (kiểm tra YAML khớp parquet lúc test).

---

# 3. `concepts.yaml` LÀ GÌ?

## 3.1. Định nghĩa

`concepts.yaml` là **bản đồ ánh xạ** từ features kỹ thuật (con số máy hiểu) sang khái niệm kinh tế (market concepts — người hiểu):

```
28 features riêng lẻ  ──→  10 market concepts  ──→  3-4 giải thích chính
     (máy hiểu)                (gom nhóm)              (người hiểu)
```

> [!IMPORTANT]
> `concepts.yaml` **KHÔNG ảnh hưởng model prediction**. Model predict hoàn toàn từ features. YAML chỉ ảnh hưởng **cách giải thích** kết quả.

## 3.2. Giải phẫu — Ví dụ concept thường và event-driven

````carousel
**Concept thường (luôn có dữ liệu)**

```yaml
USD Weakness:                          # (A) TÊN CONCEPT
  description: "USD suy yếu → hỗ trợ  # (B) MÔ TẢ
    giá vàng"
  positive_direction: gold_bullish     # (C) HƯỚNG TÁC ĐỘNG
  features:                            # (D) DANH SÁCH FEATURES ★
    - dxy
  evidence_templates:                  # (E) MẪU CÂU GIẢI THÍCH ★
    dxy:
      positive: "Chỉ số USD (DXY)     # (E1) Khi value ≥ 0
        ở mức {value:.1f}"
      negative: "Chỉ số USD (DXY)     # (E2) Khi value < 0
        ở mức {value:.1f}"
      unit: raw_value                  # (E3) Loại đơn vị
```
<!-- slide -->
**Concept event-driven (chỉ khi có sự kiện)**

```yaml
Geopolitical Risk:                     # (A) TÊN CONCEPT
  description: "Rủi ro địa chính trị" # (B) MÔ TẢ
  positive_direction: gold_bullish     # (C) HƯỚNG TÁC ĐỘNG
  is_event_driven: true                # (F) CỜ EVENT-DRIVEN
  features:                            # (D) DANH SÁCH FEATURES ★
    - gpr_index
    - conflict_intensity
    - sanctions_score
  default_values:                      # (G) GIÁ TRỊ MẶC ĐỊNH
    gpr_index: 0.0
    conflict_intensity: 0.0
    sanctions_score: 0.0
  evidence_templates:                  # (E) MẪU CÂU GIẢI THÍCH ★
    gpr_index:
      high: "⚠️ GPR CAO ({value:.1f})"   # (E4) Mức cao
      moderate: "GPR vừa ({value:.1f})"   # (E5) Mức vừa
      low: "GPR ổn định ({value:.1f})"    # (E6) Mức thấp
      unit: gpr_scale                     # (E3) Loại đơn vị
      thresholds:                          # (H) NGƯỠNG PHÂN LOẠI
        high: 75
        moderate: 50
```
````

## 3.3. Bảng chi tiết từng trường

| Ký hiệu | Trường | Bắt buộc? | Đóng góp cho M2 | Dùng ở bước |
|:---:|---|:---:|---|:---:|
| **(A)** | Tên concept (key) | ✅ | Hiển thị trong JSON: `contexts[].name` | Bước 3, 5 |
| **(B)** | `description` | ✅ | Mô tả concept → LLM đọc để viết NL | Bước 3, 6 |
| **(C)** | `positive_direction` | ⚠️ | Chỉ dẫn hướng. **Chưa dùng** trong code hiện tại | — |
| **(D)** | `features` list | ✅ ★ | **QUAN TRỌNG NHẤT** — Context Engine gom SHAP theo list này | Bước 3 |
| **(E)** | `evidence_templates` | ✅ ★ | Mẫu câu tiếng Việt cho Evidence Mapper | Bước 4 |
| **(E1/2)** | `positive`/`negative` | ✅ | Template khi value ≥ 0 / < 0 | Bước 4 |
| **(E3)** | `unit` | ⚠️ | Quyết định logic phân nhánh (`rsi`, `raw_value`, `percent`, threshold-based) | Bước 4 |
| **(E4/5/6)** | `high`/`moderate`/`low` | Event | Template 3 mức cho event-driven features | Bước 4 |
| **(F)** | `is_event_driven` | ⚠️ | Đánh dấu → fill default khi không có data | Bước 3 |
| **(G)** | `default_values` | Event | Giá trị mặc định (thường = 0.0) | Bước 3 |
| **(H)** | `thresholds` | Event | Ngưỡng phân loại value → high/moderate/low | Bước 4 |

**★ = Trường quyết định, thiếu là hỏng pipeline**

---

# 4. LUỒNG HOẠT ĐỘNG 6 BƯỚC

## Tổng quan

```mermaid
graph TD
    subgraph "Input"
        IN["M1 gửi 1 row features"]
    end

    subgraph "Bước 1: Prediction"
        S1["model.predict(features)"]
        S1R["expected_return = +0.23%"]
    end

    subgraph "Bước 2: SHAP"
        S2["TreeExplainer.shap_values()"]
        S2R["28 SHAP values"]
    end

    subgraph "Bước 3: Context Engine"
        S3A["Đọc YAML trường (D) features"]
        S3B["Gom SHAP theo concept"]
        S3C["Normalize + Classify strength"]
    end

    subgraph "Bước 4: Evidence"
        S4A["Đọc YAML trường (E) templates"]
        S4B["Format template + value"]
        S4R["Câu tiếng Việt"]
    end

    subgraph "Bước 5-6: Output"
        S5["Đóng gói JSON"]
        S6["LLM viết đoạn văn"]
    end

    IN --> S1 --> S1R
    IN --> S2 --> S2R
    S2R --> S3A --> S3B --> S3C
    S3C --> S4A --> S4B --> S4R
    S1R --> S5
    S4R --> S5 --> S6

    style S3A fill:#ff9800,color:white
    style S4A fill:#ff9800,color:white
```

> YAML chỉ tham gia ở **Bước 3** (cam) và **Bước 4** (cam). Bước 1–2 không cần YAML.

---

## Bước 0: M1 gửi features

```python
X_sample = pd.DataFrame([{"dxy": 98.46, "us_10y_yield": 4.57, "vix": 21.54, ...}])
```

> [!IMPORTANT]
> Tên cột DataFrame **PHẢI KHỚP CHÍNH XÁC** với tên trong `(D) features` của YAML. `dxy_return_24h` ≠ `dxy` → feature bị bỏ qua.

## Bước 1: Prediction (không cần YAML)

**File:** [`explanation.py` L66](file:///D:/DATN/module-2/xai/explanation.py#L66)

```python
prediction = self.predictor.predict(X_sample)
# → {"expected_return": 0.0023, "direction": "bullish", "horizon": "24h"}
```

## Bước 2: SHAP (không cần YAML)

**File:** [`shap_explainer.py` L32-54](file:///D:/DATN/module-2/xai/shap_explainer.py#L32)

```python
shap_result = self.shap_explainer.explain(X_sample)
# shap_values = {"dxy": +0.00217, "us_10y_yield": -0.00400, "sma_7": +0.00130, ...}
# feature_values = {"dxy": 98.46, "us_10y_yield": 4.57, "sma_7": 1402.61, ...}
```

Mỗi SHAP value = **đóng góp biên** của feature đó vào prediction:
- `dxy: +0.00217` → DXY đóng góp +0.217% vào dự đoán (bullish)
- `us_10y_yield: -0.00400` → Yield kéo prediction xuống 0.4% (bearish)

## Bước 3: Context Engine ★ (DÙNG YAML)

**File:** [`context_engine.py` L44-130](file:///D:/DATN/module-2/xai/context_engine.py#L44)

### 3a. Đọc `(D) features` từ YAML — gom SHAP

```python
# YAML nói concept "Trend Indicators" có features: [sma_7, sma_24, sma_72, ema_12, ema_26]
for feature in concept_info["features"]:   # ← ĐỌC TỪ YAML
    if feature in shap_values:             # ← KHỚP TÊN VỚI DATA
        concept_shap_sum += shap_values[feature]
```

**Ví dụ cụ thể:**

```
Concept "Trend Indicators", YAML: features = [sma_7, sma_24, sma_72, ema_12, ema_26]

SHAP values:    sma_7=+0.00130, sma_24=+0.00085, sma_72=-0.00006,
                ema_12=+0.00259, ema_26=+0.00109
                ─────────────────────────────────────────────
Concept Score = 0.00130 + 0.00085 + (-0.00006) + 0.00259 + 0.00109 = +0.00577
```

### 3b. Normalize

```python
total_abs = |0.00577| + |0.00400| + |0.00217| + ... = 0.01522
normalized["Trend Indicators"] = 0.00577 / 0.01522 = 0.379 (37.9%)
```

### 3c. Classify strength

```python
# 0.379 ≥ 0.3 (moderate threshold) → strength = "moderate"
```

### 3d. Output context:

```python
{
    "name": "Trend Indicators",        # ← YAML (A)
    "score": 0.00577,                  # ← tính từ SHAP + YAML (D)
    "normalized_score": 0.379,
    "strength": "moderate",
    "description": "Tín hiệu xu...",   # ← YAML (B)
    "contributing_features": [          # ← YAML (D) + data
        {"name": "sma_7", "value": 1402.61, "shap": +0.00130},
        {"name": "ema_12", "value": 1403.24, "shap": +0.00259},
        ...
    ]
}
```

## Bước 4: Evidence Mapper ★ (DÙNG YAML)

**File:** [`evidence.py` L19-78](file:///D:/DATN/module-2/xai/evidence.py#L19)

Với mỗi feature trong `contributing_features`, đọc `(E) evidence_templates` từ YAML:

```python
templates = get_evidence_templates()   # ← ĐỌC TỪ YAML
template = templates["sma_7"]         # → {"positive": "SMA 7h = ${value:.2f}", "unit": "raw_value"}
# value = 1402.61, value ≥ 0 → dùng "positive"
# Output: "SMA 7h = $1402.61"
```

**3 loại logic theo `unit`:**

| `unit` | Logic | Ví dụ output |
|---|---|---|
| `raw_value` / `raw` | value ≥ 0 → positive, < 0 → negative | `"Giá dầu = $72.60/barrel"` |
| `rsi` | ≥70 → high, ≤30 → low, else → neutral | `"RSI 14 = 53 (trung tính)"` |
| `gpr_scale` (có thresholds) | ≥75 → high, ≥50 → moderate, else → low | `"⚠️ GPR CAO (82.0)"` |
| `percent` | Tính `abs_pct = abs(value)*100` | `"Momentum 24h -1.28%"` |

## Bước 5: Đóng gói JSON

```python
explanation_object = {
    "prediction": {"expected_return": 0.0023, "direction": "bullish", ...},
    "contexts": [
        {"name": "Trend Indicators", "strength": "moderate", "evidence": ["SMA 7h = $1402.61", ...], ...},
        {"name": "Real Yield Pressure", "strength": "weak", ...},
        ...  # 8-10 concepts, sorted by |score| descending
    ],
    "uncertainty": 0.0,
    "metadata": {"n_features": 28, "n_contexts": 8}
}
```

## Bước 6: LLM → Đoạn văn tiếng Việt

```
**Dự đoán:** Giá vàng dự kiến tăng khoảng 0.2% trong 24h tới.
**Bối cảnh:** Tín hiệu xu hướng vừa phải (SMA 7h = $1402.61; EMA 12 = $1403.24).
**Độ tin cậy:** Cao.
⚠️ Không phải lời khuyên đầu tư.
```

## Sơ đồ trường YAML dùng ở mỗi bước:

```
Trường YAML          Bước 1   Bước 2   Bước 3       Bước 4        Bước 5   Bước 6
                    Predict    SHAP   Context Eng   Evidence      JSON      LLM
──────────────      ───────   ──────  ───────────   ────────     ──────    ──────
(A) Tên concept       —        —       → name         —         → JSON    → text
(B) description       —        —       → desc         —         → JSON    → text
(D) features ★        —        —       → GOM SHAP     —         → JSON      —
(E) templates ★       —        —         —          → FORMAT    → JSON      —
(E3) unit             —        —         —          → logic       —         —
(H) thresholds        —        —         —          → ngưỡng      —         —
(F) is_event          —        —       fill default    —           —         —
(G) default_values    —        —       fill 0.0        —           —         —
```

---

# 5. Ý NGHĨA TỪNG FEATURE

## 5.1. 28 Features M2 kỳ vọng

### Nhóm Kinh tế vĩ mô

| Feature | Ý nghĩa | Đóng góp model | Concept |
|---|---|---|---|
| `dxy` | Sức mạnh USD vs 6 ngoại tệ | USD yếu → vàng tăng (nghịch tương quan) | USD Weakness |
| `us_10y_yield` | Lợi suất trái phiếu Mỹ 10Y | Yield cao → giữ vàng tốn cơ hội → bearish | Real Yield |
| `fed_rate` | Lãi suất Fed | Fed tăng → USD mạnh → bearish vàng | Real Yield |
| `vix` | Chỉ số sợ hãi S&P 500 | VIX cao → hoảng loạn → mua vàng trú ẩn | Safe-Haven |
| `sp500` | S&P 500 level | S&P giảm → risk-off → mua vàng | Safe-Haven |
| `crude_oil` | Giá dầu thô WTI | Dầu tăng → lạm phát → vàng hedge inflation | Energy |

### Nhóm Kỹ thuật

| Feature | Ý nghĩa | Đóng góp model | Concept |
|---|---|---|---|
| `rsi_14` | RSI 14 kỳ (0–100) | >70 quá mua, <30 quá bán → reversal signal | Momentum |
| `momentum_24h/6h/1h` | Return vàng trong 24h/6h/1h | Đo quán tính ngắn hạn → trend continuation | Momentum |
| `macd` | EMA12 - EMA26 | >0 = bullish crossover, xác nhận xu hướng | Momentum |
| `macd_signal` | EMA9 của MACD | MACD cắt lên signal = buy signal | Momentum |
| `sma_7/24/72` | Trung bình di động 7h/24h/72h | Giá > SMA = uptrend, golden/death cross | Trend |
| `ema_12/26` | EMA nhanh/chậm | Thành phần MACD, phản ứng nhanh hơn SMA | Trend |
| `volatility_24h/72h` | Std dev returns | Regime detection: low-vol vs high-vol | Volatility |
| `bb_width` | Bollinger Band Width | Hẹp = sắp breakout, rộng = đang volatile | Volatility |

### Nhóm Tâm lý & Sự kiện

| Feature | Ý nghĩa | Đóng góp model | Concept |
|---|---|---|---|
| `sentiment_score` | Tone tin tức [-1, +1] | Positive = bullish, negative = bearish | Sentiment |
| `news_volume` | Số bài báo/giờ | Volume cao + sentiment cực đoan = big move | Sentiment |
| `social_buzz` | Social media mentions | Retail attention spike → volatility | Sentiment |
| `gpr_index` | GPR Index (0–100) | Địa chính trị căng → safe haven → bullish | Geopolitical |
| `conflict_intensity` | Cường độ xung đột | Chiến sự → uncertainty → vàng tăng | Geopolitical |
| `sanctions_score` | Cấm vận kinh tế | Disruption → inflation → bullish | Geopolitical |
| `fed_speech_score` | Hawkish/dovish Fed | Hawkish = bearish, dovish = bullish | Financial News |
| `macro_surprise` | Actual vs consensus | Tốt hơn KV → bearish, xấu hơn → bullish | Financial News |
| `crisis_indicator` | Tín hiệu khủng hoảng | Khủng hoảng → safe haven rush | Financial News |

## 5.2. 24 Features M1 thực tế cung cấp

| Feature M1 | Cách tính | Tương đương M2? |
|---|---|---|
| `gold_return_24h` | `pct_change(1)` trên gold_close | ≈ `momentum_24h` nhưng M1 là daily |
| `gold_momentum_7d` | `pct_change(5)` trên gold_close | Không có trong M2 (M2 có 1h/6h/24h) |
| `gold_volatility_30d` | `rolling(21).std()` log returns | ≈ `volatility_24h` nhưng window 30d vs 24h |
| `gold_rsi_14` | Wilder RSI 14 | = `rsi_14` (chỉ tên lệch) |
| `gold_macd_diff` | MACD histogram | ≠ `macd` (M2 muốn MACD line, M1 cho histogram) |
| `dxy_return_24h` | `pct_change(1)` trên DXY | ≠ `dxy` (M2 muốn raw value, M1 cho %) |
| `dxy_momentum_7d` | `pct_change(5)` trên DXY | Không có trong M2 |
| `dxy_volatility_14d` | `rolling(10).std()` | Không có trong M2 |
| `vix_change_24h` | `pct_change(1)` trên VIX | ≠ `vix` (M2 muốn raw value) |
| `sp500_return_24h` | `pct_change(1)` trên S&P | ≠ `sp500` (M2 muốn raw value) |
| `oil_return_24h` | `pct_change(1)` trên Oil | ≠ `crude_oil` (M2 muốn raw value) |
| `silver_return_24h` | `pct_change(1)` trên Silver | Không có trong M2 |
| `gold_silver_ratio` | gold / silver | Không có trong M2 |
| `us10y_yield_change_24h` | `diff(1)` trên US10Y | ≠ `us_10y_yield` (M2 muốn raw yield) |
| `tips_real_yield` | Raw TIPS 10Y từ FRED | Không có trong M2 |
| `yield_curve_slope` | US10Y - US02Y | Không có trong M2 |
| `cpi_yoy_latest` | CPI YoY, lag 45d | Không có trong M2 |
| `fed_funds_rate` | Raw Fed rate từ FRED | = `fed_rate` (chỉ tên lệch) |
| `geopolitical_risk_score` | Expanding min-max GPR [0,1] | ≈ `gpr_index` (tên + scale lệch) |
| `russia_us_conflict_intensity` | Lexicon scoring [0,1] | ≈ `conflict_intensity` (tên lệch, scope hẹp hơn) |
| `news_sentiment_mean` | FinBERT mean daily [-1,1] | = `sentiment_score` (chỉ tên lệch) |
| `news_volume` | COUNT headlines daily | ✅ **Khớp hoàn toàn** |

---

# 6. LỖI KHÔNG TƯƠNG THÍCH

## 6.1. Thống kê

```
✅ Khớp hoàn toàn:             1/28 features (news_volume)
⚠️ Tên lệch (rename OK):      5/28
⚠️ Ngữ nghĩa lệch (raw vs %): 6/28  ← NGHIÊM TRỌNG
❌ Thiếu hoàn toàn (critical): 10/28
❌ Thiếu event-driven (OK=0):   6/28
```

## 6.2. Vấn đề nghiêm trọng nhất: Raw vs Returns

| M2 kỳ vọng | M1 cung cấp | Vấn đề evidence |
|---|---|---|
| `dxy` = 98.46 (raw) | `dxy_return_24h` = -0.012 (%) | Template: `"DXY ở mức -0.012"` → **vô nghĩa** |
| `vix` = 21.5 (raw) | `vix_change_24h` = +0.15 (%) | `"VIX = 0.15"` thay vì `"VIX = 21.5"` |
| `crude_oil` = $72.6 (raw) | `oil_return_24h` = +0.02 (%) | `"Giá dầu = $0.02/barrel"` → **sai** |

**Gốc rễ:** M1 (Data Engineer) chuyển sang returns vì stationary tốt hơn cho model. M2 (XAI) cần raw values cho evidence template hiển thị. **Cả 2 đều đúng.**

**Giải pháp:** Gửi **cả 2** — returns cho model, kèm raw values cho evidence:

```python
# M1 gửi cả 2 dạng
{
    "dxy_return_24h": -0.012,    # ← model dùng
    "dxy_raw": 98.46,            # ← evidence template dùng
}
```

## 6.3. Bảng tóm tắt hành động

| # | Hành động | Ai | Ưu tiên |
|---|---|:---:|:---:|
| 1 | Thống nhất triết lý: gửi returns + raw values | M1+M2 | 🔴 |
| 2 | Rename features khớp convention | M2 sửa YAML | 🔴 |
| 3 | Fix scale GPR: [0,1] vs [0,100] thresholds | M2 sửa YAML | 🔴 |
| 4 | M1 bổ sung SMA/EMA/BB (dễ) | M1 | 🟡 |
| 5 | Quyết định daily vs hourly | M1+M2 | 🟡 |
| 6 | Thêm validator kiểm tra parquet vs YAML | M2 | 🟢 |
| 7 | Event-driven features fill default=0 | M2 (đã có) | ✅ |

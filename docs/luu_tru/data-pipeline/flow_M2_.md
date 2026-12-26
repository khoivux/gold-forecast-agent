Viewed sample_gold_data.csv:1-10

Chào bạn (Member 2), mình sẽ giải thích lại toàn bộ bức tranh từ góc nhìn của bạn nhé. 

Dưới đây là luồng hoạt động hiện tại của **Module 2 (M2)**, nguồn gốc dữ liệu, ý nghĩa các trường và cách `concepts.yaml` tham gia vào hệ thống.

---

### 1. Lúc Train thì Data lấy ở đâu? File nào?

Trong kiến trúc chuẩn, M2 sẽ nhận file `features_point_in_time.parquet` do **Member 1 (M1)** xử lý và gửi sang. 

Tuy nhiên, **hiện tại M1 chưa làm xong file đó**, nên bạn (M2) đang phải tự tạo dữ liệu giả (synthetic data) để code và test pipeline của mình.
- **File sinh dữ liệu:** `scripts/generate_sample_data.py`
- **File data đang dùng để train:** `data/sample_gold_data.csv` (có 1930 dòng, mỗi dòng là 1 giờ).

### 2. File này có các trường (features) gì và đóng góp ra sao?

File `sample_gold_data.csv` hiện chứa 28 features, chia làm 3 nhóm chính. Đây chính là input để model của bạn học:

**Nhóm 1: Kinh tế vĩ mô (Macro)**
- `dxy`: Sức mạnh đồng USD. Đóng góp: Tương quan nghịch với vàng (USD mạnh thì vàng giảm).
- `us_10y_yield`: Lợi suất trái phiếu Mỹ 10 năm. Đóng góp: Đo "chi phí cơ hội" khi giữ vàng (không đẻ ra lãi). Lợi suất tăng → vàng giảm.
- `vix`: Chỉ số sợ hãi. Đóng góp: Đo mức độ hoảng loạn của thị trường. Hoảng loạn → mua vàng trú ẩn → vàng tăng.
- `fed_rate`, `crude_oil`, `sp500`: Lãi suất Fed, Giá dầu, Chứng khoán Mỹ.

**Nhóm 2: Phân tích Kỹ thuật (Technical)**
- `sma_7`, `sma_24`, `sma_72`, `ema_12`, `ema_26`: Các đường trung bình giá. Đóng góp: Giúp model nhận diện thị trường đang trong xu hướng tăng (uptrend) hay giảm (downtrend).
- `rsi_14`: Chỉ số sức mạnh tương đối. Đóng góp: Báo hiệu khi nào thị trường "quá mua" (sắp giảm) hoặc "quá bán" (sắp tăng).
- `macd`, `macd_signal`: Xác nhận đà tăng/giảm.
- `volatility_24h`, `bb_width`: Đo độ biến động (thị trường đang tĩnh lặng hay giông bão).
- `momentum_1h/6h/24h`: Tốc độ thay đổi giá vàng trong quá khứ gần.

**Nhóm 3: Tâm lý (Sentiment)**
- `sentiment_score`: Điểm cảm xúc tin tức (-1 đến 1). Đóng góp: Tin tốt hay xấu.
- `news_volume`, `social_buzz`: Lượng tin tức và bàn tán trên mạng. Lượng bàn tán tăng vọt thường đi kèm biến động mạnh.

### 3. Các trường này liên quan gì đến `concepts.yaml`?

**QUAN TRỌNG:** Lúc **Train Model**, `concepts.yaml` **HOÀN TOÀN KHÔNG ĐƯỢC DÙNG ĐẾN**. Model XGBoost của bạn chỉ nhìn vào 28 con số trên và tự tìm ra quy luật toán học để dự đoán giá vàng. Nó không biết "DXY" là đồng USD, nó chỉ coi đó là "Feature X".

`concepts.yaml` chỉ xuất hiện ở bước **Giải thích (Explain)** sau khi model đã dự đoán xong.

**Vai trò của `concepts.yaml`:**
1. **Gom nhóm SHAP:** Model dự đoán xong, thư viện SHAP sẽ tính ra 28 con số ảnh hưởng của 28 features. `concepts.yaml` sẽ bảo hệ thống: *"Hãy lấy SHAP của sma_7, sma_24, ema_12 cộng lại với nhau, gọi chung tên là **Trend Indicators**"*.
2. **Dịch ra tiếng người:** Nếu `rsi_14` có giá trị 80, `concepts.yaml` sẽ cung cấp mẫu câu tiếng Việt: *"RSI 14 = 80 (quá mua)"* để hiển thị cho người dùng, thay vì quăng ra con số thô.

### 4. Tóm tắt Luồng hoạt động hiện tại của M2

Luồng của bạn đang chạy trơn tru qua 2 giai đoạn:

**Giai đoạn A: Training (Chạy bằng `scripts/run_pipeline_test.py`)**
1. Load `sample_gold_data.csv`.
2. Tạo cột `target_return` (lấy giá vàng tương lai chia cho giá vàng hiện tại).
3. Vứt vào Train 6 thuật toán (XGBoost, LightGBM, Random Forest...).
4. Chọn ra model tốt nhất và lưu thành file `saved_models/xgboost_best.joblib`.

**Giai đoạn B: Inference & Explain (Khi có request dự đoán)**
1. Load mô hình `xgboost_best.joblib`.
2. Nhận 1 dòng dữ liệu 28 features mới tinh.
3. **Model:** Dự đoán ra con số (VD: +0.2%).
4. **SHAP Explainer:** Bóc tách xem 28 features đóng góp bao nhiêu phần trăm vào con số +0.2% kia.
5. **Context Engine (DÙNG YAML):** Đọc `concepts.yaml`, gom 28 SHAP values thành ~10 Khái niệm (Concepts) để người dùng dễ hiểu.
6. **Evidence Mapper (DÙNG YAML):** Lắp các giá trị thực tế vào mẫu câu tiếng Việt.
7. **LLM Generator:** Bơm toàn bộ JSON vào GPT-4o-mini để viết thành 1 đoạn văn giải thích mượt mà.

**🔥 Vấn đề lớn nhất của bạn hiện tại:**
Khi M1 bàn giao data thật, tên cột của M1 (`dxy_return_24h`, `gold_rsi_14`) đang **không giống** với tên cột mà bạn đang dùng trong file sample và file YAML (`dxy`, `rsi_14`). Mình đã phân tích kỹ sự lệch pha này trong file `m1_m2_full_analysis.md` ở thư mục artifacts, bạn có thể xem lại để cùng M1 thống nhất nhé!
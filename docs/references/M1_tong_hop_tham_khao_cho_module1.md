# Tổng hợp 10 bài tham khảo → áp dụng cho Module 1 (Data & Feature)

> **Phạm vi:** đọc toàn bộ 10 file trong `docs/references/` và rút ra những gì dùng được cho **Module 1** (nguồn dữ liệu, xử lý dữ liệu, bộ feature, cách đánh giá). Phần mô hình (CNN/LSTM/GWO...) chỉ ghi ngắn vì thuộc M2/M3.
> **Ngày tổng hợp:** 2026-10-25. Số liệu trích đúng như bài báo báo cáo; các nhận định "độ tin cậy" và "đề xuất cho M1" là **đánh giá của tôi**, không phải kết luận của tác giả. Nội dung đối chiếu với trạng thái M1 sau P0–P3 (39 model features, xem `module-1/docs/CHANGELOG_M1.md`).

---

## 1. Tóm tắt nhanh (đọc phần này là đủ)

1. **Các bài xác nhận hướng đi hiện tại của M1:** dùng chuỗi thay đổi/return thay vì mức giá, chia train/test theo thời gian, tính độ trễ của dữ liệu vĩ mô, thêm GPR/sentiment, cấm nhìn trước tương lai. Đây là điểm M1 làm **tốt hơn phần lớn các bài** (nhiều bài dùng k-fold phân tầng, ffill/bfill, dự báo mức giá).
2. **Biến được dùng nhiều nhất** trong 10 bài: giá vàng và độ trễ của nó, DXY/tỷ giá, lợi suất 10Y, CPI/lạm phát, S&P 500, dầu, bạc, VIX, sentiment tin tức/mạng xã hội. M1 đã có gần đủ; **còn thiếu**: tỷ giá EUR/USD (ưu tiên thấp vì DXY đã chứa), khối lượng vàng/ETF, PPI/thất nghiệp/GDP, độ biến động ngắn hạn 5–10 ngày, các lag của return, Brent.
3. **Bằng chứng về sentiment còn yếu:** cải thiện nhỏ trên mẫu nhỏ (xem §6). Hai bài cho thấy lag 1–2 ngày của sentiment là hợp lý. Phù hợp với quyết định đặt tin tức là **feature tùy chọn**.
4. **Dự đoán hướng đi chỉ từ giá ≈ ngẫu nhiên:** bài phân loại hướng ngày kế báo cáo trung thực MCC ≈ 0 và ROC AUC ≈ 0,5 (§4.7). Nên đặt kỳ vọng thực tế khi M2 đánh giá và luôn so với baseline.
5. **Nhiều số "R² 0,95–0,99" trong các bài không đáng tin** vì dự báo mức giá (rất tự tương quan), dùng biến gần như trùng với vàng (SLV, GLD), hoặc chia dữ liệu không theo thời gian (§8). Không dùng các con số này làm mục tiêu.
6. **Việc M1 có thể làm thêm có giá trị nhất:** (a) sinh sẵn các **fold đánh giá theo thời gian** (rolling-origin) dùng chung cho M2/M3, (b) thêm nhãn hướng có vùng chết ±0,3% và nhãn |return|, (c) thêm vài feature còn thiếu. Chi tiết ở §9.

---

## 2. Bảng tổng quan 10 bài

Cột "Tin cậy PP" là đánh giá của tôi về tính vững của phương pháp (chia dữ liệu, rò rỉ, mẫu), không phải chất lượng nhà xuất bản. "Giá trị cho M1" chỉ mức hữu ích đối với dữ liệu/feature.

| # | Bài (năm, nơi đăng) | Bài toán | Dữ liệu chính | Chia dữ liệu | Kết quả báo cáo | Tin cậy PP | Giá trị cho M1 |
|:-:|---|---|---|---|---|:-:|:-:|
| 1 | Vidya & Hari (2020, IEEE RAICS) | LSTM dự báo mức giá | World Gold Council, giá vàng ngày (INR/oz) 1979-01-02 → 2020-07-31, 10.850 ngày | Không nêu rõ | RMSE 7,385 | Thấp | Thấp |
| 2 | Amini & Kalantari (2024, PLOS ONE) | CNN-BiLSTM + grid search, mức giá đóng cửa | Giá đóng cửa vàng 1978–2021 (GitHub `amirhosseinse7/Closing-gold-price`) | Theo thời gian 70/20/10 (train đến 2008-09-11, val đến 2017-03-08, test đến 2021-06-04); 5 lần chạy mỗi mô hình | R² 0,95; RMSE 34,87 (bảng) / 37,94 (kết luận, test) | Trung bình | Trung bình (quy trình đánh giá) |
| 3 | Wahed và cs. (2026, IEEE DTISD) – TFA-Net | Giá ngày kế, LSTM + Random Forest + attention | XAU/USD (LBMA) 2024-01 → 2025-10 (485 phiên) + sentiment FinBERT từ tweet | Theo thời gian 70/15/15, cửa sổ 30 ngày | MAPE 1,2% (có sentiment) vs 1,3% (không) | Trung bình–thấp | Trung bình (pipeline sentiment) |
| 4 | Taghipour và cs. (arXiv 2025-12) | LSTM ngày + LSTM tháng + MLP (GWO), dự báo high/low/close | 2010–2021: vàng, Dow Jones, dầu, USD index, khối lượng vàng (Yahoo) + GDP, PPI, CPI, lạm phát, thất nghiệp (Fed) | k-fold trên train/val, test ~10% | MAE close 0,21 USD; demo giao dịch ≈ +171–173%/3 tháng | **Thấp** (nghi rò rỉ) | Trung bình (ý tưởng 2 tần suất + danh sách vĩ mô) |
| 5 | Arnold và cs. (2026, IEEE ICCNCT) | CNN-LSTM-attention + sentiment, Streamlit + SHAP | XAU/USD, DXY, VIX, sentiment tiêu đề tin; ~3.500 quan sát 2010–2020 (Yahoo, FRED, WGC) | Nói "theo thời gian" nhưng dùng **chia phân tầng / stratified k-fold** | R² 94,2% vs RF 80,95%; RMSE 0,32 vs 0,82 (không rõ đơn vị) | **Thấp** | Trung bình (differencing, kiến trúc dịch vụ giống M1) |
| 6 | Saravanan và cs. (2026, IEEE TQCEBT) | CNN-BiLSTM + Bayesian optimization | GLD dataset `gld_price_data.csv`, 2.290 ngày 2008-01 → 2017-12 | Theo thời gian 70/15/15, 3 lần chạy | RMSE 0,0179 (thang chuẩn hóa), DA 78,9% | Trung bình–thấp | Thấp (metric) |
| 7 | Chrisstianto và cs. (2026, IEEE SIML) | **Phân loại hướng** ngày kế (NB, LR, SVM) | Giá vàng Indonesia (Logam Mulia) 2010-02-01 → 2025-11-14 | Theo thời gian 80/20 (train đến 2023-04-28) | LR: acc 0,583, F1 0,737, **MCC 0, AUC 0,5** | **Cao** (báo cáo trung thực) | Cao (feature + nhãn) |
| 8 | Tarigan và cs. (2026, IEEE IRASET) | So sánh ARIMAX, Prophet, LSTM, XGBoost, ensemble (đa biến) | Vàng ngày 1968–2024; CPI tháng 1947–2024; S&P 500 tháng 1927–2024; dầu tháng 1946–2024; lợi suất thị trường ngày 1962–2024 (FRED, Macrotrends, Auronum; Zenodo DOI 10.5281/zenodo.18150846) | **Rolling-origin expanding 4 fold**, mỗi fold dự báo 730 ngày | MAPE: LSTM 3,06%; XGBoost 3,09%; ensemble 3,05%; ARIMAX 11,76%; Prophet 12,13% | **Cao nhất** trong 10 bài (nhưng có ffill/bfill, dự báo mức giá) | **Cao** (feature importance, lag features, SHAP) |
| 9 | Vinora và cs. (2026, IEEE ICSES) | Hồi quy mức giá GLD: RF, XGBoost, Poly-Lasso | GLD, SPX, USO, SLV, EUR/USD (Kaggle) | Hold-out 80:20, không nói rõ theo thời gian | XGBoost R² 0,989; RF 0,970; Lasso 0,960 | **Thấp** | Thấp (cảnh báo biến trùng lặp) |
| 10 | Daniati và cs. (2025, IEEE BTS-I2C) | LSTM + sentiment tin tức (IndoBERT), lag t-1 / t-2 | Giá vàng Yahoo 2025-01-02 → 2025-09-30 (188 dòng) + tin CNBC Indonesia | 150 train / 38 test | MAPE 1,91% → 1,50% (t-1), 1,51% (t-2); RMSE 81,83 → 62,27 / 60,92 | Trung bình–thấp (test 38 ngày) | Cao (cách căn thời gian sentiment) |

---

## 3. Nguồn dữ liệu xuất hiện trong các bài và so với M1

| Nguồn / biến | Bài dùng | M1 hiện có? | Nhận xét |
|---|---|:-:|---|
| Giá vàng ngày: Yahoo Finance / LBMA / World Gold Council | 1, 3, 4, 5, 10 | ✅ `GC=F` (yfinance) | M1 đang có cảnh báo 14 phiên lệch GC=F so với GLD (nghi nối hợp đồng); bài 3 dùng LBMA, bài 1 dùng WGC — LBMA/WGC là nguồn giá spot, không nối hợp đồng |
| Bộ dữ liệu công khai có sẵn | 2 (GitHub), 8 (Zenodo), 9 (Kaggle) | — | Dùng để **đối chiếu chéo** chuỗi giá vàng của M1 (xem §9, mục E) |
| DXY / chỉ số USD | 4, 5 | ✅ `dxy_*`, `usd_broad_return_24h` | Bài 5: attention nhấn mạnh quan hệ DXY ↔ đảo chiều giá vàng |
| EUR/USD | 9 | ❌ | DXY đã gồm EUR trọng số lớn (kiến thức chung, ~57%) nên thêm EUR/USD ít giá trị; ưu tiên thấp |
| VIX | 5 | ✅ `vix_change_24h`, `vix_level` | |
| S&P 500 | 5, 8, 9 | ✅ `sp500_return_24h` | Bài 8: ảnh hưởng thứ cấp, phụ thuộc chế độ thị trường |
| Dow Jones | 4 | ❌ | Trùng thông tin với S&P 500, không cần |
| Dầu thô (WTI/ETF USO) | 4, 8, 9 | ✅ WTI `oil_return_24h` | Bài 8 giải thích: dầu tác động qua kỳ vọng lạm phát (M1 có thêm `breakeven_10y`, `t5yifr_change_5d`) |
| Bạc (SLV) | 9 | ✅ `silver_return_24h`, `gold_silver_ratio` | Bài 9: SLV ảnh hưởng mạnh nhất tới GLD **vì hai chuỗi gần như cùng xu hướng** (tương quan mức rất cao), không nên coi là bằng chứng nhân quả |
| Lợi suất Kho bạc Mỹ 10Y | 8 | ✅ `us10y_yield_change_24h`, `tips_real_yield`, `yield_curve_slope` | Bài 8: biến vĩ mô quan trọng nhất sau các lag giá |
| CPI / lạm phát | 4, 8 | ✅ `cpi_yoy_latest` (nay theo ngày công bố thật qua ALFRED) | Bài 8: đứng thứ hai trong nhóm vĩ mô |
| PPI, thất nghiệp, GDP | 4 | ❌ | Ứng viên P1-bổ sung (FRED: PPI, UNRATE, GDP; cần ngày công bố / vintage) |
| Khối lượng giao dịch vàng | 4 | ⚠️ Có `volume` trong raw nhưng chưa thành feature | GC=F có nhiễu khi đổi hợp đồng; GLD volume sạch hơn |
| GPR (rủi ro địa chính trị) | 3 (nhắc là feature cấu trúc ngày càng được dùng) | ✅ `geopolitical_risk_score`, `gpr_threat/act` | |
| Sentiment mạng xã hội (tweet + FinBERT) | 3 | ⚠️ GDELT + FinBERT (tin, không phải tweet) | Tweet cần API trả phí/hạn chế; M1 đã loại `social_buzz` |
| Sentiment tin tức (IndoBERT) | 10 | ⚠️ | Bài dùng tiếng Indonesia; M1 dùng tiêu đề tiếng Anh + FinBERT |
| Sự kiện chính trị (one-hot) | 5 | ✅ một phần: `is_fomc_day`, `is_cpi_day`, `is_nfp_day` | |
| Bitcoin, khối lượng hợp đồng tương lai (nêu trong tổng quan của bài 5, từ các nghiên cứu khác) | 5 (trích dẫn) | ❌ | Bằng chứng gián tiếp, chưa đọc nguồn gốc; không ưu tiên |

---

## 4. Chi tiết từng bài (chỉ những gì liên quan tới M1)

### 4.1. Vidya & Hari (2020)
- Dữ liệu duy nhất là giá vàng (WGC). Chuẩn hóa MinMax về [0, 1]. Quy trình nêu: thu thập → tiền xử lý/khử nhiễu → chia tập → mô hình LSTM.
- Nhận xét: mô tả giá vàng theo đường cong hàm mũ — chỉ đúng với **mức giá**, không áp dụng cho chuỗi return của M1. Giá trị tham khảo thấp; chỉ nhắc nguồn WGC (giá nhiều đơn vị tiền tệ).

### 4.2. Amini & Kalantari (2024)
- Chỉ dùng giá đóng cửa. Chuẩn hóa trước khi huấn luyện. Chia **70/20/10 theo thời gian**, mỗi mô hình chạy 5 lần để lấy phân phối kết quả.
- Phân tích độ nhạy: lookback tốt nhất 24 (thử 1–40); learning rate 0,0005; batch 32. Tác giả gợi ý thêm bạc, dầu, DXY và khử nhiễu wavelet.
- Cho M1: dùng như mẫu **quy trình đánh giá** (chia theo thời gian, chạy lặp, báo cáo phân phối thay vì một con số). Số RMSE trong bảng (34,87) và kết luận (37,94) không khớp nhau.

### 4.3. Wahed và cs. (2026) – TFA-Net
- Dữ liệu giá + khối lượng từ LBMA; tweet về vàng → làm sạch → FinBERT → **điểm sentiment trung bình ngày** (0–1) → ghép với dữ liệu thị trường. Có ghi rõ: "chỉ dùng thông tin có sẵn trước thời điểm dự báo để tránh lookahead".
- Kết quả: với sentiment, MAPE của LSTM 1,8→1,7%, RF 1,6→1,5%, TFA-Net 1,3→1,2%. **Bảng cho thấy mức cải thiện khoảng 0,1 điểm %, nhưng phần thảo luận viết 0,5–0,6 điểm %** — không khớp, nên coi lợi ích của sentiment là nhỏ và cần kiểm chứng lại.
- Mẫu nhỏ (485 phiên, test khoảng 15%), giai đoạn vàng tăng gần như một chiều (+92,9%).
- Cho M1: cấu trúc sentiment ngày + căn thời gian chống lookahead giống thiết kế của M1 (`assign_session_date`, lag 1 ngày).

### 4.4. Taghipour và cs. (arXiv 2025-12)
- Hai tần suất: mạng ngày dùng giá high/low/close, dầu, Dow Jones, USD index, khối lượng vàng; mạng tháng dùng vĩ mô (GDP, PPI, CPI, lạm phát, thất nghiệp); MLP trộn hai đầu ra. Dự báo cả **high, low, close**.
- Vĩ mô lấy từ website Fed, giá thị trường từ Yahoo Finance.
- **Kết quả không đáng tin:** MAE giá đóng cửa ngày 0,21 USD và lợi nhuận demo ≈ 171–173% trong 3 tháng là quá tốt so với thực tế thị trường; bài dùng k-fold trên train/val cho chuỗi thời gian. Không dùng làm chuẩn.
- Cho M1: (a) danh sách vĩ mô tháng (GDP, PPI, thất nghiệp) là ứng viên feature; (b) ý tưởng nhãn phụ **high/low** (biên độ phiên) để dự báo khoảng giá.

### 4.5. Arnold và cs. (2026)
- Dữ liệu: XAU/USD, DXY, VIX và điểm sentiment từ tiêu đề tin thời gian thực; ~3.500 quan sát 2010–2020 (Yahoo, FRED, WGC). Tiền xử lý: căn timestamp, **Z-score**, **sai phân bậc nhất** (ΔP = P_t − P_{t−1}) để xử lý không dừng, MACD/RSI, mã hóa one-hot sự kiện chính trị, nội suy bằng trung bình trượt cho dữ liệu thiếu.
- Vấn đề: nêu chia theo thời gian nhưng mô tả "stratified 80/20" và "stratified k-fold" (không hợp lệ cho chuỗi thời gian); nội suy bằng trung bình trượt có thể dùng thông tin tương lai nếu cửa sổ căn giữa.
- Kiến trúc triển khai (Streamlit + API + SHAP) gần như trùng thiết kế của đồ án này → có thể trích dẫn như công trình liên quan.

### 4.6. Saravanan và cs. (2026)
- Dữ liệu GLD 2008–2017 (2.290 ngày), dùng giá chuẩn hóa với cửa sổ trượt. Đánh giá bằng RMSE, MAE, SMAPE và **Directional Accuracy (DA)**: CNN-BiLSTM + Bayesian 78,9% so với LSTM 62,4%, BiLSTM 67,8%, CNN 59,1%, CNN-BiLSTM không tối ưu 71,5%.
- DA được tính trên mức giá chuẩn hóa so với giá trước đó, nên không so sánh được với DA của dự báo return.
- Cho M1: nên có metric DA và SMAPE trong bộ đánh giá chung (xem §9, mục D).

### 4.7. Chrisstianto và cs. (2026) — bài phù hợp nhất với feature/nhãn của M1
- **Feature cuối cùng chỉ 4 biến:** `log_return`, `ma_ratio_5_20` (MA5/MA20), `volatility_5`, `volatility_10` (độ lệch chuẩn return 5 và 10 ngày). Chọn từ nhóm return, MA5/10/20, tỷ số MA và volatility bằng phân tích tương quan, p-value; MA đơn lẻ bị loại vì tương quan cao với nhau.
- **Nhãn hướng có vùng chết:** y = 1 nếu thay đổi giá ngày kế > +0,3%, y = 0 nếu < −0,3%, **bỏ các ngày trong khoảng ±0,3%**. Số mẫu từ 3.763 xuống 2.501 (giữ 66,46%): 1.320 tăng, 1.181 giảm.
- **Kết quả thực tế (rất đáng chú ý):** Logistic Regression acc 0,583, F1 0,737 nhưng **MCC = 0 và ROC AUC = 0,5** → mô hình gần như chỉ đoán một lớp, không có năng lực dự đoán. SVM acc 0,523, MCC −0,0147, AUC 0,478. Naive Bayes thấp nhất. Hệ số mạnh nhất là `log_return`.
- Bài giải thích vì sao MCC đáng tin hơn F1/AUC khi lớp lệch. Kết luận trung thực: độ chính xác hướng chỉ từ giá rất gần ngẫu nhiên.
- Cho M1: (a) thêm `gold_volatility_5d/10d` và các tỷ số MA (đã có `gold_sma_20_50_spread`); (b) thêm cột nhãn hướng có vùng chết; (c) dùng làm bằng chứng đặt kỳ vọng thực tế cho M2.

### 4.8. Tarigan và cs. (2026) — bài giá trị nhất về phương pháp
- **Thiết kế đánh giá:** rolling-origin (expanding) 4 fold, mỗi fold dự báo 730 ngày, tham số cố định giữa các fold, độ trễ nhìn lại cho XGBoost tới **30 ngày cho cả mục tiêu và biến ngoại sinh**, cửa sổ 60 ngày cho LSTM; ensemble tìm trọng số bằng grid search 0,10–0,95 (kết quả LSTM 0,90 / XGBoost 0,10).
- **Dữ liệu và tần suất:** vàng ngày, lợi suất thị trường ngày, còn CPI, S&P 500, dầu theo **tháng** → phải căn về ngày. Tác giả thừa nhận hạn chế "làm mượt tín hiệu bằng forward/backward fill dữ liệu thiếu" — chính là điều M1 cấm (`ffill(limit=3)`, không bfill, và CPI theo ngày công bố thật).
- **Feature importance (XGBoost):** `price_lag1` 900,13; `price_lag2` 199,30; `price_lag3` 104,07; `treasury_10y` 4,29; `cpi_lag3` 2,25. S&P 500 và dầu chỉ ảnh hưởng thứ cấp, phụ thuộc chế độ. LSTM: giá vàng chi phối gần như toàn bộ attribution.
- **SHAP:** TreeExplainer cho XGBoost, Deep/KernelExplainer cho LSTM.
- **Kết quả:** LSTM, XGBoost, ensemble có MAPE 3,06 / 3,09 / 3,05%; ARIMAX 11,76% và Prophet 12,13%. Mô hình học máy vượt xa mô hình thống kê, nhưng chênh giữa LSTM, XGBoost và ensemble rất nhỏ.
- Lưu ý: dự báo **mức giá** 730 ngày nên các lag giá chiếm ưu thế là hiển nhiên; M1 dự báo return nên cần kiểm chứng riêng xem lag return có mang thông tin không (§9, mục B).
- Bộ dữ liệu của bài công bố tại Zenodo (DOI 10.5281/zenodo.18150846) — có thể dùng đối chiếu.

### 4.9. Vinora và cs. (2026)
- GLD là mục tiêu; SPX, USO, SLV, EUR/USD là biến vào. StandardScaler, hold-out 80:20. XGBoost R² 0,989, MSE 0,0010; RF R² 0,970; Lasso R² 0,960. Importance: SLV và SPX cao nhất, sau đó EUR/USD và USO.
- Đánh giá: dự báo mức giá ETF vàng bằng mức giá ETF bạc (tương quan rất cao với vàng) cho R² cao một cách giả tạo; không nói rõ chia theo thời gian. Chỉ nên dùng như danh sách biến liên thị trường phổ biến.

### 4.10. Daniati và cs. (2025)
- **Pipeline tin tức:** thu thập tin → chữ thường, bỏ dấu câu/URL/ký hiệu, bỏ stopword, tách token → gán nhãn bằng IndoBERT + K-Means cho dữ liệu chưa gán → fine-tune IndoBERT (accuracy 89,08%) → điểm = **độ tin cậy (confidence)** của nhãn → dùng làm feature.
- **Căn thời gian:** ghép theo ngày đăng tin, dùng **lag**: sentiment ngày hôm trước (t−1) hoặc hai ngày trước (t−2); tin ngày nghỉ được gộp với phiên giao dịch liền trước. LSTM time step 14 ngày.
- **Kết quả:** không sentiment MAPE 1,91%, RMSE 81,83; sentiment t−1: 1,50%, 62,27; sentiment t−2: 1,51%, 60,92. Dữ liệu chỉ 9 tháng, test 38 ngày.
- Cho M1: xác nhận cách xử lý ngày nghỉ (M1 đã đẩy cuối tuần sang thứ Hai) và gợi ý **thử lag 1–2 ngày** cho sentiment.

---

## 5. Cách xử lý dữ liệu trong các bài và so với M1

| Kỹ thuật | Bài dùng | M1 | Nhận định |
|---|---|---|---|
| Chuẩn hóa MinMax / Z-score | 1, 2, 4, 5, 9, 10 | Không chuẩn hóa trong Feature Store (để M2 quyết); GPR dùng expanding min-max | Đúng hướng: chuẩn hóa **chỉ dùng thống kê quá khứ / chỉ fit trên train** |
| Sai phân bậc nhất / return | 5, 7 | ✅ return, change | Xác nhận quyết định chốt feature dừng |
| Cửa sổ trượt / lookback | 2 (24 ngày tối ưu), 3 (30), 8 (60 và lag 30), 10 (14) | Không áp dụng (M2 chọn) | Gợi ý M2 thử lookback 14–30 ngày; M1 có thể cung cấp thêm lag return |
| Chia dữ liệu theo thời gian | 2, 3, 6, 7, 8 | ✅ | Nhưng bài 4, 5, 9 vi phạm (k-fold/stratified/random) |
| Rolling-origin / expanding window | 8 | ❌ chưa có fold sẵn | **Việc M1 nên làm** (§9, mục D) |
| Xử lý dữ liệu thiếu | 5 (nội suy trung bình trượt), 8 (ffill/bfill, thừa nhận hạn chế), 6 (bỏ dòng thiếu) | ✅ `ffill(limit=3)`, không bfill, hạn "cũ" theo từng chuỗi | M1 chặt hơn hẳn |
| Khử nhiễu / phân rã (wavelet, CEEMDAN, VMD, EMD) | 1 (khử nhiễu), 2 (gợi ý), 4 (EMD trong baseline); nhiều bài khác được trích dẫn trong 2, 5, 6, 8 | ❌ | **Cảnh báo:** nếu phân rã trên toàn bộ chuỗi rồi mới chia train/test sẽ dùng thông tin tương lai. Nếu thử thì phải làm trong từng fold; không đưa vào Feature Store |
| PCA / Box-Cox | 5 (trích dẫn nghiên cứu khác) | ❌ | Mất khả năng diễn giải, mâu thuẫn với mục tiêu Context-level XAI; không dùng |
| One-hot sự kiện | 5 | ✅ cờ FOMC/CPI/NFP | |
| Tìm tham số (grid, Bayesian, GWO, random search) | 2, 4, 5, 6, 8, 10 | — | Thuộc M2/M3 |

---

## 6. Sentiment: các bài làm thế nào và chúng ta nên làm gì

| Bài | Văn bản | Mô hình | Điểm | Căn thời gian | Hiệu quả báo cáo |
|---|---|---|---|---|---|
| 3 | Tweet về vàng | FinBERT | Trung bình ngày, 0–1 | Chỉ dùng thông tin trước thời điểm dự báo | MAPE giảm ~0,1 điểm % (bảng) |
| 5 | Tiêu đề tin tài chính "thời gian thực" | Không nêu rõ | Điểm số hóa | Không nêu rõ | Không tách riêng tác dụng sentiment |
| 10 | Tin CNBC Indonesia | IndoBERT fine-tune (acc 89,08%) | Confidence của nhãn | Lag t−1, t−2; tin ngày nghỉ gộp vào phiên trước | MAPE 1,91% → ~1,5%; RMSE 81,83 → 60,92–62,27 |
| **M1** | Tiêu đề GDELT (tiếng Anh) | FinBERT; lexicon dự phòng | `tone` ∈ [−1, 1] = P(pos) − P(neg) | Theo giờ chốt 17:00 NY, cuối tuần → thứ Hai, lag 1 ngày với GDELT Events | Chưa đo (đang nạp lịch sử) |

**Kết luận:** lợi ích của sentiment trong các bài là có nhưng nhỏ và trên mẫu ngắn. Hợp lý khi giữ feature tin tức ở chế độ tùy chọn và kiểm chứng bằng walk-forward trước khi đưa vào mô hình chính.
**Gợi ý thử:** lag sentiment 1, 2, 3 ngày và trung bình trượt 3–5 ngày (bài 10); ghi `tone_method` (FinBERT hay lexicon) để tránh lệch phân phối khi fallback.

---

## 7. Tổng hợp mức độ quan trọng của biến theo các bài

| Nhóm | Bằng chứng trong 10 bài | Feature M1 tương ứng |
|---|---|---|
| Lịch sử giá vàng (lag) | Bài 8: lag giá 1–3 chiếm gần như toàn bộ importance; LSTM cũng gán phần lớn attribution cho giá vàng | `gold_return_24h`, `gold_momentum_*`, MA/BB (đã có). **Chưa có** lag return riêng lẻ |
| Lợi suất / lãi suất | Bài 8: `treasury_10y` đứng đầu nhóm vĩ mô | `us10y_yield_change_24h`, `tips_real_yield`, `yield_curve_slope`, `us02y_change_5d`, `fed_funds_rate` |
| Lạm phát | Bài 8: CPI đứng thứ hai; bài 4 dùng CPI/PPI/lạm phát | `cpi_yoy_latest`, `breakeven_10y`, `t5yifr_change_5d` |
| USD / tỷ giá | Bài 4, 5 (và nghiên cứu khác được trích dẫn) | `dxy_*`, `usd_broad_return_24h` |
| Kim loại, cổ phiếu, dầu | Bài 8: thứ cấp; bài 9: bạc/S&P mạnh nhưng bị thổi phồng bởi cộng tuyến | `silver_return_24h`, `gold_silver_ratio`, `sp500_return_24h`, `oil_return_24h` |
| Rủi ro / biến động | Bài 5 (VIX); bài 7 (volatility 5, 10 ngày) | `vix_*`, `gold_volatility_30d`, `gvz_change_24h`, `financial_stress_index` |
| Địa chính trị / tin tức | Bài 3, 10 | `geopolitical_risk_score`, `gpr_*`, (tùy chọn) `gdelt_*`, `epu_zscore` |
| Kỹ thuật | Bài 5 (MACD, RSI), bài 7 (MA ratio, volatility) | `gold_rsi_14`, `gold_macd_diff`, `gold_dist_sma_*`, `gold_sma_20_50_spread` |

---

## 8. Cảnh báo: lỗi phương pháp thường gặp trong tài liệu (để M1 không lặp lại và để viết phần "Related work")

1. **Dự báo mức giá thay vì return:** chuỗi giá tự tương quan rất mạnh nên R² 0,95–0,99 hầu như do "giá hôm nay ≈ giá hôm qua" (bài 1, 2, 4, 9). Cần so với baseline naive (random walk) khi báo cáo.
2. **Chia dữ liệu không theo thời gian:** k-fold (bài 4), stratified (bài 5), hold-out không rõ (bài 9). Chuỗi thời gian chỉ được dùng expanding / rolling-origin.
3. **Biến gần trùng mục tiêu:** dự báo GLD bằng SLV/giá liên quan (bài 9).
4. **Fill/nội suy nhìn tương lai:** forward/backward fill (bài 8), nội suy trung bình trượt (bài 5).
5. **Mẫu quá ngắn / một chiều:** 485 phiên với vàng tăng +92,9% (bài 3), 9 tháng và test 38 ngày (bài 10).
6. **Số liệu mâu thuẫn trong cùng bài:** bài 2 (RMSE 34,87 vs 37,94), bài 3 (cải thiện 0,1 vs 0,5–0,6 điểm %), bài 7 (một số bảng tuning ghi thông số/giá trị lệch tiêu đề cột).
7. **Kết quả "quá tốt":** MAE 0,21 USD và lãi 171–173% trong 3 tháng (bài 4) — nên coi là dấu hiệu rò rỉ hoặc backtest sai.
8. **Chỉ dùng accuracy/F1 cho phân loại hướng:** bài 7 cho thấy accuracy 0,583 có MCC = 0; dùng MCC / AUC / so với lớp đa số.

---

## 9. Đề xuất cụ thể cho Module 1 (dựa trên các bài, theo thứ tự ưu tiên)

> Chưa triển khai. Đây là danh sách để bạn chọn; mỗi mục ghi rõ nguồn bằng chứng và công sức ước lượng.

### A. Ưu tiên cao, ít công sức
| # | Việc | Căn cứ | Công sức |
|:-:|---|---|:-:|
| A1 | Thêm `gold_volatility_5d` và `gold_volatility_10d` (độ lệch chuẩn return 5 và 10 phiên) | Bài 7 | ~15' |
| A2 | Thêm `gold_return_lag1..lag3` (và có thể lag 5) rồi **kiểm chứng bằng walk-forward** có thực sự mang thông tin không | Bài 8 (lag 1–3 chi phối importance; nhưng ở mức giá) | ~15' |
| A3 | Thêm nhãn phụ trong Feature Store (không phải feature): `target_direction_next_24h` có vùng chết ±0,3% (NaN khi |return| < 0,3%), và `target_abs_return_next_24h` | Bài 7, và để đánh giá bài toán biến động | ~30' |
| A4 | Ghi `tone_method` (FinBERT/lexicon) cho mỗi bài báo; thêm lag 1–3 và trung bình trượt 3–5 ngày cho `gdelt_tone_mean` (chỉ khi bật tin tức) | Bài 10, bài 3 | ~30' |

### B. Ưu tiên trung bình
| # | Việc | Căn cứ | Công sức |
|:-:|---|---|:-:|
| B1 | Thêm feature khối lượng: `gld_volume_change`/z-score khối lượng GLD (thay cho khối lượng GC=F bị nhiễu khi đổi hợp đồng) | Bài 4 dùng khối lượng vàng | ~30' |
| B2 | Thêm vĩ mô tháng từ FRED **có ngày công bố thật qua ALFRED**: PPI (`PPIACO`), thất nghiệp (`UNRATE`), GDP; tái dùng `fetch_cpi_vintage` cho nhiều series | Bài 4 | ~1–2h |
| B3 | Thêm Brent (`BZ=F`) và EUR/USD (`EURUSD=X`) làm cột tham khảo, **chỉ giữ nếu** walk-forward cho thấy bổ sung thông tin ngoài WTI và DXY | Bài 9; DXY đã chứa EUR | ~30' |

### C. Nhãn phụ khác (tùy chọn)
- `target_high_return` / `target_low_return` (biên độ phiên ngày kế) theo ý tưởng dự báo high/low của bài 4, hữu ích để vẽ dải bất định trong giao diện. Cần dữ liệu high/low của vàng (đã có trong raw).

### D. Việc nên làm sớm nhất vì mọi thành viên cùng hưởng lợi: bộ đánh giá chung
Tạo `scripts/make_folds.py` (hoặc thêm vào `features_manifest.json`) sinh sẵn các **mốc fold rolling-origin / expanding** để M2, M3 dùng cùng một cách đánh giá, theo mô hình của bài 8 nhưng thu nhỏ vì chúng ta dự báo 1 ngày chứ không phải 730 ngày:
- Ví dụ: 5–6 fold expanding, mỗi fold test ~250 phiên, có khoảng cách ≥ 1 phiên giữa train và test (target dựa trên phiên kế tiếp).
- Metric chuẩn: MAE/RMSE trên return, **Directional Accuracy**, **MCC** (bài 7), SMAPE; luôn kèm baseline: dự báo 0, AR(1), lớp đa số.
- Kiểm định ý nghĩa thống kê: Diebold–Mariano (bài 8 gợi ý là hướng tương lai).
- Công sức: ~1h; không phụ thuộc mô hình.

### E. Kiểm chứng nguồn giá vàng bằng dữ liệu công khai của bài
- So `GC=F` của M1 với chuỗi giá vàng trong bộ dữ liệu Zenodo của bài 8 (DOI 10.5281/zenodo.18150846) hoặc GitHub `amirhosseinse7/Closing-gold-price` (bài 2) trên các ngày trùng, để xác định 14 phiên lệch GLD là do nối hợp đồng hay lỗi khác. Cần kiểm tra điều khoản sử dụng và nguồn gốc từng bộ trước khi dùng. ~30'.
- Nếu muốn kéo dài lịch sử trước 2003 để huấn luyện: chỉ làm khi M2 thấy cần, vì thị trường vàng trước 2001 khác chế độ; các bài dùng 1968/1978 chủ yếu dự báo mức giá.

### F. Những việc nên **không** làm (theo các bài)
- Không phân rã/khử nhiễu (wavelet, CEEMDAN, VMD, EMD) trên toàn chuỗi trong Feature Store (rò rỉ).
- Không dùng PCA/Box-Cox làm feature chính (mất diễn giải).
- Không thêm biến gần trùng mục tiêu (mức giá bạc, mức giá GLD).
- Không dùng k-fold ngẫu nhiên hay stratified cho bất kỳ đánh giá nào.

---

## 10. Gợi ý cho M2/M3 (ngoài phạm vi M1, ghi để chuyển tiếp)
- **M2:** XGBoost/LightGBM + SHAP khớp với kết luận bài 8 (cây ngang LSTM, dễ giải thích hơn); nhiều bài dùng ensemble nhưng cải thiện nhỏ (3,05% vs 3,06%). Lookback 14–30 ngày thường được chọn (bài 2: 24; bài 3: 30; bài 10: 14).
- **M3:** bài 5 nêu hạn chế "không xử lý được sự kiện thị trường đột ngột" và bài 6 nêu **học trực tuyến (online learning)** là hướng mở → đúng chỗ cho Continual Learning/drift của đồ án; có thể trích làm động lực.
- Bài 5 và bài 10 cho thấy mẫu giá trị của việc triển khai thời gian thực (Streamlit + API + SHAP): có thể dùng làm "công trình liên quan" cho phần giao diện.

---

## 11. Tài liệu được trích dẫn trong các bài nhưng chưa đọc (đề nghị đọc thêm)
*(Chỉ dựa trên danh mục tham khảo trong 10 bài; chưa kiểm chứng nội dung.)*
- Jabeur, Mefteh-Wali, Viviani (2024), *Forecasting gold price with the XGBoost algorithm and SHAP interaction values*, Annals of Operations Research — rất sát với hướng XGBoost + SHAP của đồ án (bài 8 trích).
- Taneva-Angelova, Raychev, Ilieva (2025), *A Framework for Gold Price Prediction Combining Classical and Intelligent Methods with Financial, Economic, and Sentiment Data Fusion*, International Journal of Financial Studies 13(2):102 — kết hợp dữ liệu tài chính, kinh tế và sentiment (bài 8, 10 trích).
- Hajek & Novotny (2022), *Fuzzy rule-based prediction of gold prices using news affect*, Expert Systems with Applications (bài 10 trích).
- Sadorsky (2021), *Predicting Gold and Silver Price Direction Using Tree-Based Classifiers*, JRFM (bài 2 trích) — liên quan trực tiếp tới bài toán hướng.
- Vidal & Kristjanpoller (2020), *Gold volatility prediction using a CNN-LSTM approach* (bài 2, 8 trích) — dự báo biến động.
- Sharma (2016), *Can consumer price index predict gold price returns?* Economic Modelling (bài 4 trích) — cơ sở cho CPI.
- Fischer & Krauss (2018), *Deep learning with LSTM networks for financial market predictions*, EJOR (bài 3, 4 trích) — so sánh LSTM và Random Forest trong khung giao dịch.

---

## 12. Bước tiếp theo đề xuất
1. Chọn nhóm việc từ §9 (khuyến nghị làm **D → A → B**).
2. Mọi thay đổi code/dữ liệu phát sinh sẽ được ghi vào `module-1/docs/CHANGELOG_M1.md` và báo M2 nếu đổi cột trong Feature Store.

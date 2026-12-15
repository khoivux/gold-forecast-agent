# Kết quả thử nghiệm phụ: giá vàng INR, 8 feature (dataset `gold_inr8`)

Thử nghiệm phụ, **không thuộc protocol chính** (dataset chính là vàng USD với 21 feature của Module 1). Mục đích: kiểm tra xem kết luận về P1 / P2 / P3 có lặp lại trên một chuỗi giá vàng khác, chỉ có dữ liệu giá (OHLCV), không có biến vĩ mô hay không.

Số liệu gốc: `metrics_all_pipelines.csv`, bảng đầy đủ: `metrics_all_pipelines.md` (cùng thư mục). Dự báo, drift, trọng số từng model: `A14/<model>/seed1/`.

## 1. Dữ liệu

| Mục | Giá trị |
|---|---|
| Nguồn | `final/data/processed/Gold Price.csv`: giá vàng INR theo ngày, cột Date, Price, Open, High, Low, Volume, Chg% |
| Khoảng thời gian | 28/01/2014 → 04/12/2026, 3.323 phiên sau khi bỏ các phiên đầu thiếu cửa sổ |
| Tạo feature | `experiment/ohlcv_features.py --set 8` → `data/raw/gold_inr/features8.csv` → `datasets.py add --name gold_inr8 --sigma vol_20` |
| Nhãn | `target_return` = ln(P_{t+1}/P_t), chia cho `vol_20` khi học (như dataset chính) |
| SHA-256 dataset | `3dc97f23…c3267b` (ghi trong `run_info.json`) |

8 feature, feature tại phiên t chỉ dùng dữ liệu đến hết phiên t:

| Nhóm | Feature | Công thức |
|---|---|---|
| Giá (cùng công thức Module 1) | `ret_1` | ln(P_t / P_{t−1}) |
| | `mom_2` | ln(P_t / P_{t−2}) |
| | `mom_5` | ln(P_t / P_{t−5}) |
| | `vol_20` | độ lệch chuẩn của 20 `ret_1` gần nhất |
| OHLCV (thêm so với `gold_inr4`) | `range_1` | ln(High_t / Low_t) |
| | `gap_1` | ln(Open_t / P_{t−1}) |
| | `close_loc` | (P_t − Low_t) / (High_t − Low_t), bằng 0,5 khi High = Low |
| | `volume_ratio_5_20` | ln((TB khối lượng 5 phiên + 1) / (TB khối lượng 20 phiên + 1)) |

## 2. Thiết kế thử nghiệm

| Mục | Giá trị |
|---|---|
| Thiết kế | **A14** (như thiết kế A nhưng dời mốc cho dataset bắt đầu từ 2014) |
| P1 học trên | 28/01/2014 → 31/12/2017 rồi đóng băng |
| P2, P3 | khởi đầu giống P1, học online từ 01/01/2018 |
| Đoạn test | 01/01/2018 → 03/12/2026, **2.298 phiên**; phiên test thứ 10, 20, 30, … là đề thi, không pipeline nào học |
| Model | SGD, PA, ARF, SGBR (tham số như dataset chính, `tuned.yaml`) |
| Pipeline | P1 offline; P2 online; P3 online + continual (k = 2, m = 2, N = 50, quota 500, warmup 200, cooldown 50); P3 không replay (k = 0) là biến thể đối chiếu |
| Seed | 1 (chỉ một seed) |
| Thước đo | MAE (%) là thước đo chính; DA (%), MSE (%²), RMSE (%) |
| Mốc | Dự báo 0; trung bình lịch sử (trung bình mọi lợi suất đã biết trước phiên dự báo) |

## 3. Kết quả

Số **đậm** = tốt nhất trong 4 pipeline của model đó.

| Model | Pipeline | MAE (%) | DA (%) | MSE (%²) | RMSE (%) |
|---|---|---|---|---|---|
| SGD | P1 | 0,6692 | 49,91 | 0,9944 | 0,9972 |
|  | P2 | 0,6685 | 51,83 | 0,9934 | 0,9967 |
|  | P3 | 0,6687 | **52,88** | 0,9943 | 0,9971 |
|  | P3 không replay | **0,6684** | 52,10 | **0,9933** | **0,9967** |
| PA | P1 | 0,6726 | 51,53 | 1,0096 | 1,0048 |
|  | P2 | 0,6700 | **55,46** | 1,0077 | 1,0039 |
|  | P3 | 0,6709 | 53,54 | 1,0108 | 1,0054 |
|  | P3 không replay | **0,6696** | 55,15 | **1,0068** | **1,0034** |
| ARF | P1 | **0,6721** | 49,96 | **1,0037** | **1,0019** |
|  | P2 | 0,6770 | **52,49** | 1,0298 | 1,0148 |
|  | P3 | 0,6809 | 51,75 | 1,0357 | 1,0177 |
|  | P3 không replay | 0,6768 | 52,23 | 1,0355 | 1,0176 |
| SGBR | P1 | **0,6830** | 50,44 | **1,0306** | **1,0152** |
|  | P2 | 0,7183 | **50,83** | 1,1672 | 1,0804 |
|  | P3 | 0,7301 | 49,52 | 1,1940 | 1,0927 |
|  | P3 không replay | 0,7111 | 50,61 | 1,1539 | 1,0742 |
| Mốc | Dự báo 0 | 0,6689 | — | 0,9922 | 0,9961 |
| Mốc | Trung bình lịch sử | 0,6664 | 54,54 | 0,9898 | 0,9949 |

### Thay đổi MAE giữa các pipeline (%, âm là tốt hơn)

| Model | P2 so với P1 | P3 so với P2 | P3 không replay so với P2 | P3 so với P3 không replay |
|---|---|---|---|---|
| SGD | −0,11 | +0,03 | −0,02 | +0,05 |
| PA | −0,39 | +0,13 | −0,06 | +0,19 |
| ARF | +0,73 | +0,59 | −0,03 | +0,61 |
| SGBR | +5,17 | +1,64 | −1,00 | +2,67 |

### Drift P3 xác nhận (seed 1)

| Model | P3 | P3 không replay |
|---|---|---|
| SGD | 11/05/2020, 16/06/2025 | 11/05/2020, 16/06/2025 |
| PA | 11/05/2020, 16/06/2025, 16/04/2026 | 11/05/2020, 16/06/2025 |
| ARF | 11/05/2020, 16/06/2025 | 11/05/2020, 16/06/2025, 16/04/2026 |
| SGBR | 16/03/2020, 16/06/2025 | 11/05/2020, 16/06/2025 |

Hai mốc lặp lại ở mọi model là quý II/2020 (giai đoạn COVID-19) và giữa năm 2025. Phần lớn được báo bởi cả nhóm quan hệ (sai số) lẫn nhóm biến động (`relation+volatility`).

## 4. Nhận xét

1. **Không tổ hợp nào hơn mốc trung bình lịch sử theo MAE.** Tốt nhất là SGD, P3 không replay (0,6684), vẫn kém trung bình lịch sử 0,29%. Ba pipeline online của SGD (P2, P3, P3 không replay) chỉ nhỉnh hơn mốc dự báo 0 (0,6689) ở chữ số thứ tư; SGD P1 và mọi tổ hợp PA, ARF, SGBR đều kém cả dự báo 0. Với 8 feature chỉ lấy từ giá, lợi suất ngày của vàng INR gần như không dự báo được.
2. **Học online giúp mô hình tuyến tính, làm hại mô hình cây.** P2 giảm MAE so với P1 ở SGD (−0,11%) và PA (−0,39%), nhưng tăng ở ARF (+0,73%) và SGBR (+5,17%). Đây cũng là chiều đã thấy trên dataset chính: cây học từng mẫu dễ khớp nhiễu khi tín hiệu yếu.
3. **Replay không giúp trên dataset này.** P3 kém P2 ở cả 4 model (+0,03% đến +1,64%). Bỏ replay nhưng giữ phát hiện và phản ứng khi drift (P3 không replay) lại ngang hoặc tốt hơn P2 ở cả 4 model (−0,02% đến −1,00%). Phần làm P3 kém đi là replay mẫu cũ, không phải phản ứng khi drift.
4. **DA của PA là điểm sáng duy nhất.** PA P2 đúng chiều 55,46% và PA P3 không replay 55,15%, là hai tổ hợp duy nhất có DA cao hơn mốc trung bình lịch sử (54,54%). Tuy vậy MAE và MSE của PA vẫn kém mốc, nên đúng chiều nhiều hơn nhưng độ lớn dự báo không tốt hơn.
5. **Xếp hạng theo MAE:** SGD (4 pipeline) > PA (online) > ARF P1 > PA P1 > ARF (online) > SGBR. SGBR P3 kém nhất, MAE cao hơn trung bình lịch sử 9,55%.

## 5. So sánh với 4 feature (`gold_inr4`, cùng thiết kế A14)

| Model | Pipeline tốt nhất (MAE) với 4 feature | Pipeline tốt nhất (MAE) với 8 feature |
|---|---|---|
| SGD | P3: 0,6681 | P3 không replay: 0,6684 |
| PA | P3 không replay: 0,6696 | P3 không replay: 0,6696 |
| ARF | P1: 0,6693 | P1: 0,6721 |
| SGBR | P1: 0,6783 | P1: 0,6830 |

Thêm 4 feature OHLCV **không cải thiện MAE**: mô hình tuyến tính gần như không đổi, mô hình cây kém đi (nhiều feature hơn để khớp nhiễu). Thay đổi đáng kể duy nhất là DA của PA P2 tăng từ 53,14% lên 55,46%. Nhận xét 2 và nhận xét về P3 không replay ở mục 4 giữ nguyên với 4 feature; riêng SGD và SGBR với 4 feature, P3 nhỉnh hơn P2.

## 6. Giới hạn

- Chỉ một seed (seed 1). Khác biệt giữa các pipeline của SGD và PA ở mức phần trăm rất nhỏ (dưới 0,4%), nên chưa đủ để khẳng định pipeline nào hơn.
- Một thiết kế (A14), một đoạn test 2018–2026.
- Tham số model và tham số continual lấy nguyên từ dataset chính (`tuned.yaml`), không tinh chỉnh lại cho vàng INR.
- Dataset chỉ có giá vàng INR, không có biến vĩ mô, nên kết quả không so trực tiếp với dataset chính.

## 7. Chạy lại

Từ `module-3/`:

```
python -m final.experiment.ohlcv_features "final/data/processed/Gold Price.csv" --set 8 --out final/data/raw/gold_inr/features8.csv
python -m final.experiment.datasets add final/data/raw/gold_inr/features8.csv --name gold_inr8 --sigma vol_20
python -m final.experiment.run --data gold_inr8 --design A14
python -m final.experiment.tables --data gold_inr8 --designs A14
```

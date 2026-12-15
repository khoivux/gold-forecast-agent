# Kết quả: 4 thước đo × 4 model × 4 pipeline × 1 thiết kế — dataset gold_inr8

> Sinh bởi `python -m final.experiment.tables --data gold_inr8 --designs A14` (chạy từ `module-3/`). Số liệu đầy đủ: `metrics_all_pipelines.csv`.

- **Dataset gold_inr8** (8 feature): ret_1, mom_2, mom_5, vol_20, range_1, gap_1, close_loc, volume_ratio_5_20.
- **Pipeline.** P1 (offline, đóng băng), P2 (online), P3 (online + continual) là thử nghiệm chính theo protocol. **P3 không replay** (k = 0, giữ phát hiện và phản ứng khi drift) là biến thể đối chiếu, làm sau khi đã có kết quả.
- **Thước đo.** **MAE (%), thước đo chính**; DA = tỉ lệ đúng chiều (%, bỏ phiên y = 0); MSE (%²); RMSE (%). Số **đậm** = tốt nhất trong 4 pipeline của model đó (MAE, MSE, RMSE: thấp nhất; DA: cao nhất).
- **Seed.** Mọi bảng dùng seed 1 (kết quả chính).
- **Mốc ngây thơ.** Dự báo 0; trung bình lịch sử = trung bình mọi lợi suất đã biết trước phiên dự báo (từ 28/01/2014).
- **MAE giữa các thiết kế không so trực tiếp được:** mỗi thiết kế chấm trên một đoạn thời gian có độ biến động khác nhau (xem dòng "Dự báo 0"). So các pipeline và model **trong cùng một thiết kế**.

| Thiết kế | Đoạn test | Số phiên | P1 học trên | P2, P3 và biến thể |
|---|---|---|---|---|
| A14 | 01/01/2018 → 03/12/2026 | 2.298 | 2014–2017 | học online từ 2018, chấm từ đầu đoạn test |

## Xếp hạng gộp 16 tổ hợp model × pipeline (seed 1)

Xếp hạng 16 tổ hợp **trong từng thiết kế** (hạng 1 = MAE thấp nhất; với 4 thước đo: MAE, MSE, RMSE thấp nhất, DA cao nhất), rồi lấy trung bình qua 1 thiết kế. "So với trung bình lịch sử" = trung bình qua 1 thiết kế của (MAE của tổ hợp ÷ MAE của trung bình lịch sử cùng thiết kế − 1); âm là tốt hơn. Phải xếp hạng trong từng thiết kế vì MAE giữa các thiết kế không cộng trực tiếp được.

| Hạng | Model | Pipeline | Hạng TB theo MAE | Hạng TB theo 4 thước đo | So với trung bình lịch sử (MAE) | Số thiết kế hơn trung bình lịch sử | Ghi chú |
|---|---|---|---|---|---|---|---|
| 1 | SGD | P3 không replay | 1,0 | 2,5 | +0,29% | 0/1 |  |
| 2 | SGD | P2 | 2,0 | 3,5 | +0,31% | 0/1 |  |
| 3 | SGD | P3 | 3,0 | 3,2 | +0,34% | 0/1 |  |
| 4 | SGD | P1 | 4,0 | 6,8 | +0,42% | 0/1 |  |
| 5 | PA | P3 không replay | 5,0 | 4,8 | +0,48% | 0/1 |  |
| 6 | PA | P2 | 6,0 | 5,2 | +0,54% | 0/1 |  |
| 7 | PA | P3 | 7,0 | 7,0 | +0,67% | 0/1 |  |
| 8 | ARF | P1 | 8,0 | 8,0 | +0,85% | 0/1 |  |
| 9 | PA | P1 | 9,0 | 8,8 | +0,93% | 0/1 |  |
| 10 | ARF | P3 không replay | 10,0 | 10,0 | +1,55% | 0/1 |  |
| 11 | ARF | P2 | 11,0 | 9,0 | +1,58% | 0/1 |  |
| 12 | ARF | P3 | 12,0 | 11,8 | +2,17% | 0/1 |  |
| 13 | SGBR | P1 | 13,0 | 12,0 | +2,48% | 0/1 |  |
| 14 | SGBR | P3 không replay | 14,0 | 13,5 | +6,70% | 0/1 |  |
| 15 | SGBR | P2 | 15,0 | 14,0 | +7,78% | 0/1 |  |
| 16 | SGBR | P3 | 16,0 | 16,0 | +9,55% | 0/1 |  |

## Tổng quan MAE (%), seed 1

| Model | Pipeline | A14 |
|---|---|---|
| SGD | P1 | 0,6692 |
|  | P2 | 0,6685 |
|  | P3 | 0,6687 |
|  | P3 không replay | **0,6684** |
| PA | P1 | 0,6726 |
|  | P2 | 0,6700 |
|  | P3 | 0,6709 |
|  | P3 không replay | **0,6696** |
| ARF | P1 | **0,6721** |
|  | P2 | 0,6770 |
|  | P3 | 0,6809 |
|  | P3 không replay | 0,6768 |
| SGBR | P1 | **0,6830** |
|  | P2 | 0,7183 |
|  | P3 | 0,7301 |
|  | P3 không replay | 0,7111 |
| Mốc | Dự báo 0 | 0,6689 |
| Mốc | Trung bình lịch sử | 0,6664 |

## Thiết kế A14 — test 01/01/2018 → 03/12/2026, 2.298 phiên, seed 1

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

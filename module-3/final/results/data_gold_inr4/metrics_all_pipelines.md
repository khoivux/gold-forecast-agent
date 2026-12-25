# Kết quả: 4 thước đo × 4 model × 4 pipeline × 1 thiết kế — dataset gold_inr4

> Sinh bởi `python -m final.experiment.tables --data gold_inr4 --designs A14` (chạy từ `module-3/`). Số liệu đầy đủ: `metrics_all_pipelines.csv`.

- **Dataset gold_inr4** (4 feature): ret_1, mom_2, mom_5, vol_20.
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
| 1 | SGD | P3 | 1,0 | 3,0 | +0,25% | 0/1 |  |
| 2 | SGD | P3 không replay | 2,0 | 1,8 | +0,27% | 0/1 |  |
| 3 | SGD | P2 | 3,0 | 3,2 | +0,29% | 0/1 |  |
| 4 | SGD | P1 | 4,0 | 7,0 | +0,42% | 0/1 |  |
| 5 | ARF | P1 | 5,0 | 6,1 | +0,43% | 0/1 |  |
| 6 | PA | P3 không replay | 6,0 | 6,0 | +0,47% | 0/1 |  |
| 7 | PA | P2 | 7,0 | 5,5 | +0,51% | 0/1 |  |
| 8 | PA | P3 | 8,0 | 7,5 | +0,61% | 0/1 |  |
| 9 | PA | P1 | 9,0 | 8,2 | +0,71% | 0/1 |  |
| 10 | ARF | P3 không replay | 10,0 | 11,0 | +1,73% | 0/1 |  |
| 11 | ARF | P2 | 11,0 | 10,0 | +1,74% | 0/1 |  |
| 12 | SGBR | P1 | 12,0 | 10,8 | +1,79% | 0/1 |  |
| 13 | ARF | P3 | 13,0 | 11,6 | +2,17% | 0/1 |  |
| 14 | SGBR | P3 | 14,0 | 14,0 | +8,92% | 0/1 |  |
| 15 | SGBR | P3 không replay | 15,0 | 15,0 | +9,33% | 0/1 |  |
| 16 | SGBR | P2 | 16,0 | 15,2 | +9,64% | 0/1 |  |

## Tổng quan MAE (%), seed 1

| Model | Pipeline | A14 |
|---|---|---|
| SGD | P1 | 0,6692 |
|  | P2 | 0,6684 |
|  | P3 | **0,6681** |
|  | P3 không replay | 0,6682 |
| PA | P1 | 0,6712 |
|  | P2 | 0,6698 |
|  | P3 | 0,6705 |
|  | P3 không replay | **0,6696** |
| ARF | P1 | **0,6693** |
|  | P2 | 0,6780 |
|  | P3 | 0,6809 |
|  | P3 không replay | 0,6780 |
| SGBR | P1 | **0,6783** |
|  | P2 | 0,7307 |
|  | P3 | 0,7259 |
|  | P3 không replay | 0,7286 |
| Mốc | Dự báo 0 | 0,6689 |
| Mốc | Trung bình lịch sử | 0,6664 |

## Thiết kế A14 — test 01/01/2018 → 03/12/2026, 2.298 phiên, seed 1

| Model | Pipeline | MAE (%) | DA (%) | MSE (%²) | RMSE (%) |
|---|---|---|---|---|---|
| SGD | P1 | 0,6692 | 48,52 | 0,9933 | 0,9966 |
|  | P2 | 0,6684 | 52,27 | 0,9926 | 0,9963 |
|  | P3 | **0,6681** | 52,53 | 0,9930 | 0,9965 |
|  | P3 không replay | 0,6682 | **52,62** | **0,9926** | **0,9963** |
| PA | P1 | 0,6712 | 50,48 | **1,0005** | **1,0002** |
|  | P2 | 0,6698 | **53,14** | 1,0050 | 1,0025 |
|  | P3 | 0,6705 | 52,58 | 1,0109 | 1,0054 |
|  | P3 không replay | **0,6696** | 52,97 | 1,0059 | 1,0029 |
| ARF | P1 | **0,6693** | 51,57 | **1,0004** | **1,0002** |
|  | P2 | 0,6780 | **52,05** | 1,0324 | 1,0161 |
|  | P3 | 0,6809 | 51,57 | 1,0389 | 1,0192 |
|  | P3 không replay | 0,6780 | 52,01 | 1,0402 | 1,0199 |
| SGBR | P1 | **0,6783** | **51,31** | **1,0160** | **1,0080** |
|  | P2 | 0,7307 | 49,61 | 1,1772 | 1,0850 |
|  | P3 | 0,7259 | 50,04 | 1,1490 | 1,0719 |
|  | P3 không replay | 0,7286 | 50,26 | 1,1913 | 1,0915 |
| Mốc | Dự báo 0 | 0,6689 | — | 0,9922 | 0,9961 |
| Mốc | Trung bình lịch sử | 0,6664 | 54,54 | 0,9898 | 0,9949 |

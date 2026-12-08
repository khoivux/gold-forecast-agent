# Kết quả: 4 thước đo × 4 model × 4 pipeline × 2 thiết kế

> Sinh bởi `python -m final.experiment.tables` (chạy từ `module-3/`). Số liệu đầy đủ: `metrics_all_pipelines.csv`.

- **Pipeline.** P1 (offline, đóng băng), P2 (online), P3 (online + continual) là thử nghiệm chính theo protocol. **P3 không replay** (k = 0, giữ phát hiện và phản ứng khi drift) là biến thể đối chiếu, làm sau khi đã có kết quả (nhật ký mục 9–11).
- **Thước đo.** **MAE (%), thước đo chính**; DA = tỉ lệ đúng chiều (%, bỏ phiên y = 0); MSE (%²); RMSE (%). Số **đậm** = tốt nhất trong 4 pipeline của model đó (MAE, MSE, RMSE: thấp nhất; DA: cao nhất).
- **Seed.** Mọi bảng dùng seed 1 (kết quả chính).
- **Mốc ngây thơ.** Dự báo 0; trung bình lịch sử = trung bình mọi lợi suất đã biết trước phiên dự báo (từ 18/02/2003).
- **MAE giữa các thiết kế không so trực tiếp được:** mỗi thiết kế chấm trên một đoạn thời gian có độ biến động khác nhau (xem dòng "Dự báo 0"). So các pipeline và model **trong cùng một thiết kế**.

| Thiết kế | Đoạn test | Số phiên | P1 học trên | P2, P3 và biến thể |
|---|---|---|---|---|
| A | 02/01/2009 → 05/11/2026 | 4.487 | 2003–2008 | học online từ 2009, chấm từ đầu đoạn test |
| B | 02/01/2024 → 05/11/2026 | 716 | 2003–2023 | học online từ 2009, không chấm đến hết 2023 |

## Kết luận

- **Mô hình tốt nhất: SGD.** SGD có MAE thấp nhất ở 2/2 thiết kế và chiếm 4 hạng đầu bảng xếp hạng gộp; SGBR chiếm 4 hạng cuối. Chọn model quan trọng hơn chọn pipeline nhiều: trong cùng thiết kế, các pipeline của SGD chênh nhau tối đa 0,21% MAE, còn MAE tốt nhất của SGBR cao hơn của SGD 3,8–6,1%.
- **Tổ hợp tốt nhất: SGD + P2 (online thuần).** Trong ba pipeline chốt trước theo protocol, SGD + P2 có hạng trung bình theo 4 thước đo tốt nhất (2,8; P1: 3,0) và hơn trung bình lịch sử ở 1/2 thiết kế (P1: 1/2); theo riêng MAE thì SGD + P1 nhỉnh hơn một chút (hạng 2,0 so với 3,5). 
- **Không tổ hợp nào hơn rõ rệt cách dự báo ngây thơ:** SGD + P2 hơn trung bình lịch sử trung bình 0,14% MAE và thua ở thiết kế A.
- **Demo dùng SGD + P3** (chốt 12/11/2026): đề tài là online + continual learning nên demo cần đủ lớp continual (phát hiện drift, replay, phản ứng khi drift). SGD + P3 không phải tổ hợp tốt nhất; tổ hợp tốt nhất vẫn là SGD + P2. Khi trình diễn, báo động drift của P3 nên ghi đúng là đợt biến động tăng (nhật ký mục 7.2).

## Xếp hạng gộp 16 tổ hợp model × pipeline (seed 1)

Xếp hạng 16 tổ hợp **trong từng thiết kế** (hạng 1 = MAE thấp nhất; với 4 thước đo: MAE, MSE, RMSE thấp nhất, DA cao nhất), rồi lấy trung bình qua 2 thiết kế. "So với trung bình lịch sử" = trung bình qua 2 thiết kế của (MAE của tổ hợp ÷ MAE của trung bình lịch sử cùng thiết kế − 1); âm là tốt hơn. Phải xếp hạng trong từng thiết kế vì MAE giữa các thiết kế không cộng trực tiếp được.

| Hạng | Model | Pipeline | Hạng TB theo MAE | Hạng TB theo 4 thước đo | So với trung bình lịch sử (MAE) | Số thiết kế hơn trung bình lịch sử | Ghi chú |
|---|---|---|---|---|---|---|---|
| 1 | SGD | P1 | 2,0 | 3,0 | -0,17% | 1/2 |  |
| 2 | SGD | P3 không replay | 2,5 | 1,8 | -0,15% | 1/2 |  |
| 3 | SGD | P2 | 3,5 | 2,8 | -0,14% | 1/2 | **Tốt nhất (chốt)** |
| 4 | SGD | P3 | 5,0 | 3,8 | -0,02% | 1/2 | Dùng cho demo |
| 5 | PA | P3 không replay | 5,5 | 6,6 | +0,33% | 1/2 |  |
| 6 | PA | P2 | 5,5 | 7,7 | +0,33% | 1/2 |  |
| 7 | ARF | P2 | 7,5 | 6,7 | +0,38% | 1/2 |  |
| 8 | ARF | P3 không replay | 7,5 | 7,9 | +0,53% | 0/2 |  |
| 9 | ARF | P1 | 9,0 | 9,6 | +0,69% | 0/2 |  |
| 10 | PA | P1 | 9,5 | 8,9 | +0,70% | 1/2 |  |
| 11 | PA | P3 | 10,0 | 9,8 | +0,69% | 0/2 |  |
| 12 | ARF | P3 | 10,5 | 10,1 | +0,79% | 0/2 |  |
| 13 | SGBR | P3 không replay | 13,5 | 14,1 | +5,01% | 0/2 |  |
| 14 | SGBR | P3 | 14,5 | 14,2 | +5,07% | 0/2 |  |
| 15 | SGBR | P2 | 14,5 | 15,0 | +5,53% | 0/2 |  |
| 16 | SGBR | P1 | 15,5 | 14,0 | +5,76% | 0/2 |  |

## Tổng quan MAE (%), seed 1

| Model | Pipeline | A | B |
|---|---|---|---|
| SGD | P1 | 0,7767 | **0,9922** |
|  | P2 | 0,7761 | 0,9937 |
|  | P3 | 0,7775 | 0,9943 |
|  | P3 không replay | **0,7760** | 0,9935 |
| PA | P1 | 0,7870 | 0,9964 |
|  | P2 | 0,7841 | **0,9927** |
|  | P3 | 0,7859 | 0,9975 |
|  | P3 không replay | **0,7837** | 0,9933 |
| ARF | P1 | 0,7816 | 1,0032 |
|  | P2 | 0,7818 | **0,9966** |
|  | P3 | 0,7842 | 1,0017 |
|  | P3 không replay | **0,7811** | 1,0006 |
| SGBR | P1 | 0,8261 | 1,0472 |
|  | P2 | 0,8246 | 1,0443 |
|  | P3 | 0,8287 | **1,0300** |
|  | P3 không replay | **0,8230** | 1,0361 |
| Mốc | Dự báo 0 | 0,7772 | 1,0007 |
| Mốc | Trung bình lịch sử | 0,7758 | 0,9969 |

## Thiết kế A — test 02/01/2009 → 05/11/2026, 4.487 phiên, seed 1

| Model | Pipeline | MAE (%) | DA (%) | MSE (%²) | RMSE (%) |
|---|---|---|---|---|---|
| SGD | P1 | 0,7767 | 52,38 | 1,2336 | 1,1107 |
|  | P2 | 0,7761 | 52,96 | 1,2333 | 1,1105 |
|  | P3 | 0,7775 | 52,83 | 1,2360 | 1,1118 |
|  | P3 không replay | **0,7760** | **53,03** | **1,2328** | **1,1103** |
| PA | P1 | 0,7870 | 52,16 | 1,2619 | 1,1233 |
|  | P2 | 0,7841 | 51,89 | 1,2562 | 1,1208 |
|  | P3 | 0,7859 | **52,23** | 1,2583 | 1,1217 |
|  | P3 không replay | **0,7837** | 51,98 | **1,2535** | **1,1196** |
| ARF | P1 | 0,7816 | 51,85 | **1,2405** | **1,1138** |
|  | P2 | 0,7818 | **52,56** | 1,2471 | 1,1167 |
|  | P3 | 0,7842 | 51,71 | 1,2532 | 1,1195 |
|  | P3 không replay | **0,7811** | 51,82 | 1,2484 | 1,1173 |
| SGBR | P1 | 0,8261 | **51,22** | **1,3569** | **1,1649** |
|  | P2 | 0,8246 | 50,15 | 1,3777 | 1,1737 |
|  | P3 | 0,8287 | 50,30 | 1,3884 | 1,1783 |
|  | P3 không replay | **0,8230** | 50,39 | 1,3598 | 1,1661 |
| Mốc | Dự báo 0 | 0,7772 | — | 1,2321 | 1,1100 |
| Mốc | Trung bình lịch sử | 0,7758 | 52,92 | 1,2316 | 1,1098 |

## Thiết kế B — test 02/01/2024 → 05/11/2026, 716 phiên, seed 1

| Model | Pipeline | MAE (%) | DA (%) | MSE (%²) | RMSE (%) |
|---|---|---|---|---|---|
| SGD | P1 | **0,9922** | 54,76 | **1,9594** | **1,3998** |
|  | P2 | 0,9937 | 55,46 | 1,9661 | 1,4022 |
|  | P3 | 0,9943 | **56,44** | 1,9693 | 1,4033 |
|  | P3 không replay | 0,9935 | 55,88 | 1,9647 | 1,4017 |
| PA | P1 | 0,9964 | 53,08 | **1,9698** | **1,4035** |
|  | P2 | **0,9927** | 55,32 | 1,9826 | 1,4080 |
|  | P3 | 0,9975 | 53,78 | 1,9971 | 1,4132 |
|  | P3 không replay | 0,9933 | **55,46** | 1,9778 | 1,4064 |
| ARF | P1 | 1,0032 | 50,70 | 2,0083 | 1,4172 |
|  | P2 | **0,9966** | 53,78 | **1,9798** | **1,4071** |
|  | P3 | 1,0017 | 52,80 | 1,9939 | 1,4120 |
|  | P3 không replay | 1,0006 | **55,32** | 1,9866 | 1,4095 |
| SGBR | P1 | 1,0472 | 48,04 | **2,0699** | **1,4387** |
|  | P2 | 1,0443 | 52,66 | 2,2010 | 1,4836 |
|  | P3 | **1,0300** | **53,64** | 2,0812 | 1,4426 |
|  | P3 không replay | 1,0361 | 52,24 | 2,1470 | 1,4653 |
| Mốc | Dự báo 0 | 1,0007 | — | 1,9757 | 1,4056 |
| Mốc | Trung bình lịch sử | 0,9969 | 55,74 | 1,9703 | 1,4037 |

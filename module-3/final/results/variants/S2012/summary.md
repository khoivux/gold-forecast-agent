# Đối chiếu: các biến thể của P3 — thiết kế S2012

> Bổ sung sau kết quả, **chỉ để đối chiếu**: không thuộc protocol, không đổi kết luận chính. Sinh bởi `python -m final.experiment.variants --design S2012 --summary`.

Ngoài chỗ khác ghi dưới đây, mọi thứ giữ nguyên như P3 chính (model, siêu tham số, k / m / N, seed):

- **P3-D8**: drift báo đúng phiên học đầu tiên của mỗi chế độ D8, thay cho bộ phát hiện; bỏ khởi động và giai đoạn nghỉ để đủ 7 lần. Đây là P3 "biết trước": chặn trên cho phần phát hiện drift. Mốc: 02/01/2013, 04/01/2016, 02/01/2019, 02/03/2020, 01/05/2020, 03/01/2022, 02/01/2024.
- **P3 không replay**: k = 0, bỏ ôn mẫu cũ; giữ bộ phát hiện drift và phản ứng khi drift (đặt lại Polyak, học mẫu mới m lần trong N phiên).

Mọi con số là trung bình qua 1 seed.

## 1. Bốn thước đo

DA %, MSE %², MAE %, RMSE %. Dự báo 0 để làm mốc (không tính DA).

| Model | Pipeline | DA | MSE | MAE | RMSE |
|---|---|---|---|---|---|
| SGD | P1 | 51,98 | 1,1734 | 0,7514 | 1,0833 |
| SGD | P2 | 52,24 | 1,1712 | 0,7503 | 1,0822 |
| SGD | P3 | 52,50 | 1,1757 | 0,7514 | 1,0843 |
| SGD | P3-D8 | 52,09 | 1,1735 | 0,7507 | 1,0833 |
| SGD | P3 không replay | 52,27 | 1,1708 | 0,7503 | 1,0820 |
| SGD | Dự báo 0 | — | 1,1702 | 0,7508 | 1,0817 |
| PA | P1 | 51,43 | 1,2021 | 0,7616 | 1,0964 |
| PA | P2 | 52,21 | 1,1844 | 0,7550 | 1,0883 |
| PA | P3 | 51,63 | 1,1899 | 0,7565 | 1,0908 |
| PA | P3-D8 | 51,66 | 1,1879 | 0,7570 | 1,0899 |
| PA | P3 không replay | 52,29 | 1,1837 | 0,7551 | 1,0880 |
| PA | Dự báo 0 | — | 1,1702 | 0,7508 | 1,0817 |
| ARF | P1 | 51,11 | 1,1700 | 0,7516 | 1,0817 |
| ARF | P2 | 51,37 | 1,1809 | 0,7536 | 1,0867 |
| ARF | P3 | 50,53 | 1,1910 | 0,7586 | 1,0913 |
| ARF | P3-D8 | 49,03 | 1,1908 | 0,7590 | 1,0912 |
| ARF | P3 không replay | 50,85 | 1,1863 | 0,7563 | 1,0892 |
| ARF | Dự báo 0 | — | 1,1702 | 0,7508 | 1,0817 |
| SGBR | P1 | 49,35 | 1,3761 | 0,8281 | 1,1731 |
| SGBR | P2 | 51,75 | 1,2975 | 0,7929 | 1,1391 |
| SGBR | P3 | 50,68 | 1,2591 | 0,7904 | 1,1221 |
| SGBR | P3-D8 | 50,39 | 1,2954 | 0,7998 | 1,1382 |
| SGBR | P3 không replay | 50,39 | 1,2911 | 0,7892 | 1,1362 |
| SGBR | Dự báo 0 | — | 1,1702 | 0,7508 | 1,0817 |

## 2. Mỗi biến thể so với P3, P2, P1

Gộp 1 seed: sai số mỗi phiên lấy trung bình qua seed. Âm = biến thể tốt hơn.

| Model | Cặp | ΔMAE % | ΔMSE % | ΔRMSE % | ΔDA (điểm %) | Số seed biến thể có MAE thấp hơn |
|---|---|---|---|---|---|---|
| SGD | P3-D8 vs P3 | -0,09 | -0,19 | -0,09 | -0,40 | 1/1 |
| SGD | P3-D8 vs P2 | 0,05 | 0,19 | 0,10 | -0,14 | 0/1 |
| SGD | P3-D8 vs P1 | -0,09 | 0,00 | 0,00 | 0,12 | 1/1 |
| PA | P3-D8 vs P3 | 0,07 | -0,17 | -0,08 | 0,03 | 0/1 |
| PA | P3-D8 vs P2 | 0,26 | 0,30 | 0,15 | -0,55 | 0/1 |
| PA | P3-D8 vs P1 | -0,60 | -1,18 | -0,59 | 0,23 | 1/1 |
| ARF | P3-D8 vs P3 | 0,06 | -0,02 | -0,01 | -1,50 | 0/1 |
| ARF | P3-D8 vs P2 | 0,72 | 0,84 | 0,42 | -2,34 | 0/1 |
| ARF | P3-D8 vs P1 | 0,99 | 1,78 | 0,89 | -2,08 | 0/1 |
| SGBR | P3-D8 vs P3 | 1,19 | 2,89 | 1,43 | -0,29 | 0/1 |
| SGBR | P3-D8 vs P2 | 0,87 | -0,16 | -0,08 | -1,36 | 0/1 |
| SGBR | P3-D8 vs P1 | -3,42 | -5,86 | -2,98 | 1,04 | 1/1 |
| SGD | P3 không replay vs P3 | -0,14 | -0,41 | -0,21 | -0,23 | 1/1 |
| SGD | P3 không replay vs P2 | -0,01 | -0,04 | -0,02 | 0,03 | 1/1 |
| SGD | P3 không replay vs P1 | -0,15 | -0,22 | -0,11 | 0,29 | 1/1 |
| PA | P3 không replay vs P3 | -0,17 | -0,52 | -0,26 | 0,66 | 1/1 |
| PA | P3 không replay vs P2 | 0,02 | -0,05 | -0,03 | 0,09 | 0/1 |
| PA | P3 không replay vs P1 | -0,85 | -1,53 | -0,77 | 0,87 | 1/1 |
| ARF | P3 không replay vs P3 | -0,30 | -0,39 | -0,20 | 0,32 | 1/1 |
| ARF | P3 không replay vs P2 | 0,36 | 0,46 | 0,23 | -0,52 | 0/1 |
| ARF | P3 không replay vs P1 | 0,63 | 1,40 | 0,70 | -0,26 | 0/1 |
| SGBR | P3 không replay vs P3 | -0,15 | 2,54 | 1,26 | -0,29 | 1/1 |
| SGBR | P3 không replay vs P2 | -0,46 | -0,50 | -0,25 | -1,36 | 1/1 |
| SGBR | P3 không replay vs P1 | -4,69 | -6,18 | -3,14 | 1,04 | 1/1 |

## 3. Drift và chi phí

| Model | Pipeline | Số lần drift | Số lời gọi train | Số seed có mốc drift trùng hệt P3 |
|---|---|---|---|---|
| SGD | P3 | 3,0 | 13.611 | — |
| SGD | P3-D8 | 7,0 | 13.804 | 0/1 |
| SGD | P3 không replay | 3,0 | 4.637 | 1/1 |
| PA | P3 | 3,0 | 13.611 | — |
| PA | P3-D8 | 7,0 | 13.804 | 0/1 |
| PA | P3 không replay | 3,0 | 4.637 | 1/1 |
| ARF | P3 | 3,0 | 13.611 | — |
| ARF | P3-D8 | 7,0 | 13.804 | 0/1 |
| ARF | P3 không replay | 3,0 | 4.637 | 1/1 |
| SGBR | P3 | 3,0 | 13.611 | — |
| SGBR | P3-D8 | 7,0 | 13.804 | 0/1 |
| SGBR | P3 không replay | 3,0 | 4.637 | 1/1 |

## 4. 60 phiên ngay sau mỗi lần đổi chế độ D8, và phần còn lại

MAE %; trong ngoặc: chênh so với P2.

| Model | Phần | Số phiên | P2 | P3 | P3-D8 | P3 không replay |
|---|---|---|---|---|---|---|
| SGD | sau mốc | 343 | 0,8360 | 0,8358 (-0,02%) | 0,8374 (0,16%) | 0,8360 (-0,01%) |
| SGD | còn lại | 3138 | 0,7410 | 0,7421 (0,16%) | 0,7412 (0,03%) | 0,7409 (-0,01%) |
| PA | sau mốc | 343 | 0,8484 | 0,8514 (0,35%) | 0,8495 (0,13%) | 0,8484 (-0,01%) |
| PA | còn lại | 3138 | 0,7448 | 0,7461 (0,17%) | 0,7469 (0,28%) | 0,7450 (0,02%) |
| ARF | sau mốc | 343 | 0,8361 | 0,8604 (2,90%) | 0,8513 (1,82%) | 0,8432 (0,86%) |
| ARF | còn lại | 3138 | 0,7446 | 0,7475 (0,39%) | 0,7490 (0,59%) | 0,7468 (0,30%) |
| SGBR | sau mốc | 343 | 0,8964 | 0,8738 (-2,51%) | 0,9089 (1,40%) | 0,8778 (-2,07%) |
| SGBR | còn lại | 3138 | 0,7816 | 0,7813 (-0,04%) | 0,7879 (0,80%) | 0,7796 (-0,26%) |

# Đối chiếu: các biến thể của P3 — thiết kế S2020

> Bổ sung sau kết quả, **chỉ để đối chiếu**: không thuộc protocol, không đổi kết luận chính. Sinh bởi `python -m final.experiment.variants --design S2020 --summary`.

Ngoài chỗ khác ghi dưới đây, mọi thứ giữ nguyên như P3 chính (model, siêu tham số, k / m / N, seed):

- **P3-D8**: drift báo đúng phiên học đầu tiên của mỗi chế độ D8, thay cho bộ phát hiện; bỏ khởi động và giai đoạn nghỉ để đủ 7 lần. Đây là P3 "biết trước": chặn trên cho phần phát hiện drift. Mốc: 04/01/2021, 03/01/2022, 02/01/2024.
- **P3 không replay**: k = 0, bỏ ôn mẫu cũ; giữ bộ phát hiện drift và phản ứng khi drift (đặt lại Polyak, học mẫu mới m lần trong N phiên).

Mọi con số là trung bình qua 1 seed.

## 1. Bốn thước đo

DA %, MSE %², MAE %, RMSE %. Dự báo 0 để làm mốc (không tính DA).

| Model | Pipeline | DA | MSE | MAE | RMSE |
|---|---|---|---|---|---|
| SGD | P1 | 54,20 | 1,3903 | 0,8275 | 1,1791 |
| SGD | P2 | 54,96 | 1,3942 | 0,8292 | 1,1808 |
| SGD | P3 | 55,23 | 1,3988 | 0,8303 | 1,1827 |
| SGD | P3-D8 | 53,04 | 1,4061 | 0,8337 | 1,1858 |
| SGD | P3 không replay | 55,16 | 1,3936 | 0,8291 | 1,1805 |
| SGD | Dự báo 0 | — | 1,4008 | 0,8345 | 1,1835 |
| PA | P1 | 53,38 | 1,3957 | 0,8290 | 1,1814 |
| PA | P2 | 54,14 | 1,4058 | 0,8303 | 1,1857 |
| PA | P3 | 54,14 | 1,4145 | 0,8324 | 1,1893 |
| PA | P3-D8 | 53,38 | 1,4348 | 0,8387 | 1,1978 |
| PA | P3 không replay | 53,79 | 1,4042 | 0,8310 | 1,1850 |
| PA | Dự báo 0 | — | 1,4008 | 0,8345 | 1,1835 |
| ARF | P1 | 52,56 | 1,4041 | 0,8342 | 1,1849 |
| ARF | P2 | 53,52 | 1,4055 | 0,8341 | 1,1855 |
| ARF | P3 | 51,95 | 1,4102 | 0,8361 | 1,1875 |
| ARF | P3-D8 | 51,74 | 1,4246 | 0,8368 | 1,1936 |
| ARF | P3 không replay | 52,97 | 1,4103 | 0,8356 | 1,1875 |
| ARF | Dự báo 0 | — | 1,4008 | 0,8345 | 1,1835 |
| SGBR | P1 | 52,77 | 1,6561 | 0,9276 | 1,2869 |
| SGBR | P2 | 50,44 | 1,5502 | 0,8785 | 1,2451 |
| SGBR | P3 | 52,22 | 1,4909 | 0,8729 | 1,2210 |
| SGBR | P3-D8 | 50,24 | 1,5570 | 0,8845 | 1,2478 |
| SGBR | P3 không replay | 50,10 | 1,5221 | 0,8725 | 1,2337 |
| SGBR | Dự báo 0 | — | 1,4008 | 0,8345 | 1,1835 |

## 2. Mỗi biến thể so với P3, P2, P1

Gộp 1 seed: sai số mỗi phiên lấy trung bình qua seed. Âm = biến thể tốt hơn.

| Model | Cặp | ΔMAE % | ΔMSE % | ΔRMSE % | ΔDA (điểm %) | Số seed biến thể có MAE thấp hơn |
|---|---|---|---|---|---|---|
| SGD | P3-D8 vs P3 | 0,41 | 0,52 | 0,26 | -2,19 | 0/1 |
| SGD | P3-D8 vs P2 | 0,54 | 0,85 | 0,43 | -1,91 | 0/1 |
| SGD | P3-D8 vs P1 | 0,75 | 1,14 | 0,57 | -1,16 | 0/1 |
| PA | P3-D8 vs P3 | 0,76 | 1,44 | 0,72 | -0,75 | 0/1 |
| PA | P3-D8 vs P2 | 1,01 | 2,06 | 1,02 | -0,75 | 0/1 |
| PA | P3-D8 vs P1 | 1,17 | 2,80 | 1,39 | 0,00 | 0/1 |
| ARF | P3-D8 vs P3 | 0,08 | 1,02 | 0,51 | -0,21 | 0/1 |
| ARF | P3-D8 vs P2 | 0,32 | 1,36 | 0,68 | -1,78 | 0/1 |
| ARF | P3-D8 vs P1 | 0,31 | 1,46 | 0,73 | -0,82 | 0/1 |
| SGBR | P3-D8 vs P3 | 1,32 | 4,43 | 2,19 | -1,98 | 0/1 |
| SGBR | P3-D8 vs P2 | 0,67 | 0,43 | 0,22 | -0,21 | 0/1 |
| SGBR | P3-D8 vs P1 | -4,65 | -5,98 | -3,04 | -2,53 | 1/1 |
| SGD | P3 không replay vs P3 | -0,15 | -0,37 | -0,19 | -0,07 | 1/1 |
| SGD | P3 không replay vs P2 | -0,02 | -0,04 | -0,02 | 0,21 | 1/1 |
| SGD | P3 không replay vs P1 | 0,20 | 0,24 | 0,12 | 0,96 | 0/1 |
| PA | P3 không replay vs P3 | -0,17 | -0,73 | -0,36 | -0,34 | 1/1 |
| PA | P3 không replay vs P2 | 0,08 | -0,12 | -0,06 | -0,34 | 0/1 |
| PA | P3 không replay vs P1 | 0,24 | 0,61 | 0,31 | 0,41 | 0/1 |
| ARF | P3 không replay vs P3 | -0,06 | 0,01 | 0,00 | 1,03 | 1/1 |
| ARF | P3 không replay vs P2 | 0,18 | 0,34 | 0,17 | -0,55 | 0/1 |
| ARF | P3 không replay vs P1 | 0,17 | 0,44 | 0,22 | 0,41 | 0/1 |
| SGBR | P3 không replay vs P3 | -0,05 | 2,09 | 1,04 | -2,12 | 1/1 |
| SGBR | P3 không replay vs P2 | -0,69 | -1,82 | -0,91 | -0,34 | 1/1 |
| SGBR | P3 không replay vs P1 | -5,94 | -8,09 | -4,13 | -2,67 | 1/1 |

## 3. Drift và chi phí

| Model | Pipeline | Số lần drift | Số lời gọi train | Số seed có mốc drift trùng hệt P3 |
|---|---|---|---|---|
| SGD | P3 | 3,0 | 13.611 | — |
| SGD | P3-D8 | 3,0 | 13.611 | 0/1 |
| SGD | P3 không replay | 3,0 | 4.637 | 1/1 |
| PA | P3 | 3,0 | 13.611 | — |
| PA | P3-D8 | 3,0 | 13.611 | 0/1 |
| PA | P3 không replay | 3,0 | 4.637 | 1/1 |
| ARF | P3 | 3,0 | 13.611 | — |
| ARF | P3-D8 | 3,0 | 13.611 | 0/1 |
| ARF | P3 không replay | 3,0 | 4.637 | 1/1 |
| SGBR | P3 | 3,0 | 13.611 | — |
| SGBR | P3-D8 | 3,0 | 13.611 | 0/1 |
| SGBR | P3 không replay | 3,0 | 4.637 | 1/1 |

## 4. 60 phiên ngay sau mỗi lần đổi chế độ D8, và phần còn lại

MAE %; trong ngoặc: chênh so với P2.

| Model | Phần | Số phiên | P2 | P3 | P3-D8 | P3 không replay |
|---|---|---|---|---|---|---|
| SGD | sau mốc | 120 | 0,7207 | 0,7219 (0,16%) | 0,7251 (0,60%) | 0,7207 (0,00%) |
| SGD | còn lại | 1349 | 0,8389 | 0,8400 (0,13%) | 0,8434 (0,54%) | 0,8387 (-0,02%) |
| PA | sau mốc | 120 | 0,7259 | 0,7278 (0,27%) | 0,7198 (-0,84%) | 0,7269 (0,15%) |
| PA | còn lại | 1349 | 0,8396 | 0,8417 (0,25%) | 0,8493 (1,16%) | 0,8402 (0,07%) |
| ARF | sau mốc | 120 | 0,7338 | 0,7333 (-0,08%) | 0,7225 (-1,55%) | 0,7336 (-0,03%) |
| ARF | còn lại | 1349 | 0,8430 | 0,8453 (0,26%) | 0,8470 (0,47%) | 0,8447 (0,20%) |
| SGBR | sau mốc | 120 | 0,7703 | 0,7536 (-2,16%) | 0,7316 (-5,03%) | 0,7486 (-2,82%) |
| SGBR | còn lại | 1349 | 0,8882 | 0,8835 (-0,52%) | 0,8981 (1,11%) | 0,8835 (-0,52%) |

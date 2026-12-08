# Đối chiếu: các biến thể của P3 — thiết kế B

> Bổ sung sau kết quả, **chỉ để đối chiếu**: không thuộc protocol, không đổi kết luận chính. Sinh bởi `python -m final.experiment.variants --design B --summary`.

Ngoài chỗ khác ghi dưới đây, mọi thứ giữ nguyên như P3 chính (model, siêu tham số, k / m / N, seed):

- **P3-D8**: drift báo đúng phiên học đầu tiên của mỗi chế độ D8, thay cho bộ phát hiện; bỏ khởi động và giai đoạn nghỉ để đủ 7 lần. Đây là P3 "biết trước": chặn trên cho phần phát hiện drift. Mốc: 02/01/2024.
- **P3 không replay**: k = 0, bỏ ôn mẫu cũ; giữ bộ phát hiện drift và phản ứng khi drift (đặt lại Polyak, học mẫu mới m lần trong N phiên).

Mọi con số là trung bình qua 1 seed.

## 1. Bốn thước đo

DA %, MSE %², MAE %, RMSE %. Dự báo 0 để làm mốc (không tính DA).

| Model | Pipeline | DA | MSE | MAE | RMSE |
|---|---|---|---|---|---|
| SGD | P1 | 54,76 | 1,9594 | 0,9922 | 1,3998 |
| SGD | P2 | 55,46 | 1,9661 | 0,9937 | 1,4022 |
| SGD | P3 | 56,44 | 1,9693 | 0,9943 | 1,4033 |
| SGD | P3-D8 | 51,12 | 1,9925 | 1,0001 | 1,4116 |
| SGD | P3 không replay | 55,88 | 1,9647 | 0,9935 | 1,4017 |
| SGD | Dự báo 0 | — | 1,9757 | 1,0007 | 1,4056 |
| PA | P1 | 53,08 | 1,9698 | 0,9964 | 1,4035 |
| PA | P2 | 55,32 | 1,9826 | 0,9927 | 1,4080 |
| PA | P3 | 53,78 | 1,9971 | 0,9975 | 1,4132 |
| PA | P3-D8 | 54,62 | 2,0358 | 1,0078 | 1,4268 |
| PA | P3 không replay | 55,46 | 1,9778 | 0,9933 | 1,4064 |
| PA | Dự báo 0 | — | 1,9757 | 1,0007 | 1,4056 |
| ARF | P1 | 50,70 | 2,0083 | 1,0032 | 1,4172 |
| ARF | P2 | 53,78 | 1,9798 | 0,9966 | 1,4071 |
| ARF | P3 | 52,80 | 1,9939 | 1,0017 | 1,4120 |
| ARF | P3-D8 | 50,28 | 2,0282 | 1,0059 | 1,4242 |
| ARF | P3 không replay | 55,32 | 1,9866 | 1,0006 | 1,4095 |
| ARF | Dự báo 0 | — | 1,9757 | 1,0007 | 1,4056 |
| SGBR | P1 | 48,04 | 2,0699 | 1,0472 | 1,4387 |
| SGBR | P2 | 52,66 | 2,2010 | 1,0443 | 1,4836 |
| SGBR | P3 | 53,64 | 2,0812 | 1,0300 | 1,4426 |
| SGBR | P3-D8 | 47,76 | 2,2641 | 1,0725 | 1,5047 |
| SGBR | P3 không replay | 52,24 | 2,1470 | 1,0361 | 1,4653 |
| SGBR | Dự báo 0 | — | 1,9757 | 1,0007 | 1,4056 |

## 2. Mỗi biến thể so với P3, P2, P1

Gộp 1 seed: sai số mỗi phiên lấy trung bình qua seed. Âm = biến thể tốt hơn.

| Model | Cặp | ΔMAE % | ΔMSE % | ΔRMSE % | ΔDA (điểm %) | Số seed biến thể có MAE thấp hơn |
|---|---|---|---|---|---|---|
| SGD | P3-D8 vs P3 | 0,59 | 1,18 | 0,59 | -5,32 | 0/1 |
| SGD | P3-D8 vs P2 | 0,65 | 1,34 | 0,67 | -4,34 | 0/1 |
| SGD | P3-D8 vs P1 | 0,80 | 1,69 | 0,84 | -3,64 | 0/1 |
| PA | P3-D8 vs P3 | 1,03 | 1,93 | 0,96 | 0,84 | 0/1 |
| PA | P3-D8 vs P2 | 1,52 | 2,68 | 1,33 | -0,70 | 0/1 |
| PA | P3-D8 vs P1 | 1,14 | 3,35 | 1,66 | 1,54 | 0/1 |
| ARF | P3-D8 vs P3 | 0,42 | 1,72 | 0,86 | -2,52 | 0/1 |
| ARF | P3-D8 vs P2 | 0,93 | 2,44 | 1,21 | -3,50 | 0/1 |
| ARF | P3-D8 vs P1 | 0,27 | 0,99 | 0,49 | -0,42 | 0/1 |
| SGBR | P3-D8 vs P3 | 4,13 | 8,79 | 4,30 | -5,88 | 0/1 |
| SGBR | P3-D8 vs P2 | 2,69 | 2,86 | 1,42 | -4,90 | 0/1 |
| SGBR | P3-D8 vs P1 | 2,42 | 9,38 | 4,58 | -0,28 | 0/1 |
| SGD | P3 không replay vs P3 | -0,08 | -0,24 | -0,12 | -0,56 | 1/1 |
| SGD | P3 không replay vs P2 | -0,02 | -0,07 | -0,04 | 0,42 | 1/1 |
| SGD | P3 không replay vs P1 | 0,13 | 0,27 | 0,13 | 1,12 | 0/1 |
| PA | P3 không replay vs P3 | -0,43 | -0,97 | -0,48 | 1,68 | 1/1 |
| PA | P3 không replay vs P2 | 0,05 | -0,24 | -0,12 | 0,14 | 0/1 |
| PA | P3 không replay vs P1 | -0,32 | 0,41 | 0,21 | 2,38 | 1/1 |
| ARF | P3 không replay vs P3 | -0,11 | -0,37 | -0,18 | 2,52 | 1/1 |
| ARF | P3 không replay vs P2 | 0,40 | 0,34 | 0,17 | 1,54 | 0/1 |
| ARF | P3 không replay vs P1 | -0,25 | -1,08 | -0,54 | 4,62 | 1/1 |
| SGBR | P3 không replay vs P3 | 0,60 | 3,16 | 1,57 | -1,40 | 0/1 |
| SGBR | P3 không replay vs P2 | -0,79 | -2,45 | -1,23 | -0,42 | 1/1 |
| SGBR | P3 không replay vs P1 | -1,06 | 3,72 | 1,85 | 4,20 | 1/1 |

## 3. Drift và chi phí

| Model | Pipeline | Số lần drift | Số lời gọi train | Số seed có mốc drift trùng hệt P3 |
|---|---|---|---|---|
| SGD | P3 | 3,0 | 13.611 | — |
| SGD | P3-D8 | 1,0 | 13.511 | 0/1 |
| SGD | P3 không replay | 3,0 | 4.637 | 1/1 |
| PA | P3 | 3,0 | 13.611 | — |
| PA | P3-D8 | 1,0 | 13.511 | 0/1 |
| PA | P3 không replay | 3,0 | 4.637 | 1/1 |
| ARF | P3 | 3,0 | 13.611 | — |
| ARF | P3-D8 | 1,0 | 13.511 | 0/1 |
| ARF | P3 không replay | 3,0 | 4.637 | 1/1 |
| SGBR | P3 | 3,0 | 13.611 | — |
| SGBR | P3-D8 | 1,0 | 13.511 | 0/1 |
| SGBR | P3 không replay | 3,0 | 4.637 | 1/1 |

## 4. 60 phiên ngay sau mỗi lần đổi chế độ D8, và phần còn lại

MAE %; trong ngoặc: chênh so với P2.

| Model | Phần | Số phiên | P2 | P3 | P3-D8 | P3 không replay |
|---|---|---|---|---|---|---|
| SGD | còn lại | 716 | 0,9937 | 0,9943 (0,06%) | 1,0001 (0,65%) | 0,9935 (-0,02%) |
| PA | còn lại | 716 | 0,9927 | 0,9975 (0,48%) | 1,0078 (1,52%) | 0,9933 (0,05%) |
| ARF | còn lại | 716 | 0,9966 | 1,0017 (0,51%) | 1,0059 (0,93%) | 1,0006 (0,40%) |
| SGBR | còn lại | 716 | 1,0443 | 1,0300 (-1,38%) | 1,0725 (2,69%) | 1,0361 (-0,79%) |

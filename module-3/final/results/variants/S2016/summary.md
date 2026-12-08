# Đối chiếu: các biến thể của P3 — thiết kế S2016

> Bổ sung sau kết quả, **chỉ để đối chiếu**: không thuộc protocol, không đổi kết luận chính. Sinh bởi `python -m final.experiment.variants --design S2016 --summary`.

Ngoài chỗ khác ghi dưới đây, mọi thứ giữ nguyên như P3 chính (model, siêu tham số, k / m / N, seed):

- **P3-D8**: drift báo đúng phiên học đầu tiên của mỗi chế độ D8, thay cho bộ phát hiện; bỏ khởi động và giai đoạn nghỉ để đủ 7 lần. Đây là P3 "biết trước": chặn trên cho phần phát hiện drift. Mốc: 03/01/2017, 02/01/2019, 02/03/2020, 01/05/2020, 03/01/2022, 02/01/2024.
- **P3 không replay**: k = 0, bỏ ôn mẫu cũ; giữ bộ phát hiện drift và phản ứng khi drift (đặt lại Polyak, học mẫu mới m lần trong N phiên).

Mọi con số là trung bình qua 1 seed.

## 1. Bốn thước đo

DA %, MSE %², MAE %, RMSE %. Dự báo 0 để làm mốc (không tính DA).

| Model | Pipeline | DA | MSE | MAE | RMSE |
|---|---|---|---|---|---|
| SGD | P1 | 54,51 | 1,1639 | 0,7437 | 1,0789 |
| SGD | P2 | 54,47 | 1,1638 | 0,7436 | 1,0788 |
| SGD | P3 | 54,96 | 1,1673 | 0,7438 | 1,0804 |
| SGD | P3-D8 | 54,10 | 1,1686 | 0,7438 | 1,0810 |
| SGD | P3 không replay | 54,63 | 1,1632 | 0,7435 | 1,0785 |
| SGD | Dự báo 0 | — | 1,1664 | 0,7474 | 1,0800 |
| PA | P1 | 53,13 | 1,1825 | 0,7497 | 1,0874 |
| PA | P2 | 53,57 | 1,1754 | 0,7475 | 1,0841 |
| PA | P3 | 53,45 | 1,1809 | 0,7474 | 1,0867 |
| PA | P3-D8 | 52,88 | 1,1837 | 0,7490 | 1,0880 |
| PA | P3 không replay | 53,01 | 1,1735 | 0,7475 | 1,0833 |
| PA | Dự báo 0 | — | 1,1664 | 0,7474 | 1,0800 |
| ARF | P1 | 50,37 | 1,1754 | 0,7540 | 1,0842 |
| ARF | P2 | 52,52 | 1,1731 | 0,7480 | 1,0831 |
| ARF | P3 | 51,46 | 1,1806 | 0,7531 | 1,0865 |
| ARF | P3-D8 | 50,49 | 1,1889 | 0,7526 | 1,0904 |
| ARF | P3 không replay | 52,23 | 1,1786 | 0,7512 | 1,0856 |
| ARF | Dự báo 0 | — | 1,1664 | 0,7474 | 1,0800 |
| SGBR | P1 | 48,58 | 1,3902 | 0,8548 | 1,1791 |
| SGBR | P2 | 50,97 | 1,2546 | 0,7820 | 1,1201 |
| SGBR | P3 | 51,67 | 1,2275 | 0,7807 | 1,1079 |
| SGBR | P3-D8 | 51,62 | 1,2687 | 0,7850 | 1,1264 |
| SGBR | P3 không replay | 50,53 | 1,2633 | 0,7823 | 1,1240 |
| SGBR | Dự báo 0 | — | 1,1664 | 0,7474 | 1,0800 |

## 2. Mỗi biến thể so với P3, P2, P1

Gộp 1 seed: sai số mỗi phiên lấy trung bình qua seed. Âm = biến thể tốt hơn.

| Model | Cặp | ΔMAE % | ΔMSE % | ΔRMSE % | ΔDA (điểm %) | Số seed biến thể có MAE thấp hơn |
|---|---|---|---|---|---|---|
| SGD | P3-D8 vs P3 | 0,00 | 0,11 | 0,05 | -0,85 | 0/1 |
| SGD | P3-D8 vs P2 | 0,02 | 0,41 | 0,21 | -0,37 | 0/1 |
| SGD | P3-D8 vs P1 | 0,02 | 0,40 | 0,20 | -0,41 | 0/1 |
| PA | P3-D8 vs P3 | 0,21 | 0,24 | 0,12 | -0,57 | 0/1 |
| PA | P3-D8 vs P2 | 0,20 | 0,71 | 0,35 | -0,69 | 0/1 |
| PA | P3-D8 vs P1 | -0,09 | 0,11 | 0,05 | -0,24 | 1/1 |
| ARF | P3-D8 vs P3 | -0,07 | 0,71 | 0,35 | -0,97 | 1/1 |
| ARF | P3-D8 vs P2 | 0,62 | 1,35 | 0,67 | -2,03 | 0/1 |
| ARF | P3-D8 vs P1 | -0,18 | 1,15 | 0,57 | 0,12 | 1/1 |
| SGBR | P3-D8 vs P3 | 0,54 | 3,35 | 1,66 | -0,04 | 0/1 |
| SGBR | P3-D8 vs P2 | 0,38 | 1,12 | 0,56 | 0,65 | 0/1 |
| SGBR | P3-D8 vs P1 | -8,16 | -8,74 | -4,47 | 3,05 | 1/1 |
| SGD | P3 không replay vs P3 | -0,03 | -0,36 | -0,18 | -0,32 | 1/1 |
| SGD | P3 không replay vs P2 | -0,01 | -0,05 | -0,03 | 0,16 | 1/1 |
| SGD | P3 không replay vs P1 | -0,02 | -0,06 | -0,03 | 0,12 | 1/1 |
| PA | P3 không replay vs P3 | 0,02 | -0,62 | -0,31 | -0,45 | 0/1 |
| PA | P3 không replay vs P2 | 0,01 | -0,16 | -0,08 | -0,57 | 0/1 |
| PA | P3 không replay vs P1 | -0,28 | -0,76 | -0,38 | -0,12 | 1/1 |
| ARF | P3 không replay vs P3 | -0,26 | -0,17 | -0,08 | 0,77 | 1/1 |
| ARF | P3 không replay vs P2 | 0,42 | 0,47 | 0,24 | -0,28 | 0/1 |
| ARF | P3 không replay vs P1 | -0,37 | 0,27 | 0,14 | 1,87 | 1/1 |
| SGBR | P3 không replay vs P3 | 0,20 | 2,91 | 1,45 | -1,14 | 0/1 |
| SGBR | P3 không replay vs P2 | 0,04 | 0,70 | 0,35 | -0,45 | 0/1 |
| SGBR | P3 không replay vs P1 | -8,47 | -9,13 | -4,67 | 1,95 | 1/1 |

## 3. Drift và chi phí

| Model | Pipeline | Số lần drift | Số lời gọi train | Số seed có mốc drift trùng hệt P3 |
|---|---|---|---|---|
| SGD | P3 | 3,0 | 13.611 | — |
| SGD | P3-D8 | 6,0 | 13.754 | 0/1 |
| SGD | P3 không replay | 3,0 | 4.637 | 1/1 |
| PA | P3 | 3,0 | 13.611 | — |
| PA | P3-D8 | 6,0 | 13.754 | 0/1 |
| PA | P3 không replay | 3,0 | 4.637 | 1/1 |
| ARF | P3 | 3,0 | 13.611 | — |
| ARF | P3-D8 | 6,0 | 13.754 | 0/1 |
| ARF | P3 không replay | 3,0 | 4.637 | 1/1 |
| SGBR | P3 | 3,0 | 13.611 | — |
| SGBR | P3-D8 | 6,0 | 13.754 | 0/1 |
| SGBR | P3 không replay | 3,0 | 4.637 | 1/1 |

## 4. 60 phiên ngay sau mỗi lần đổi chế độ D8, và phần còn lại

MAE %; trong ngoặc: chênh so với P2.

| Model | Phần | Số phiên | P2 | P3 | P3-D8 | P3 không replay |
|---|---|---|---|---|---|---|
| SGD | sau mốc | 283 | 0,8157 | 0,8152 (-0,06%) | 0,8153 (-0,05%) | 0,8156 (-0,01%) |
| SGD | còn lại | 2192 | 0,7343 | 0,7346 (0,04%) | 0,7346 (0,04%) | 0,7342 (-0,01%) |
| PA | sau mốc | 283 | 0,8307 | 0,8311 (0,06%) | 0,8298 (-0,10%) | 0,8312 (0,06%) |
| PA | còn lại | 2192 | 0,7368 | 0,7366 (-0,03%) | 0,7385 (0,24%) | 0,7367 (-0,00%) |
| ARF | sau mốc | 283 | 0,8145 | 0,8351 (2,52%) | 0,8256 (1,36%) | 0,8240 (1,16%) |
| ARF | còn lại | 2192 | 0,7394 | 0,7426 (0,43%) | 0,7432 (0,51%) | 0,7417 (0,32%) |
| SGBR | sau mốc | 283 | 0,8485 | 0,8565 (0,94%) | 0,8503 (0,21%) | 0,8448 (-0,43%) |
| SGBR | còn lại | 2192 | 0,7734 | 0,7710 (-0,32%) | 0,7765 (0,40%) | 0,7743 (0,11%) |

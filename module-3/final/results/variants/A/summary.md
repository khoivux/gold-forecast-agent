# Đối chiếu: các biến thể của P3 — thiết kế A

> Bổ sung sau kết quả, **chỉ để đối chiếu**: không thuộc protocol, không đổi kết luận chính. Sinh bởi `python -m final.experiment.variants --design A --summary`.

Ngoài chỗ khác ghi dưới đây, mọi thứ giữ nguyên như P3 chính (model, siêu tham số, k / m / N, seed):

- **P3-D8**: drift báo đúng phiên học đầu tiên của mỗi chế độ D8, thay cho bộ phát hiện; bỏ khởi động và giai đoạn nghỉ để đủ 7 lần. Đây là P3 "biết trước": chặn trên cho phần phát hiện drift. Mốc: 01/09/2011, 04/01/2016, 02/01/2019, 02/03/2020, 01/05/2020, 03/01/2022, 02/01/2024.
- **P3 không replay**: k = 0, bỏ ôn mẫu cũ; giữ bộ phát hiện drift và phản ứng khi drift (đặt lại Polyak, học mẫu mới m lần trong N phiên).

Mọi con số là trung bình qua 5 seed.

## 1. Bốn thước đo

DA %, MSE %², MAE %, RMSE %. Dự báo 0 để làm mốc (không tính DA).

| Model | Pipeline | DA | MSE | MAE | RMSE |
|---|---|---|---|---|---|
| SGD | P1 | 52,38 | 1,2336 | 0,7767 | 1,1107 |
| SGD | P2 | 52,96 | 1,2333 | 0,7761 | 1,1105 |
| SGD | P3 | 52,98 | 1,2349 | 0,7767 | 1,1113 |
| SGD | P3-D8 | 52,83 | 1,2343 | 0,7766 | 1,1110 |
| SGD | P3 không replay | 53,03 | 1,2328 | 0,7760 | 1,1103 |
| SGD | Dự báo 0 | — | 1,2321 | 0,7772 | 1,1100 |
| PA | P1 | 52,16 | 1,2619 | 0,7870 | 1,1233 |
| PA | P2 | 51,89 | 1,2562 | 0,7841 | 1,1208 |
| PA | P3 | 52,03 | 1,2638 | 0,7881 | 1,1242 |
| PA | P3-D8 | 51,59 | 1,2607 | 0,7876 | 1,1228 |
| PA | P3 không replay | 51,98 | 1,2535 | 0,7837 | 1,1196 |
| PA | Dự báo 0 | — | 1,2321 | 0,7772 | 1,1100 |
| ARF | P1 | 51,39 | 1,2386 | 0,7807 | 1,1129 |
| ARF | P2 | 51,91 | 1,2509 | 0,7819 | 1,1184 |
| ARF | P3 | 51,19 | 1,2534 | 0,7846 | 1,1195 |
| ARF | P3-D8 | 50,54 | 1,2551 | 0,7854 | 1,1203 |
| ARF | P3 không replay | 51,55 | 1,2521 | 0,7818 | 1,1190 |
| ARF | Dự báo 0 | — | 1,2321 | 0,7772 | 1,1100 |
| SGBR | P1 | 50,64 | 1,3629 | 0,8285 | 1,1674 |
| SGBR | P2 | 50,83 | 1,3726 | 0,8206 | 1,1716 |
| SGBR | P3 | 50,47 | 1,3761 | 0,8281 | 1,1730 |
| SGBR | P3-D8 | 50,02 | 1,3890 | 0,8313 | 1,1785 |
| SGBR | P3 không replay | 50,24 | 1,3769 | 0,8261 | 1,1734 |
| SGBR | Dự báo 0 | — | 1,2321 | 0,7772 | 1,1100 |

## 2. Mỗi biến thể so với P3, P2, P1

Gộp 5 seed: sai số mỗi phiên lấy trung bình qua seed. Âm = biến thể tốt hơn.

| Model | Cặp | ΔMAE % | ΔMSE % | ΔRMSE % | ΔDA (điểm %) | Số seed biến thể có MAE thấp hơn |
|---|---|---|---|---|---|---|
| SGD | P3-D8 vs P3 | -0,01 | -0,05 | -0,02 | -0,15 | 3/5 |
| SGD | P3-D8 vs P2 | 0,06 | 0,08 | 0,04 | -0,13 | 0/5 |
| SGD | P3-D8 vs P1 | -0,01 | 0,06 | 0,03 | 0,45 | 3/5 |
| PA | P3-D8 vs P3 | -0,06 | -0,25 | -0,12 | -0,45 | 3/5 |
| PA | P3-D8 vs P2 | 0,44 | 0,36 | 0,18 | -0,30 | 0/5 |
| PA | P3-D8 vs P1 | 0,08 | -0,09 | -0,05 | -0,57 | 1/5 |
| ARF | P3-D8 vs P3 | 0,10 | 0,13 | 0,07 | -0,64 | 1/5 |
| ARF | P3-D8 vs P2 | 0,44 | 0,33 | 0,17 | -1,37 | 0/5 |
| ARF | P3-D8 vs P1 | 0,60 | 1,33 | 0,66 | -0,85 | 0/5 |
| SGBR | P3-D8 vs P3 | 0,38 | 0,94 | 0,47 | -0,46 | 2/5 |
| SGBR | P3-D8 vs P2 | 1,30 | 1,20 | 0,60 | -0,81 | 0/5 |
| SGBR | P3-D8 vs P1 | 0,34 | 1,92 | 0,95 | -0,63 | 2/5 |
| SGD | P3 không replay vs P3 | -0,09 | -0,17 | -0,08 | 0,05 | 5/5 |
| SGD | P3 không replay vs P2 | -0,01 | -0,04 | -0,02 | 0,07 | 5/5 |
| SGD | P3 không replay vs P1 | -0,09 | -0,06 | -0,03 | 0,65 | 5/5 |
| PA | P3 không replay vs P3 | -0,56 | -0,82 | -0,41 | -0,05 | 5/5 |
| PA | P3 không replay vs P2 | -0,06 | -0,21 | -0,11 | 0,09 | 5/5 |
| PA | P3 không replay vs P1 | -0,42 | -0,66 | -0,33 | -0,18 | 5/5 |
| ARF | P3 không replay vs P3 | -0,37 | -0,10 | -0,05 | 0,36 | 4/5 |
| ARF | P3 không replay vs P2 | -0,02 | 0,09 | 0,05 | -0,36 | 3/5 |
| ARF | P3 không replay vs P1 | 0,13 | 1,09 | 0,54 | 0,16 | 2/5 |
| SGBR | P3 không replay vs P3 | -0,24 | 0,06 | 0,03 | -0,23 | 4/5 |
| SGBR | P3 không replay vs P2 | 0,68 | 0,31 | 0,16 | -0,59 | 1/5 |
| SGBR | P3 không replay vs P1 | -0,28 | 1,03 | 0,51 | -0,40 | 3/5 |

## 3. Drift và chi phí

| Model | Pipeline | Số lần drift | Số lời gọi train | Số seed có mốc drift trùng hệt P3 |
|---|---|---|---|---|
| SGD | P3 | 3,4 | 12.287 | — |
| SGD | P3-D8 | 7,0 | 12.456 | 0/5 |
| SGD | P3 không replay | 3,0 | 4.189 | 3/5 |
| PA | P3 | 3,4 | 12.287 | — |
| PA | P3-D8 | 7,0 | 12.456 | 0/5 |
| PA | P3 không replay | 3,0 | 4.189 | 3/5 |
| ARF | P3 | 3,0 | 12.267 | — |
| ARF | P3-D8 | 7,0 | 12.456 | 0/5 |
| ARF | P3 không replay | 3,2 | 4.199 | 4/5 |
| SGBR | P3 | 3,4 | 12.287 | — |
| SGBR | P3-D8 | 7,0 | 12.456 | 0/5 |
| SGBR | P3 không replay | 3,8 | 4.229 | 1/5 |

## 4. 60 phiên ngay sau mỗi lần đổi chế độ D8, và phần còn lại

MAE %; trong ngoặc: chênh so với P2.

| Model | Phần | Số phiên | P2 | P3 | P3-D8 | P3 không replay |
|---|---|---|---|---|---|---|
| SGD | sau mốc | 403 | 0,9283 | 0,9281 (-0,02%) | 0,9296 (0,15%) | 0,9280 (-0,02%) |
| SGD | còn lại | 4084 | 0,7611 | 0,7618 (0,09%) | 0,7615 (0,05%) | 0,7610 (-0,01%) |
| PA | sau mốc | 403 | 0,9472 | 0,9537 (0,69%) | 0,9549 (0,82%) | 0,9466 (-0,06%) |
| PA | còn lại | 4084 | 0,7681 | 0,7717 (0,48%) | 0,7711 (0,39%) | 0,7676 (-0,06%) |
| ARF | sau mốc | 403 | 0,9372 | 0,9416 (0,46%) | 0,9426 (0,57%) | 0,9396 (0,26%) |
| ARF | còn lại | 4084 | 0,7666 | 0,7692 (0,33%) | 0,7699 (0,43%) | 0,7662 (-0,05%) |
| SGBR | sau mốc | 403 | 0,9683 | 0,9826 (1,48%) | 1,0034 (3,63%) | 0,9885 (2,09%) |
| SGBR | còn lại | 4084 | 0,8060 | 0,8129 (0,85%) | 0,8143 (1,03%) | 0,8101 (0,51%) |

## 5. Quên (D5)

MAE trên đề thi của 7 chế độ đầu tăng bao nhiêu % từ lúc hết chế độ đó đến cuối đoạn test (trung bình qua chế độ và seed). Phép đo kém nhạy (vòng thẩm định 11/11/2026: mức nhỏ nhất phân biệt được 0,5–18% tuỳ model), nên chênh nhỏ không có nghĩa.

| Model | P2 | P3 | P3-D8 | P3 không replay |
|---|---|---|---|---|
| SGD | -0,07 | -0,26 | -0,28 | -0,10 |
| PA | -0,31 | -0,76 | -0,29 | -0,80 |
| ARF | 0,42 | 0,10 | 1,52 | 0,66 |
| SGBR | 2,72 | 0,85 | 1,44 | 1,01 |

# Đối chiếu: các biến thể của P3 — thiết kế A

> Bổ sung sau kết quả, **chỉ để đối chiếu**: không thuộc protocol, không đổi kết luận chính. Sinh bởi `python -m final.experiment.variants --design A --summary`.

Ngoài chỗ khác ghi dưới đây, mọi thứ giữ nguyên như P3 chính (model, siêu tham số, k / m / N, seed):

- **P3 không replay**: k = 0, bỏ ôn mẫu cũ; giữ bộ phát hiện drift và phản ứng khi drift (đặt lại Polyak, học mẫu mới m lần trong N phiên).

Mọi con số là trung bình qua 1 seed.

## 1. Bốn thước đo

DA %, MSE %², MAE %, RMSE %. Dự báo 0 để làm mốc (không tính DA).

| Model | Pipeline | DA | MSE | MAE | RMSE |
|---|---|---|---|---|---|
| SGD | P1 | 52,38 | 1,2336 | 0,7767 | 1,1107 |
| SGD | P2 | 52,96 | 1,2333 | 0,7761 | 1,1105 |
| SGD | P3 | 52,83 | 1,2360 | 0,7775 | 1,1118 |
| SGD | P3 không replay | 53,03 | 1,2328 | 0,7760 | 1,1103 |
| SGD | Dự báo 0 | — | 1,2321 | 0,7772 | 1,1100 |
| PA | P1 | 52,16 | 1,2619 | 0,7870 | 1,1233 |
| PA | P2 | 51,89 | 1,2562 | 0,7841 | 1,1208 |
| PA | P3 | 52,23 | 1,2583 | 0,7859 | 1,1217 |
| PA | P3 không replay | 51,98 | 1,2535 | 0,7837 | 1,1196 |
| PA | Dự báo 0 | — | 1,2321 | 0,7772 | 1,1100 |
| ARF | P1 | 51,85 | 1,2405 | 0,7816 | 1,1138 |
| ARF | P2 | 52,56 | 1,2471 | 0,7818 | 1,1167 |
| ARF | P3 | 51,71 | 1,2532 | 0,7842 | 1,1195 |
| ARF | P3 không replay | 51,82 | 1,2484 | 0,7811 | 1,1173 |
| ARF | Dự báo 0 | — | 1,2321 | 0,7772 | 1,1100 |
| SGBR | P1 | 51,22 | 1,3569 | 0,8261 | 1,1649 |
| SGBR | P2 | 50,15 | 1,3777 | 0,8246 | 1,1737 |
| SGBR | P3 | 50,30 | 1,3884 | 0,8287 | 1,1783 |
| SGBR | P3 không replay | 50,39 | 1,3598 | 0,8230 | 1,1661 |
| SGBR | Dự báo 0 | — | 1,2321 | 0,7772 | 1,1100 |

## 2. Mỗi biến thể so với P3, P2, P1

Gộp 1 seed: sai số mỗi phiên lấy trung bình qua seed. Âm = biến thể tốt hơn.

| Model | Cặp | ΔMAE % | ΔMSE % | ΔRMSE % | ΔDA (điểm %) | Số seed biến thể có MAE thấp hơn |
|---|---|---|---|---|---|---|
| SGD | P3 không replay vs P3 | -0,19 | -0,26 | -0,13 | 0,20 | 1/1 |
| SGD | P3 không replay vs P2 | -0,01 | -0,04 | -0,02 | 0,07 | 1/1 |
| SGD | P3 không replay vs P1 | -0,09 | -0,06 | -0,03 | 0,65 | 1/1 |
| PA | P3 không replay vs P3 | -0,29 | -0,38 | -0,19 | -0,25 | 1/1 |
| PA | P3 không replay vs P2 | -0,06 | -0,21 | -0,11 | 0,09 | 1/1 |
| PA | P3 không replay vs P1 | -0,42 | -0,66 | -0,33 | -0,18 | 1/1 |
| ARF | P3 không replay vs P3 | -0,40 | -0,39 | -0,19 | 0,11 | 1/1 |
| ARF | P3 không replay vs P2 | -0,09 | 0,11 | 0,05 | -0,74 | 1/1 |
| ARF | P3 không replay vs P1 | -0,07 | 0,64 | 0,32 | -0,02 | 1/1 |
| SGBR | P3 không replay vs P3 | -0,68 | -2,06 | -1,03 | 0,09 | 1/1 |
| SGBR | P3 không replay vs P2 | -0,19 | -1,30 | -0,65 | 0,25 | 1/1 |
| SGBR | P3 không replay vs P1 | -0,37 | 0,21 | 0,11 | -0,83 | 1/1 |

## 3. Drift và chi phí

| Model | Pipeline | Số lần drift | Số lời gọi train | Số seed có mốc drift trùng hệt P3 |
|---|---|---|---|---|
| SGD | P3 | 4,0 | 12.317 | — |
| SGD | P3 không replay | 3,0 | 4.189 | 0/1 |
| PA | P3 | 4,0 | 12.317 | — |
| PA | P3 không replay | 3,0 | 4.189 | 0/1 |
| ARF | P3 | 3,0 | 12.267 | — |
| ARF | P3 không replay | 3,0 | 4.189 | 1/1 |
| SGBR | P3 | 3,0 | 12.267 | — |
| SGBR | P3 không replay | 4,0 | 4.239 | 0/1 |

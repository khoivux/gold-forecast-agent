# Offline truyền thống đúng nghĩa (theo lô) so với P1, P2, P3

> Sinh bởi `python -m final.experiment.offline_batch` (chạy từ `module-3/`). **Bổ sung sau kết quả (quy tắc L10), chỉ để đối chiếu**; không thay P1 của protocol.

- **P1-lô** = model theo lô của scikit-learn, tối ưu trên toàn bộ cửa sổ train tới hội tụ, train **một lần** rồi đóng băng. Cửa sổ train giống hệt P1: A học 2003–2008, B học 2003–2023, S20xx học 2003–20xx.
- **P1** (protocol) = chính model online pretrain từng mẫu rồi đóng băng. P2 = online. P3 = online + continual.
- Cùng feature chuẩn hoá đóng băng, cùng nhãn y/σ20, cùng phiên test, seed 1. MAE tính bằng %.
- Siêu tham số của P1-lô tune theo D3: học 2003–2006, chấm MAE 2007–2008, chọn theo quy tắc hoà 0,1% (bộ đơn giản hơn thắng). **P1-lô (min)** = kiểm độ nhạy: lấy bộ có MAE tune nhỏ nhất tuyệt đối, bỏ quy tắc hoà.
- Cột Δ = MAE(P1-lô) / MAE(cột so) − 1, âm là P1-lô tốt hơn; p = Diebold–Mariano (Newey–West) trên |e|, hiệu chỉnh Holm trên 4 model × 4 phép so trong từng thiết kế. So với hai mốc ngây thơ (trung bình lịch sử, dự báo 0) không đưa vào bảng; số liệu nằm trong `summary.csv` (cột `MAE_hist`, `MAE_zero`, `p_p1_batch_vs_hist`…).

## Bản theo lô và siêu tham số đã chọn

| Model online | Bản theo lô | Giữ giống model online | Lưới tune | Chọn (quy tắc D3) | Chọn (MAE nhỏ nhất) |
|---|---|---|---|---|---|
| M-SGD | `BatchHuber` | đúng hàm mục tiêu của SGDRegressor: Huber δ = 1,35 + α/2‖w‖² | alpha ∈ {1000.0, 300.0, 100.0, 30.0, 10.0, 3.0, 1.0, 0.3, 0.1, 0.03, 0.01, 0.003, 0.001, 0.0001} | alpha = 1000.0 | alpha = 3.0 |
| M-PA | `LinearSVR` | loss ε-insensitive, ε = 1,0 | C ∈ {1e-07, 3e-07, 1e-06, 3e-06, 1e-05, 3e-05, 0.0001, 0.001, 0.01, 0.1, 1.0} | C = 1e-05 | C = 0.0001 |
| M-ARF | `RandomForestRegressor` | 30 cây, xét 60% feature mỗi lần tách | min_samples_leaf ∈ {0.5, 0.3, 0.2, 0.1, 0.05, 0.02, 0.01, 0.005, 0.002} | min_samples_leaf = 0.5 | min_samples_leaf = 0.2 |
| M-SGBR | `GradientBoostingRegressor` | loss bình phương, mỗi cây xét 75% feature | n_estimators ∈ {10, 25, 50, 100, 200}; max_depth ∈ {1, 2, 3}; learning_rate ∈ {0.002, 0.005, 0.01, 0.05, 0.1} | n_estimators = 10, max_depth = 1, learning_rate = 0.002 | n_estimators = 50, max_depth = 1, learning_rate = 0.01 |

## MAE (%) theo thiết kế, seed 1

| Thiết kế | Model | P1-lô | P1-lô (min) | P1 | P2 | P3 |
|---|---|---|---|---|---|---|
| A | SGD | **0,7776** | 0,7775 | 0,7767 | 0,7761 | 0,7775 |
| A | PA | **0,7762** | 0,7770 | 0,7870 | 0,7841 | 0,7859 |
| A | ARF | **0,7764** | 0,7769 | 0,7816 | 0,7818 | 0,7842 |
| A | SGBR | **0,7765** | 0,7810 | 0,8261 | 0,8246 | 0,8287 |
| B | SGD | **0,9954** | 0,9941 | 0,9922 | 0,9937 | 0,9943 |
| B | PA | **0,9971** | 0,9954 | 0,9964 | 0,9927 | 0,9975 |
| B | ARF | **0,9967** | 0,9952 | 1,0032 | 0,9966 | 1,0017 |
| B | SGBR | **0,9969** | 0,9974 | 1,0472 | 1,0443 | 1,0300 |
| S2012 | SGD | **0,7526** | 0,7525 | 0,7514 | 0,7503 | 0,7514 |
| S2012 | PA | **0,7504** | 0,7515 | 0,7616 | 0,7550 | 0,7565 |
| S2012 | ARF | **0,7512** | 0,7516 | 0,7516 | 0,7536 | 0,7586 |
| S2012 | SGBR | **0,7512** | 0,7517 | 0,8281 | 0,7929 | 0,7904 |
| S2016 | SGD | **0,7449** | 0,7442 | 0,7437 | 0,7436 | 0,7438 |
| S2016 | PA | **0,7456** | 0,7454 | 0,7497 | 0,7475 | 0,7474 |
| S2016 | ARF | **0,7454** | 0,7450 | 0,7540 | 0,7480 | 0,7531 |
| S2016 | SGBR | **0,7454** | 0,7458 | 0,8548 | 0,7820 | 0,7807 |
| S2020 | SGD | **0,8317** | 0,8303 | 0,8275 | 0,8292 | 0,8303 |
| S2020 | PA | **0,8322** | 0,8314 | 0,8290 | 0,8303 | 0,8324 |
| S2020 | ARF | **0,8320** | 0,8319 | 0,8342 | 0,8341 | 0,8361 |
| S2020 | SGBR | **0,8321** | 0,8321 | 0,9276 | 0,8785 | 0,8729 |

## P1-lô so với từng cách: Δ MAE (%) và p sau Holm

| Thiết kế | Model | vs P1 | vs P2 |
|---|---|---|---|
| A | SGD | +0,11 (p 1,000) | +0,19 (p 1,000) |
| A | PA | −1,37 (p < 0,001) | −1,01 (p < 0,001) |
| A | ARF | −0,66 (p 0,026) | −0,68 (p 0,026) |
| A | SGBR | −6,00 (p < 0,001) | −5,84 (p < 0,001) |
| B | SGD | +0,33 (p 1,000) | +0,18 (p 1,000) |
| B | PA | +0,06 (p 1,000) | +0,44 (p 1,000) |
| B | ARF | −0,64 (p 1,000) | +0,01 (p 1,000) |
| B | SGBR | −4,80 (p < 0,001) | −4,54 (p 0,169) |
| S2012 | SGD | +0,17 (p 1,000) | +0,31 (p 0,698) |
| S2012 | PA | −1,47 (p < 0,001) | −0,61 (p 0,265) |
| S2012 | ARF | −0,04 (p 1,000) | −0,31 (p 1,000) |
| S2012 | SGBR | −9,29 (p < 0,001) | −5,26 (p < 0,001) |
| S2016 | SGD | +0,17 (p 1,000) | +0,18 (p 0,982) |
| S2016 | PA | −0,54 (p 0,932) | −0,25 (p 1,000) |
| S2016 | ARF | −1,14 (p 0,011) | −0,35 (p 1,000) |
| S2016 | SGBR | −12,79 (p < 0,001) | −4,68 (p < 0,001) |
| S2020 | SGD | +0,51 (p 0,141) | +0,30 (p 0,592) |
| S2020 | PA | +0,38 (p 1,000) | +0,23 (p 1,000) |
| S2020 | ARF | −0,26 (p 1,000) | −0,25 (p 1,000) |
| S2020 | SGBR | −10,30 (p < 0,001) | −5,29 (p < 0,001) |

## Thiết kế A, trung bình qua các seed (MAE %)

| Model | Số seed | P1-lô | P1-lô (min) | P1 | P2 | P3 |
|---|---|---|---|---|---|---|
| SGD | 5 | 0,7776 | 0,7775 | 0,7767 | 0,7761 | 0,7767 |
| PA | 5 | 0,7762 | 0,7770 | 0,7870 | 0,7841 | 0,7881 |
| ARF | 5 | 0,7764 | 0,7772 | 0,7807 | 0,7819 | 0,7846 |
| SGBR | 5 | 0,7765 | 0,7814 | 0,8285 | 0,8206 | 0,8281 |

SGD và PA không xáo trộn nên P1, P2 không đổi theo seed; BatchHuber, LinearSVR gần như không phụ thuộc seed; RandomForest, GradientBoosting có phụ thuộc. P3 các seed khác 1 lấy từ lượt chính tương ứng.

## Kết quả tune (MAE % trên 2007–2008)

| Model | Bộ tham số | MAE | Quy tắc D3 | MAE nhỏ nhất |
|---|---|---|---|---|
| SGD | alpha = 1000.0 | 1,1136 | ✔ |  |
| SGD | alpha = 300.0 | 1,1136 |  |  |
| SGD | alpha = 100.0 | 1,1135 |  |  |
| SGD | alpha = 30.0 | 1,1133 |  |  |
| SGD | alpha = 10.0 | 1,1128 |  |  |
| SGD | alpha = 3.0 | 1,1128 |  | ✔ |
| SGD | alpha = 1.0 | 1,1161 |  |  |
| SGD | alpha = 0.3 | 1,1253 |  |  |
| SGD | alpha = 0.1 | 1,1342 |  |  |
| SGD | alpha = 0.03 | 1,1400 |  |  |
| SGD | alpha = 0.01 | 1,1424 |  |  |
| SGD | alpha = 0.003 | 1,1434 |  |  |
| SGD | alpha = 0.001 | 1,1437 |  |  |
| SGD | alpha = 0.0001 | 1,1439 |  |  |
| PA | C = 1e-07 | 1,1146 |  |  |
| PA | C = 3e-07 | 1,1145 |  |  |
| PA | C = 1e-06 | 1,1144 |  |  |
| PA | C = 3e-06 | 1,1142 |  |  |
| PA | C = 1e-05 | 1,1137 | ✔ |  |
| PA | C = 3e-05 | 1,1131 |  |  |
| PA | C = 0.0001 | 1,1126 |  | ✔ |
| PA | C = 0.001 | 1,1134 |  |  |
| PA | C = 0.01 | 1,1321 |  |  |
| PA | C = 0.1 | 1,1492 |  |  |
| PA | C = 1.0 | 1,1548 |  |  |
| ARF | min_samples_leaf = 0.5 | 1,1131 | ✔ |  |
| ARF | min_samples_leaf = 0.3 | 1,1147 |  |  |
| ARF | min_samples_leaf = 0.2 | 1,1127 |  | ✔ |
| ARF | min_samples_leaf = 0.1 | 1,1174 |  |  |
| ARF | min_samples_leaf = 0.05 | 1,1185 |  |  |
| ARF | min_samples_leaf = 0.02 | 1,1281 |  |  |
| ARF | min_samples_leaf = 0.01 | 1,1238 |  |  |
| ARF | min_samples_leaf = 0.005 | 1,1406 |  |  |
| ARF | min_samples_leaf = 0.002 | 1,1744 |  |  |
| SGBR | n_estimators = 10, max_depth = 1, learning_rate = 0.002 | 1,1131 | ✔ |  |
| SGBR | n_estimators = 10, max_depth = 1, learning_rate = 0.005 | 1,1131 |  |  |
| SGBR | n_estimators = 10, max_depth = 1, learning_rate = 0.01 | 1,1131 |  |  |
| SGBR | n_estimators = 10, max_depth = 1, learning_rate = 0.05 | 1,1128 |  |  |
| SGBR | n_estimators = 10, max_depth = 1, learning_rate = 0.1 | 1,1130 |  |  |
| SGBR | n_estimators = 10, max_depth = 2, learning_rate = 0.002 | 1,1131 |  |  |
| SGBR | n_estimators = 10, max_depth = 2, learning_rate = 0.005 | 1,1130 |  |  |
| SGBR | n_estimators = 10, max_depth = 2, learning_rate = 0.01 | 1,1129 |  |  |
| SGBR | n_estimators = 10, max_depth = 2, learning_rate = 0.05 | 1,1142 |  |  |
| SGBR | n_estimators = 10, max_depth = 2, learning_rate = 0.1 | 1,1174 |  |  |
| SGBR | n_estimators = 10, max_depth = 3, learning_rate = 0.002 | 1,1131 |  |  |
| SGBR | n_estimators = 10, max_depth = 3, learning_rate = 0.005 | 1,1128 |  |  |
| SGBR | n_estimators = 10, max_depth = 3, learning_rate = 0.01 | 1,1135 |  |  |
| SGBR | n_estimators = 10, max_depth = 3, learning_rate = 0.05 | 1,1174 |  |  |
| SGBR | n_estimators = 10, max_depth = 3, learning_rate = 0.1 | 1,1303 |  |  |
| SGBR | n_estimators = 25, max_depth = 1, learning_rate = 0.002 | 1,1131 |  |  |
| SGBR | n_estimators = 25, max_depth = 1, learning_rate = 0.005 | 1,1131 |  |  |
| SGBR | n_estimators = 25, max_depth = 1, learning_rate = 0.01 | 1,1131 |  |  |
| SGBR | n_estimators = 25, max_depth = 1, learning_rate = 0.05 | 1,1138 |  |  |
| SGBR | n_estimators = 25, max_depth = 1, learning_rate = 0.1 | 1,1171 |  |  |
| SGBR | n_estimators = 25, max_depth = 2, learning_rate = 0.002 | 1,1129 |  |  |
| SGBR | n_estimators = 25, max_depth = 2, learning_rate = 0.005 | 1,1128 |  |  |
| SGBR | n_estimators = 25, max_depth = 2, learning_rate = 0.01 | 1,1131 |  |  |
| SGBR | n_estimators = 25, max_depth = 2, learning_rate = 0.05 | 1,1143 |  |  |
| SGBR | n_estimators = 25, max_depth = 2, learning_rate = 0.1 | 1,1341 |  |  |
| SGBR | n_estimators = 25, max_depth = 3, learning_rate = 0.002 | 1,1132 |  |  |
| SGBR | n_estimators = 25, max_depth = 3, learning_rate = 0.005 | 1,1133 |  |  |
| SGBR | n_estimators = 25, max_depth = 3, learning_rate = 0.01 | 1,1160 |  |  |
| SGBR | n_estimators = 25, max_depth = 3, learning_rate = 0.05 | 1,1239 |  |  |
| SGBR | n_estimators = 25, max_depth = 3, learning_rate = 0.1 | 1,1516 |  |  |
| SGBR | n_estimators = 50, max_depth = 1, learning_rate = 0.002 | 1,1131 |  |  |
| SGBR | n_estimators = 50, max_depth = 1, learning_rate = 0.005 | 1,1129 |  |  |
| SGBR | n_estimators = 50, max_depth = 1, learning_rate = 0.01 | 1,1126 |  | ✔ |
| SGBR | n_estimators = 50, max_depth = 1, learning_rate = 0.05 | 1,1151 |  |  |
| SGBR | n_estimators = 50, max_depth = 1, learning_rate = 0.1 | 1,1218 |  |  |
| SGBR | n_estimators = 50, max_depth = 2, learning_rate = 0.002 | 1,1130 |  |  |
| SGBR | n_estimators = 50, max_depth = 2, learning_rate = 0.005 | 1,1132 |  |  |
| SGBR | n_estimators = 50, max_depth = 2, learning_rate = 0.01 | 1,1150 |  |  |
| SGBR | n_estimators = 50, max_depth = 2, learning_rate = 0.05 | 1,1379 |  |  |
| SGBR | n_estimators = 50, max_depth = 2, learning_rate = 0.1 | 1,1578 |  |  |
| SGBR | n_estimators = 50, max_depth = 3, learning_rate = 0.002 | 1,1132 |  |  |
| SGBR | n_estimators = 50, max_depth = 3, learning_rate = 0.005 | 1,1152 |  |  |
| SGBR | n_estimators = 50, max_depth = 3, learning_rate = 0.01 | 1,1184 |  |  |
| SGBR | n_estimators = 50, max_depth = 3, learning_rate = 0.05 | 1,1591 |  |  |
| SGBR | n_estimators = 50, max_depth = 3, learning_rate = 0.1 | 1,2172 |  |  |
| SGBR | n_estimators = 100, max_depth = 1, learning_rate = 0.002 | 1,1130 |  |  |
| SGBR | n_estimators = 100, max_depth = 1, learning_rate = 0.005 | 1,1128 |  |  |
| SGBR | n_estimators = 100, max_depth = 1, learning_rate = 0.01 | 1,1135 |  |  |
| SGBR | n_estimators = 100, max_depth = 1, learning_rate = 0.05 | 1,1220 |  |  |
| SGBR | n_estimators = 100, max_depth = 1, learning_rate = 0.1 | 1,1411 |  |  |
| SGBR | n_estimators = 100, max_depth = 2, learning_rate = 0.002 | 1,1131 |  |  |
| SGBR | n_estimators = 100, max_depth = 2, learning_rate = 0.005 | 1,1158 |  |  |
| SGBR | n_estimators = 100, max_depth = 2, learning_rate = 0.01 | 1,1184 |  |  |
| SGBR | n_estimators = 100, max_depth = 2, learning_rate = 0.05 | 1,1930 |  |  |
| SGBR | n_estimators = 100, max_depth = 2, learning_rate = 0.1 | 1,2285 |  |  |
| SGBR | n_estimators = 100, max_depth = 3, learning_rate = 0.002 | 1,1146 |  |  |
| SGBR | n_estimators = 100, max_depth = 3, learning_rate = 0.005 | 1,1188 |  |  |
| SGBR | n_estimators = 100, max_depth = 3, learning_rate = 0.01 | 1,1232 |  |  |
| SGBR | n_estimators = 100, max_depth = 3, learning_rate = 0.05 | 1,2062 |  |  |
| SGBR | n_estimators = 100, max_depth = 3, learning_rate = 0.1 | 1,2710 |  |  |
| SGBR | n_estimators = 200, max_depth = 1, learning_rate = 0.002 | 1,1127 |  |  |
| SGBR | n_estimators = 200, max_depth = 1, learning_rate = 0.005 | 1,1131 |  |  |
| SGBR | n_estimators = 200, max_depth = 1, learning_rate = 0.01 | 1,1156 |  |  |
| SGBR | n_estimators = 200, max_depth = 1, learning_rate = 0.05 | 1,1377 |  |  |
| SGBR | n_estimators = 200, max_depth = 1, learning_rate = 0.1 | 1,1820 |  |  |
| SGBR | n_estimators = 200, max_depth = 2, learning_rate = 0.002 | 1,1143 |  |  |
| SGBR | n_estimators = 200, max_depth = 2, learning_rate = 0.005 | 1,1193 |  |  |
| SGBR | n_estimators = 200, max_depth = 2, learning_rate = 0.01 | 1,1230 |  |  |
| SGBR | n_estimators = 200, max_depth = 2, learning_rate = 0.05 | 1,2464 |  |  |
| SGBR | n_estimators = 200, max_depth = 2, learning_rate = 0.1 | 1,3227 |  |  |
| SGBR | n_estimators = 200, max_depth = 3, learning_rate = 0.002 | 1,1184 |  |  |
| SGBR | n_estimators = 200, max_depth = 3, learning_rate = 0.005 | 1,1237 |  |  |
| SGBR | n_estimators = 200, max_depth = 3, learning_rate = 0.01 | 1,1343 |  |  |
| SGBR | n_estimators = 200, max_depth = 3, learning_rate = 0.05 | 1,3015 |  |  |
| SGBR | n_estimators = 200, max_depth = 3, learning_rate = 0.1 | 1,3518 |  |  |

# Offline so với online trên cùng tập test

> Sinh bởi `python -m final.experiment.offline_refit` (chạy từ `module-3/`). **Bổ sung sau kết quả (quy tắc L10), chỉ để đối chiếu.** Nhật ký mục 15.

- **Tập test chung:** trong mỗi thiết kế, mọi pipeline chấm đúng cùng các phiên test của lượt chính. Tại phiên t, mọi pipeline chỉ dùng nhãn của các phiên < t; không ai học phiên đề thi D5.
- **OFF-1** = offline truyền thống: train theo lô một lần trên đoạn trước test, đóng băng. **OFF-R** = offline học lại toàn bộ: mỗi phiên test train lại từ đầu theo lô trên mọi nhãn đã biết (học lại mỗi SGD 1, PA 1, ARF 1, SGBR 1 phiên). **P2** = online (từng mẫu một bước). **P3** = online + continual. **P1** = model online pretrain từng mẫu rồi đóng băng (P1 của protocol, gọi lại là "online đóng băng"; chỉ để tham khảo).
- Bản theo lô: M-SGD ↔ `BatchHuber` (alpha = 1000.0); M-PA ↔ `LinearSVR` (C = 1e-05); M-ARF ↔ `RandomForestRegressor` (min_samples_leaf = 0.5); M-SGBR ↔ `GradientBoostingRegressor` (n_estimators = 10, max_depth = 1, learning_rate = 0.002). Tune D3 trên 2003–2008, dùng chung cho OFF-1 và OFF-R.
- Δ = MAE(bên trái) / MAE(bên phải) − 1, âm là bên trái tốt hơn. p = Diebold–Mariano (Newey–West) trên |e|, hiệu chỉnh Holm trên 4 model × 7 cặp trong từng thiết kế. Bên tốt hơn in đậm khi p Holm < 0,05.
- Hai mốc ngây thơ không đưa vào bảng.

## Bảng 1. MAE (%) trên tập test chung, seed 1

| Thiết kế | Model | OFF-1 | OFF-R | P2 | P3 | P1 (online đóng băng) |
|---|---|---|---|---|---|---|
| A | SGD | 0,7776 | 0,7766 | **0,7761** | 0,7775 | 0,7767 |
| A | PA | 0,7762 | **0,7761** | 0,7841 | 0,7859 | 0,7870 |
| A | ARF | 0,7764 | **0,7761** | 0,7818 | 0,7842 | 0,7816 |
| A | SGBR | 0,7765 | **0,7760** | 0,8246 | 0,8287 | 0,8261 |
| B | SGD | 0,9954 | 0,9951 | 0,9937 | 0,9943 | **0,9922** |
| B | PA | 0,9971 | 0,9967 | **0,9927** | 0,9975 | 0,9964 |
| B | ARF | 0,9967 | **0,9964** | 0,9966 | 1,0017 | 1,0032 |
| B | SGBR | 0,9969 | **0,9966** | 1,0443 | 1,0300 | 1,0472 |
| S2012 | SGD | 0,7526 | 0,7514 | **0,7503** | 0,7514 | 0,7514 |
| S2012 | PA | 0,7504 | **0,7502** | 0,7550 | 0,7565 | 0,7616 |
| S2012 | ARF | 0,7512 | **0,7506** | 0,7536 | 0,7586 | 0,7516 |
| S2012 | SGBR | 0,7512 | **0,7507** | 0,7929 | 0,7904 | 0,8281 |
| S2016 | SGD | 0,7449 | 0,7449 | **0,7436** | 0,7438 | 0,7437 |
| S2016 | PA | 0,7456 | **0,7454** | 0,7475 | 0,7474 | 0,7497 |
| S2016 | ARF | 0,7454 | **0,7452** | 0,7480 | 0,7531 | 0,7540 |
| S2016 | SGBR | 0,7454 | **0,7453** | 0,7820 | 0,7807 | 0,8548 |
| S2020 | SGD | 0,8317 | 0,8317 | 0,8292 | 0,8303 | **0,8275** |
| S2020 | PA | 0,8322 | 0,8321 | 0,8303 | 0,8324 | **0,8290** |
| S2020 | ARF | **0,8320** | 0,8321 | 0,8341 | 0,8361 | 0,8342 |
| S2020 | SGBR | **0,8321** | 0,8321 | 0,8785 | 0,8729 | 0,9276 |

## Bảng 2. Câu hỏi chính — offline học lại toàn bộ (OFF-R) so với online (P2) và online + continual (P3)

| Thiết kế | Model | OFF-R vs P2: Δ (p Holm) | Bên tốt hơn | OFF-R vs P3: Δ (p Holm) | Bên tốt hơn |
|---|---|---|---|---|---|
| A | SGD | +0,06% (1,000) | P2, không ý nghĩa | −0,12% (1,000) | OFF-R, không ý nghĩa |
| A | PA | −1,03% (< 0,001) | **OFF-R** | −1,25% (< 0,001) | **OFF-R** |
| A | ARF | −0,73% (0,015) | **OFF-R** | −1,03% (< 0,001) | **OFF-R** |
| A | SGBR | −5,90% (< 0,001) | **OFF-R** | −6,36% (< 0,001) | **OFF-R** |
| B | SGD | +0,15% (1,000) | P2, không ý nghĩa | +0,09% (1,000) | P3, không ý nghĩa |
| B | PA | +0,40% (1,000) | P2, không ý nghĩa | −0,08% (1,000) | OFF-R, không ý nghĩa |
| B | ARF | −0,02% (1,000) | OFF-R, không ý nghĩa | −0,53% (1,000) | OFF-R, không ý nghĩa |
| B | SGBR | −4,57% (0,288) | OFF-R, không ý nghĩa | −3,24% (0,693) | OFF-R, không ý nghĩa |
| S2012 | SGD | +0,15% (1,000) | P2, không ý nghĩa | +0,01% (1,000) | P3, không ý nghĩa |
| S2012 | PA | −0,63% (0,288) | OFF-R, không ý nghĩa | −0,82% (0,178) | OFF-R, không ý nghĩa |
| S2012 | ARF | −0,39% (1,000) | OFF-R, không ý nghĩa | −1,05% (0,014) | **OFF-R** |
| S2012 | SGBR | −5,33% (< 0,001) | **OFF-R** | −5,03% (< 0,001) | **OFF-R** |
| S2016 | SGD | +0,18% (1,000) | P2, không ý nghĩa | +0,15% (1,000) | P3, không ý nghĩa |
| S2016 | PA | −0,28% (1,000) | OFF-R, không ý nghĩa | −0,27% (1,000) | OFF-R, không ý nghĩa |
| S2016 | ARF | −0,37% (1,000) | OFF-R, không ý nghĩa | −1,05% (0,079) | OFF-R, không ý nghĩa |
| S2016 | SGBR | −4,70% (< 0,001) | **OFF-R** | −4,54% (< 0,001) | **OFF-R** |
| S2020 | SGD | +0,30% (1,000) | P2, không ý nghĩa | +0,17% (1,000) | P3, không ý nghĩa |
| S2020 | PA | +0,22% (1,000) | P2, không ý nghĩa | −0,03% (1,000) | OFF-R, không ý nghĩa |
| S2020 | ARF | −0,24% (1,000) | OFF-R, không ý nghĩa | −0,48% (1,000) | OFF-R, không ý nghĩa |
| S2020 | SGBR | −5,28% (< 0,001) | **OFF-R** | −4,67% (< 0,001) | **OFF-R** |

## Bảng 3. Offline chuẩn (OFF-1, train một lần) so với online (P2) và online + continual (P3)

| Thiết kế | Model | OFF-1 vs P2: Δ (p Holm) | Bên tốt hơn | OFF-1 vs P3: Δ (p Holm) | Bên tốt hơn |
|---|---|---|---|---|---|
| A | SGD | +0,19% (1,000) | P2, không ý nghĩa | +0,02% (1,000) | P3, không ý nghĩa |
| A | PA | −1,01% (0,001) | **OFF-1** | −1,23% (< 0,001) | **OFF-1** |
| A | ARF | −0,68% (0,033) | **OFF-1** | −0,99% (0,002) | **OFF-1** |
| A | SGBR | −5,84% (< 0,001) | **OFF-1** | −6,30% (< 0,001) | **OFF-1** |
| B | SGD | +0,18% (1,000) | P2, không ý nghĩa | +0,12% (1,000) | P3, không ý nghĩa |
| B | PA | +0,44% (1,000) | P2, không ý nghĩa | −0,05% (1,000) | OFF-1, không ý nghĩa |
| B | ARF | +0,01% (1,000) | P2, không ý nghĩa | −0,50% (1,000) | OFF-1, không ý nghĩa |
| B | SGBR | −4,54% (0,294) | OFF-1, không ý nghĩa | −3,21% (0,722) | OFF-1, không ý nghĩa |
| S2012 | SGD | +0,31% (0,815) | P2, không ý nghĩa | +0,17% (1,000) | P3, không ý nghĩa |
| S2012 | PA | −0,61% (0,346) | OFF-1, không ý nghĩa | −0,80% (0,209) | OFF-1, không ý nghĩa |
| S2012 | ARF | −0,31% (1,000) | OFF-1, không ý nghĩa | −0,97% (0,047) | **OFF-1** |
| S2012 | SGBR | −5,26% (< 0,001) | **OFF-1** | −4,96% (< 0,001) | **OFF-1** |
| S2016 | SGD | +0,18% (1,000) | P2, không ý nghĩa | +0,15% (1,000) | P3, không ý nghĩa |
| S2016 | PA | −0,25% (1,000) | OFF-1, không ý nghĩa | −0,24% (1,000) | OFF-1, không ý nghĩa |
| S2016 | ARF | −0,35% (1,000) | OFF-1, không ý nghĩa | −1,03% (0,087) | OFF-1, không ý nghĩa |
| S2016 | SGBR | −4,68% (< 0,001) | **OFF-1** | −4,53% (< 0,001) | **OFF-1** |
| S2020 | SGD | +0,30% (1,000) | P2, không ý nghĩa | +0,17% (1,000) | P3, không ý nghĩa |
| S2020 | PA | +0,23% (1,000) | P2, không ý nghĩa | −0,03% (1,000) | OFF-1, không ý nghĩa |
| S2020 | ARF | −0,25% (1,000) | OFF-1, không ý nghĩa | −0,49% (1,000) | OFF-1, không ý nghĩa |
| S2020 | SGBR | −5,29% (< 0,001) | **OFF-1** | −4,68% (< 0,001) | **OFF-1** |

## Bảng 4. Đếm theo model (5 thiết kế, seed 1)

Ô = số thiết kế bên đó có MAE thấp hơn / 5 (trong ngoặc: số lần thắng có ý nghĩa sau Holm).

| Model | OFF-R thắng P2 (có ý nghĩa) | P2 thắng (có ý nghĩa) | OFF-R thắng P3 (có ý nghĩa) | P3 thắng (có ý nghĩa) |
|---|---|---|---|---|
| SGD | 0/5 (0) | 5/5 (0) | 1/5 (0) | 4/5 (0) |
| PA | 3/5 (1) | 2/5 (0) | 5/5 (1) | 0/5 (0) |
| ARF | 5/5 (1) | 0/5 (0) | 5/5 (2) | 0/5 (0) |
| SGBR | 5/5 (4) | 0/5 (0) | 5/5 (4) | 0/5 (0) |
| **Tổng** | 13/20 (6) | 7/20 (0) | 16/20 (7) | 4/20 (0) |

| Model | OFF-1 thắng P2 (có ý nghĩa) | P2 thắng (có ý nghĩa) | OFF-1 thắng P3 (có ý nghĩa) | P3 thắng (có ý nghĩa) |
|---|---|---|---|---|
| SGD | 0/5 (0) | 5/5 (0) | 0/5 (0) | 5/5 (0) |
| PA | 3/5 (1) | 2/5 (0) | 5/5 (1) | 0/5 (0) |
| ARF | 4/5 (1) | 1/5 (0) | 5/5 (2) | 0/5 (0) |
| SGBR | 5/5 (4) | 0/5 (0) | 5/5 (4) | 0/5 (0) |
| **Tổng** | 12/20 (6) | 8/20 (0) | 15/20 (7) | 5/20 (0) |

## Bảng 5. Các cặp phụ: offline có cần học lại không (OFF-1 vs OFF-R), continual (P3 vs P2), cùng đóng băng (OFF-1 vs P1)

| Thiết kế | Model | OFF-1 vs OFF-R: Δ (p Holm) | Bên tốt hơn | P3 vs P2: Δ (p Holm) | Bên tốt hơn | OFF-1 vs P1 (online đóng băng): Δ (p Holm) | Bên tốt hơn |
|---|---|---|---|---|---|---|---|
| A | SGD | +0,13% (0,237) | OFF-R, không ý nghĩa | +0,17% (0,237) | P2, không ý nghĩa | +0,11% (1,000) | P1 (online đóng băng), không ý nghĩa |
| A | PA | +0,02% (0,628) | OFF-R, không ý nghĩa | +0,23% (1,000) | P2, không ý nghĩa | −1,37% (< 0,001) | **OFF-1** |
| A | ARF | +0,04% (1,000) | OFF-R, không ý nghĩa | +0,31% (1,000) | P2, không ý nghĩa | −0,66% (0,033) | **OFF-1** |
| A | SGBR | +0,06% (1,000) | OFF-R, không ý nghĩa | +0,49% (1,000) | P2, không ý nghĩa | −6,00% (< 0,001) | **OFF-1** |
| B | SGD | +0,03% (1,000) | OFF-R, không ý nghĩa | +0,06% (1,000) | P2, không ý nghĩa | +0,33% (1,000) | P1 (online đóng băng), không ý nghĩa |
| B | PA | +0,04% (1,000) | OFF-R, không ý nghĩa | +0,48% (1,000) | P2, không ý nghĩa | +0,06% (1,000) | P1 (online đóng băng), không ý nghĩa |
| B | ARF | +0,03% (1,000) | OFF-R, không ý nghĩa | +0,51% (1,000) | P2, không ý nghĩa | −0,64% (1,000) | OFF-1, không ý nghĩa |
| B | SGBR | +0,03% (1,000) | OFF-R, không ý nghĩa | −1,38% (1,000) | P3, không ý nghĩa | −4,80% (< 0,001) | **OFF-1** |
| S2012 | SGD | +0,16% (0,410) | OFF-R, không ý nghĩa | +0,14% (1,000) | P2, không ý nghĩa | +0,17% (1,000) | P1 (online đóng băng), không ý nghĩa |
| S2012 | PA | +0,02% (1,000) | OFF-R, không ý nghĩa | +0,19% (1,000) | P2, không ý nghĩa | −1,47% (< 0,001) | **OFF-1** |
| S2012 | ARF | +0,08% (1,000) | OFF-R, không ý nghĩa | +0,67% (0,570) | P2, không ý nghĩa | −0,04% (1,000) | OFF-1, không ý nghĩa |
| S2012 | SGBR | +0,07% (1,000) | OFF-R, không ý nghĩa | −0,31% (1,000) | P3, không ý nghĩa | −9,29% (< 0,001) | **OFF-1** |
| S2016 | SGD | +0,00% (1,000) | OFF-R, không ý nghĩa | +0,02% (1,000) | P2, không ý nghĩa | +0,17% (1,000) | P1 (online đóng băng), không ý nghĩa |
| S2016 | PA | +0,03% (1,000) | OFF-R, không ý nghĩa | −0,02% (1,000) | P3, không ý nghĩa | −0,54% (1,000) | OFF-1, không ý nghĩa |
| S2016 | ARF | +0,02% (1,000) | OFF-R, không ý nghĩa | +0,69% (1,000) | P2, không ý nghĩa | −1,14% (0,019) | **OFF-1** |
| S2016 | SGBR | +0,02% (1,000) | OFF-R, không ý nghĩa | −0,16% (1,000) | P3, không ý nghĩa | −12,79% (< 0,001) | **OFF-1** |
| S2020 | SGD | −0,00% (1,000) | OFF-1, không ý nghĩa | +0,13% (1,000) | P2, không ý nghĩa | +0,51% (0,231) | P1 (online đóng băng), không ý nghĩa |
| S2020 | PA | +0,01% (1,000) | OFF-R, không ý nghĩa | +0,25% (1,000) | P2, không ý nghĩa | +0,38% (1,000) | P1 (online đóng băng), không ý nghĩa |
| S2020 | ARF | −0,01% (1,000) | OFF-1, không ý nghĩa | +0,24% (1,000) | P2, không ý nghĩa | −0,26% (1,000) | OFF-1, không ý nghĩa |
| S2020 | SGBR | −0,01% (1,000) | OFF-1, không ý nghĩa | −0,64% (1,000) | P3, không ý nghĩa | −10,30% (< 0,001) | **OFF-1** |

## Bảng 6. Kiểm độ vững: bỏ các phiên chuyển hợp đồng GC=F (D12-1), seed 1

| Thiết kế | Model | OFF-1 | OFF-R | P2 | P3 | P1 (online đóng băng) |
|---|---|---|---|---|---|---|
| A | SGD | 0,7704 | 0,7692 | **0,7683** | 0,7698 | 0,7690 |
| A | PA | 0,7686 | **0,7685** | 0,7758 | 0,7776 | 0,7789 |
| A | ARF | 0,7691 | **0,7686** | 0,7747 | 0,7770 | 0,7739 |
| A | SGBR | 0,7691 | **0,7685** | 0,8177 | 0,8229 | 0,8189 |
| B | SGD | 0,9813 | 0,9811 | 0,9791 | 0,9808 | **0,9772** |
| B | PA | 0,9824 | 0,9822 | **0,9764** | 0,9832 | 0,9800 |
| B | ARF | 0,9823 | 0,9821 | **0,9819** | 0,9902 | 0,9876 |
| B | SGBR | 0,9824 | **0,9822** | 1,0375 | 1,0219 | 1,0284 |
| S2012 | SGD | 0,7444 | 0,7430 | **0,7416** | 0,7430 | 0,7428 |
| S2012 | PA | 0,7418 | **0,7416** | 0,7460 | 0,7480 | 0,7520 |
| S2012 | ARF | 0,7429 | **0,7421** | 0,7453 | 0,7501 | 0,7428 |
| S2012 | SGBR | 0,7428 | **0,7421** | 0,7842 | 0,7806 | 0,8211 |
| S2016 | SGD | 0,7350 | 0,7351 | 0,7335 | 0,7342 | **0,7331** |
| S2016 | PA | 0,7354 | **0,7352** | 0,7368 | 0,7371 | 0,7379 |
| S2016 | ARF | 0,7352 | **0,7352** | 0,7377 | 0,7435 | 0,7430 |
| S2016 | SGBR | 0,7353 | **0,7352** | 0,7730 | 0,7703 | 0,8415 |
| S2020 | SGD | 0,8165 | 0,8165 | 0,8140 | 0,8160 | **0,8118** |
| S2020 | PA | 0,8166 | 0,8166 | 0,8138 | 0,8175 | **0,8120** |
| S2020 | ARF | **0,8166** | 0,8167 | 0,8187 | 0,8223 | 0,8196 |
| S2020 | SGBR | **0,8166** | 0,8167 | 0,8633 | 0,8575 | 0,9176 |

| Thiết kế | Model | OFF-R vs P2: Δ (p Holm) | Bên tốt hơn | OFF-R vs P3: Δ (p Holm) | Bên tốt hơn | OFF-1 vs P2: Δ (p Holm) | Bên tốt hơn | OFF-1 vs P3: Δ (p Holm) | Bên tốt hơn |
|---|---|---|---|---|---|---|---|---|---|
| A | SGD | +0,12% (1,000) | P2, không ý nghĩa | −0,08% (1,000) | OFF-R, không ý nghĩa | +0,27% (0,769) | P2, không ý nghĩa | +0,07% (1,000) | P3, không ý nghĩa |
| A | PA | −0,95% (0,005) | **OFF-R** | −1,18% (< 0,001) | **OFF-R** | −0,94% (0,007) | **OFF-1** | −1,17% (< 0,001) | **OFF-1** |
| A | ARF | −0,79% (0,008) | **OFF-R** | −1,08% (< 0,001) | **OFF-R** | −0,73% (0,028) | **OFF-1** | −1,02% (0,003) | **OFF-1** |
| A | SGBR | −6,01% (< 0,001) | **OFF-R** | −6,61% (< 0,001) | **OFF-R** | −5,94% (< 0,001) | **OFF-1** | −6,54% (< 0,001) | **OFF-1** |
| B | SGD | +0,20% (1,000) | P2, không ý nghĩa | +0,03% (1,000) | P3, không ý nghĩa | +0,22% (1,000) | P2, không ý nghĩa | +0,05% (1,000) | P3, không ý nghĩa |
| B | PA | +0,59% (1,000) | P2, không ý nghĩa | −0,10% (1,000) | OFF-R, không ý nghĩa | +0,61% (1,000) | P2, không ý nghĩa | −0,08% (1,000) | OFF-1, không ý nghĩa |
| B | ARF | +0,02% (1,000) | P2, không ý nghĩa | −0,82% (1,000) | OFF-R, không ý nghĩa | +0,04% (1,000) | P2, không ý nghĩa | −0,80% (1,000) | OFF-1, không ý nghĩa |
| B | SGBR | −5,33% (0,102) | OFF-R, không ý nghĩa | −3,88% (0,208) | OFF-R, không ý nghĩa | −5,31% (0,102) | OFF-1, không ý nghĩa | −3,86% (0,213) | OFF-1, không ý nghĩa |
| S2012 | SGD | +0,19% (1,000) | P2, không ý nghĩa | −0,01% (1,000) | OFF-R, không ý nghĩa | +0,38% (0,475) | P2, không ý nghĩa | +0,18% (1,000) | P3, không ý nghĩa |
| S2012 | PA | −0,59% (0,570) | OFF-R, không ý nghĩa | −0,85% (0,184) | OFF-R, không ý nghĩa | −0,57% (0,669) | OFF-1, không ý nghĩa | −0,83% (0,217) | OFF-1, không ý nghĩa |
| S2012 | ARF | −0,43% (1,000) | OFF-R, không ý nghĩa | −1,06% (0,016) | **OFF-R** | −0,33% (1,000) | OFF-1, không ý nghĩa | −0,96% (0,066) | OFF-1, không ý nghĩa |
| S2012 | SGBR | −5,36% (< 0,001) | **OFF-R** | −4,93% (< 0,001) | **OFF-R** | −5,27% (< 0,001) | **OFF-1** | −4,84% (< 0,001) | **OFF-1** |
| S2016 | SGD | +0,22% (1,000) | P2, không ý nghĩa | +0,12% (1,000) | P3, không ý nghĩa | +0,21% (1,000) | P2, không ý nghĩa | +0,11% (1,000) | P3, không ý nghĩa |
| S2016 | PA | −0,21% (1,000) | OFF-R, không ý nghĩa | −0,26% (1,000) | OFF-R, không ý nghĩa | −0,19% (1,000) | OFF-1, không ý nghĩa | −0,24% (1,000) | OFF-1, không ý nghĩa |
| S2016 | ARF | −0,35% (1,000) | OFF-R, không ý nghĩa | −1,12% (0,046) | **OFF-R** | −0,34% (1,000) | OFF-1, không ý nghĩa | −1,11% (0,047) | **OFF-1** |
| S2016 | SGBR | −4,89% (< 0,001) | **OFF-R** | −4,56% (< 0,001) | **OFF-R** | −4,89% (< 0,001) | **OFF-1** | −4,56% (< 0,001) | **OFF-1** |
| S2020 | SGD | +0,31% (1,000) | P2, không ý nghĩa | +0,07% (1,000) | P3, không ý nghĩa | +0,31% (1,000) | P2, không ý nghĩa | +0,06% (1,000) | P3, không ý nghĩa |
| S2020 | PA | +0,35% (1,000) | P2, không ý nghĩa | −0,11% (1,000) | OFF-R, không ý nghĩa | +0,35% (1,000) | P2, không ý nghĩa | −0,11% (1,000) | OFF-1, không ý nghĩa |
| S2020 | ARF | −0,24% (1,000) | OFF-R, không ý nghĩa | −0,68% (1,000) | OFF-R, không ý nghĩa | −0,25% (1,000) | OFF-1, không ý nghĩa | −0,69% (1,000) | OFF-1, không ý nghĩa |
| S2020 | SGBR | −5,40% (< 0,001) | **OFF-R** | −4,76% (< 0,001) | **OFF-R** | −5,41% (< 0,001) | **OFF-1** | −4,77% (< 0,001) | **OFF-1** |

## Bảng 7. Thiết kế A, MAE (%) trung bình qua các seed

| Model | Số seed | OFF-1 | OFF-R | P2 | P3 | P1 (online đóng băng) |
|---|---|---|---|---|---|---|
| SGD | 5 | 0,7776 | 0,7766 | 0,7761 | 0,7767 | 0,7767 |
| PA | 5 | 0,7762 | 0,7761 | 0,7841 | 0,7881 | 0,7870 |
| ARF | 5 | 0,7764 | 0,7761 | 0,7819 | 0,7846 | 0,7807 |
| SGBR | 5 | 0,7765 | 0,7760 | 0,8206 | 0,8281 | 0,8285 |

## Bảng 8. Chi phí của OFF-R (seed 1)

| Thiết kế | Model | Số phiên test | Học lại mỗi | Số lần train | Giây |
|---|---|---|---|---|---|
| A | SGD | 4487 | 1 | 4487 | 7,3 |
| A | PA | 4487 | 1 | 4487 | 4,9 |
| A | ARF | 4487 | 1 | 4487 | 221,7 |
| A | SGBR | 4487 | 1 | 4487 | 102,3 |
| B | SGD | 716 | 1 | 716 | 1,5 |
| B | PA | 716 | 1 | 716 | 1,1 |
| B | ARF | 716 | 1 | 716 | 32,8 |
| B | SGBR | 716 | 1 | 716 | 26,2 |
| S2012 | SGD | 3481 | 1 | 3481 | 6,1 |
| S2012 | PA | 3481 | 1 | 3481 | 4,6 |
| S2012 | ARF | 3481 | 1 | 3481 | 157,0 |
| S2012 | SGBR | 3481 | 1 | 3481 | 94,7 |
| S2016 | SGD | 2475 | 1 | 2475 | 4,6 |
| S2016 | PA | 2475 | 1 | 2475 | 3,5 |
| S2016 | ARF | 2475 | 1 | 2475 | 112,4 |
| S2016 | SGBR | 2475 | 1 | 2475 | 76,7 |
| S2020 | SGD | 1469 | 1 | 1469 | 3,2 |
| S2020 | PA | 1469 | 1 | 1469 | 2,3 |
| S2020 | ARF | 1469 | 1 | 1469 | 67,8 |
| S2020 | SGBR | 1469 | 1 | 1469 | 49,7 |

Để so: P2 của lượt chính cập nhật một bước mỗi phiên, cả đoạn 2009–2026 mất khoảng 1–3,5 giây mỗi model (`run_info.json`, mục `cost`).

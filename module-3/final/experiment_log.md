# Nhật ký thử nghiệm — Offline vs Online vs Online + Continual (module-3, `final/`)

> **Yêu cầu** (cái gì phải làm, chốt trước) nằm ở `final/experiment_protocol.md`. **File này là nhật ký**: đã làm gì,
> theo thứ tự thời gian, chạy lệnh nào, ra kết quả gì, gặp vấn đề gì. Mỗi lần chạy mới thì **ghi thêm vào cuối**, không
> sửa các mục cũ (nếu mục cũ sai thì ghi một mục mới nói rõ sai ở đâu).
>
> Đường dẫn tính từ `module-3/`. Môi trường: `.venv` (Python 3.11, scikit-learn 1.9.1, CapyMOA 0.15.1, Java 25).

## 0. Trạng thái

| Bước | Trạng thái | Commit |
|---|---|---|
| Dữ liệu 14 chuỗi, 21 feature, snapshot 2026-11-06 | Xong, đã chốt | `208e1ff`, `b83c82f`, `114f8b6` |
| Gom code cũ vào `experiments/` | Xong | `8941aaa` |
| Protocol (đăng ký trước) | Xong, đã chốt D1–D14 | `354f05c`, `1b53d0b` |
| Code thử nghiệm `final/experiment/` | Xong, 36/36 test đạt | `ba5344f` |
| Chọn ngưỡng drift trên giả lập | Xong | `ba5344f` |
| Tune trên 2003–2008 | Xong (lần 2, tham số dùng chung) | `ba5344f` |
| **Chạy đoạn test 2009+** (A, B, S2012/2016/2020, seed 2–5) | **Xong 11/11/2026, chạy một lần** | code `07a6dec` |
| Lưu model của mọi lượt chạy (trích lại, có kiểm tra trùng khớp) | Xong 11/11/2026, 36/36 lượt | code `be2fd85` |
| Đối chiếu: P3 biết trước 8 chế độ D8 (bổ sung sau kết quả, mục 9) | Xong 12/11/2026, 20/20 lượt (P1, P2 trùng lượt chính) | code `1e8b678` |
| Đối chiếu: P3 không replay (bổ sung sau kết quả, mục 10) | Xong 12/11/2026, 20/20 lượt (P1, P2 trùng lượt chính) | code `1e8b678` |
| Bảng 5 pipeline × 5 thiết kế; hai biến thể P3 trên B và các mốc chia (bổ sung, mục 11) | Xong 12/11/2026, 32/32 lượt (P1, P2 trùng lượt chính) | code `54a9757` |
| Xếp hạng gộp; chốt mô hình tốt nhất và mô hình cho demo (mục 12) | Xong 12/11/2026 | code `920f85e` |
| Dự báo hằng ngày M-SGD + P3 cho demo, bàn giao cho M1 (không thuộc protocol, mục 13) | Xong 12/11/2026; trên snapshot trùng hệt lượt B đã lưu | `final/experiment/forecast.py` |
| Hình cho chương kết quả: 5 hình vẽ lại từ file kết quả đã có (bổ sung sau kết quả, chỉ để đối chiếu) | Xong 12/11/2026, 7 test | `final/experiment/figures.py` |

## 1. Dòng thời gian

| Ngày | Việc | Kết quả / quyết định |
|---|---|---|
| 06–09/11/2026 | Dựng pipeline dữ liệu 14 chuỗi miễn phí, 21 feature log return | Chốt snapshot `2026-11-06` (5.957 phiên feature, SHA-256); chốt 21 feature (L10). Chi tiết: `final/data/feature_shortlist.md` |
| 09/11 | Gom code cũ (vòng 1–38) vào `experiments/` | Code cũ chỉ để tham khảo, **không chạy lại** để đối chiếu |
| 10/11 | Viết protocol: 3 pipeline, cùng model / siêu tham số / tập test | Thước đo chính MAE (D1); thiết kế A (test 2009–2026) + B (test 2024–2026) |
| 10/11 | Thiết kế lại P3 | Code cũ: 5 lần drift, cả 5 ứng viên bị cửa kiểm loại → P3 cũ ≡ online thuần. P3 mới = P2 + replay luôn bật + phản ứng khi drift; theo dõi cả drift quan hệ P(y\|x) và drift của chính lợi suất P(y) |
| 10/11 | Nguyên tắc "một thuật toán từ pretrain đến online" (KhanhDQ) | Bỏ `HuberRegressor` (fit theo lô); thử khả năng các model CapyMOA (mục 2) → chốt 4 model (D14) |
| 11/11 | Chốt độ vững | Thêm nhiều mốc chia 2012 / 2016 / 2020; bỏ GPR trễ 7 ngày; 5 seed; thiết kế B không có đề thi D5 |
| 11/11 | Viết code `final/experiment/` + 26 test | Mục 4, 5 |
| 11/11 | Giả lập chọn ngưỡng drift | Mục 3 |
| 11/11 | Tune lần 1 (mỗi model tune riêng mọi tham số) | Mục 4.1 — **đã thay** bằng lần 2 |
| 11/11 | Quy tắc tham số dùng chung (KhanhDQ) | Tham số nhiều model cùng có → cùng một giá trị. Tune lần 2 (mục 4.2) — **giá trị đang dùng** |

## 2. Chọn model: thử khả năng các regressor của CapyMOA (10/11/2026)

Dữ liệu giả lập (21 feature, nhiễu Student-t), không dùng dữ liệu vàng. Quy trình giống ba pipeline: pretrain 1.500
mẫu → chụp bản sao đóng băng (P1) → bản gốc học tiếp 500 mẫu (P2) → kiểm tra.

| Model | Bản sao đứng yên | Học online đổi dự báo | Chạy lại y hệt | ms / lần học | Kết luận |
|---|---|---|---|---|---|
| SGDRegressor | ✔ | ✔ | ✔ | 0,21 | **Chọn** (M-SGD, loss Huber) |
| PassiveAggressiveRegressor | ✔ | ✔ | ✔ | 0,21 | **Chọn** (M-PA) |
| AdaptiveRandomForestRegressor | ✔ | ✔ | ✔ | 0,044 | **Chọn** (M-ARF) |
| StreamingGradientBoostedRegression | ✔ | ✔ | ✔ | 0,56 | **Chọn** (M-SGBR) |
| FIMTDD | ✔ | ✔ | ✔ | 0,015 | Dùng được, không chọn |
| ShrubsRegressor | ✔ | ✔ | ✔ | 2,2 | Chậm, không chọn |
| KNNRegressor | ✔ | ✔ | ✔ | 0,007 | Không thuộc họ hồi quy / cây |
| ORTO, StochasticGradientTree | ✔ | ✘ (500 mẫu không đổi gì) | ✔ | — | Loại |
| SOKNL | ✘ (bản sao vẫn đổi) | ✔ | ✔ | — | Loại: không làm được P1 / ảnh chụp D5 |

Thử thêm với cấu hình tắt drift nội bộ (ARF `disable_drift_detection`, `disable_background_learner`; FIMTDD ngưỡng
Page-Hinkley 10⁹; bước học lá cố định): cả 4 model vẫn đạt đủ ba kiểm tra, và "học mẫu mới m lần" có làm đổi dự báo.

## 3. Ngưỡng bộ phát hiện drift — giả lập (11/11/2026)

Lệnh: `python -m final.experiment.calibrate_detectors` → `config/detectors.yaml`, bảng ở `results/calibration/`.
Không đọc dữ liệu vàng. 100 dòng giả lập Student-t(4) dài 4.487 phiên; dịch / đổi tại phiên 2.000; khởi động 200 phiên.

**Drift trung bình lợi suất** (Page-Hinkley hai phía trên lợi suất chia σ20, δ = 0,05). Quy tắc chốt trước: ngưỡng
nhỏ nhất có báo động lạc ≤ 5%.

| Ngưỡng λ | Báo động lạc | Phát hiện dịch 0,1σ | 0,2σ | 0,3σ | Trễ trung vị 0,2σ (phiên) |
|---|---|---|---|---|---|
| 10 | 29% | 24% | 70% | 67% | 772 |
| 20 | 15% | 25% | 83% | 78% | 870 |
| 30 | 12% | 14% | 89% | 91% | 976 |
| **40** | **5%** | 11% | 92% | 96% | 1.093 |
| 60 | 0% | 5% | 83% | 100% | 1.304 |
| 80 | 0% | 2% | 70% | 100% | 1.398 |

→ **λ = 40.** Đổi trung bình nhỏ chỉ phát hiện được sau hàng nghìn phiên — đúng như protocol mục 3.6 dự kiến.

**Bộ phát hiện giữ nguyên từ code cũ** (kiểm lại, không chọn lại):

| Bộ phát hiện | Báo động lạc | Phát hiện độ biến động ×2 | Trễ trung vị |
|---|---|---|---|
| Quan hệ: ADWIN (δ 0,05) + Page-Hinkley (δ 0,005, λ 25) trên \|sai số\| | 0% | 100% | 79 phiên |
| Độ biến động: ADWIN (δ 0,05) trên \|lợi suất\| | 0% | 100% | 47 phiên |

## 4. Tune trên 2003–2008 (D3)

Lệnh: `python -m final.experiment.tune` → `config/tuned.yaml`, bảng ở `results/tuning/`. Học 2003–2006 (965 phiên),
thi thử 2007–2008 (504 phiên), chạy đúng như thật bằng `runner.run`. Hình dạng chọn theo MAE của P1, tốc độ theo MAE
của P2, k/m/N theo MAE của P3; chênh < 0,1% lấy bộ đứng trước trong lưới. MAE ở mục này là của đoạn thi thử
2007–2008, **không phải kết quả thử nghiệm**.

### 4.1 Lần 1 — mỗi model tune riêng mọi tham số (đã thay)

| Model | Giá trị | k / m / N |
|---|---|---|
| M-SGD | δ 1,35; α 1e-4; 10 vòng; η 1e-4; không Polyak | 1 / 3 / 50 |
| M-PA | ε 1,0; 5 vòng; C 0,001; Polyak 0,95 | 1 / 3 / 50 |
| M-ARF | 30 cây; grace 200; λ 6; bước học lá 0,02 | 4 / 3 / 50 |
| M-SGBR | 10 vòng boosting; grace 200; learning rate 1,0 | 2 / 2 / 100 |

Vấn đề: tham số mà nhiều model cùng có lại mang giá trị khác nhau (k/m/N, số vòng pretrain, Polyak). KhanhDQ yêu cầu
các model phải cùng bộ siêu tham số, trừ tham số riêng chỉ model đó có → tune lại (4.2).

### 4.2 Lần 2 — tham số dùng chung (đang dùng)

Tham số nhiều model cùng có chọn **một giá trị chung**: điểm của mỗi giá trị = trung bình qua các model của
MAE / MAE nhỏ nhất của chính model đó (mỗi model tự chọn tham số riêng tốt nhất ứng với giá trị chung đó).

| Nhóm | Tham số | Giá trị | Điểm nhóm (1 = tốt nhất) |
|---|---|---|---|
| Chung 4 model | k / m / N | **2 / 2 / 50** | 1,0020 (tốt nhất 4/3/50: 1,0018 — chênh < 0,1%, lấy bộ đứng trước) |
| Chung M-SGD, M-PA | Số vòng pretrain | **5** | 1,0003 (10 vòng: 1,0017; 20 vòng: 1,0024) |
| Chung M-SGD, M-PA | Polyak | **0,95** | 1,0000 (không Polyak: 1,0018) |
| Chung M-ARF, M-SGBR | Grace period; split confidence | **200; 0,01** | 1,0000 (grace 50: 1,0122) |
| Riêng M-SGD | δ; α; η | 1,35; 1e-4; 1e-4 | |
| Riêng M-PA | ε; C | 1,0; 0,001 | |
| Riêng M-ARF | Số cây; λ; bước học lá | 30; 6; 0,02 | |
| Riêng M-SGBR | Vòng boosting; learning rate | 10; 1,0 | |

MAE thi thử 2007–2008 với bộ đã chọn (tham khảo, không phải kết quả):

| Model | P1 | P2 | P3 (k/m/N chung) |
|---|---|---|---|
| M-SGD | 0,011135 | 0,011120 | 0,011128 |
| M-PA | 0,011292 | 0,011205 | 0,011237 |
| M-ARF | 0,011102 | 0,011143 | 0,011147 |
| M-SGBR | 0,011669 | 0,011749 | 0,011701 |

Ghi nhận khi tune: bước học ở lá của M-ARF (0,02 hay 0,005) không làm đổi dự báo nào trên 2007–2008; trên đoạn thi
thử ngắn, P3 chỉ xác nhận rất ít drift (khởi động 200 phiên), nên m và N gần như không phân biệt được.

## 5. Kiểm tra trước khi chạy (protocol mục 6.3)

`python -m pytest final/tests -p no:faulthandler` → **36/36 đạt** (10 test feature + 26 test thử nghiệm), chỉ dùng
dữ liệu đến hết 2008:

- suy biến: P3 với k = 0, tắt phản ứng drift ≡ P2 (cả 4 model); P1 ≡ model chỉ pretrain; ba pipeline trùng ở phiên đầu;
- có lớp continual thì P3 khác P2, có xác nhận drift, số lời gọi `train` nhiều hơn;
- chống rò rỉ: đổi nhãn tương lai không đổi dự báo quá khứ; đổi nhãn phiên đề thi không đổi dự báo nào; bộ chuẩn
  hoá chỉ dùng đoạn trước test;
- pretrain theo lô = học từng mẫu (sai khác ≤ 1e-12); drift nội bộ của cây đã tắt; cùng seed chạy lại y hệt;
- quy ước thước đo (DA bỏ y = 0, ŷ = 0 tính sai; Holm; dấu của Diebold–Mariano).

Chạy thử toàn bộ đường `run.py` → `evaluate.py` trên thiết kế tune (dữ liệu ≤ 2008, ghi ra thư mục tạm): đủ file, chặn
ghi đè hoạt động, số lời gọi `train` khớp tính tay (ví dụ M-ARF lần 1: 454 phiên học × (1 + 4) + 100 = 2.370).

## 6. Vấn đề phát sinh và cách xử lý

| Vấn đề | Xử lý |
|---|---|
| scikit-learn không nhận η = 0 nên không làm được test suy biến "P2 với η = 0 ≡ P1" | Thay bằng so P1 với model chỉ pretrain (protocol mục 6.3) |
| Sự kiện Lehman 15/09/2008 (D9, thiết kế B) nằm trong đoạn pretrain của P3 | Bảng D9 ghi riêng là "trước đoạn online", không tính bỏ sót |
| `.gitignore` gốc bỏ qua mọi `*.csv` → bảng giả lập / tune không vào git | Thêm ngoại lệ `!final/results/**/*.csv` ở `module-3/.gitignore` |
| Bộ phát hiện drift trung bình cần thang không phụ thuộc độ biến động | Chạy trên lợi suất chia σ20 (kẹp ±5), không trên lợi suất thô |

## 7. Chạy đoạn test (11/11/2026, chạy một lần)

Code tại commit `07a6dec` (cây `final/` sạch, `run_info.json` của mỗi lượt ghi `git_dirty: false`). Lệnh:

```
python -m final.experiment.run --design A --retrain          # 4 model, seed 1 + offline train lại mỗi 63 phiên
python -m final.experiment.run --design B                     # rồi S2012, S2016, S2020 (seed 1)
python -m final.experiment.run --design A --seeds 2 3 4 5
python -m final.experiment.evaluate --design A                # và B, S2012, S2016, S2020
```

Không có lỗi, không lượt nào chạy lại. Bảng đầy đủ: `results/<thiết kế>/summary/`. Đơn vị MAE / RMSE: % lợi suất log
theo ngày.

### 7.1 Thiết kế A (kết quả chính) — test 02/01/2009 → 05/11/2026, 4.487 phiên, seed 1

| Model | MAE P1 | MAE P2 | MAE P3 | RMSE P1 / P2 / P3 | DA P1 / P2 / P3 (%) |
|---|---|---|---|---|---|
| M-SGD | 0,7767 | **0,7761** | 0,7775 | 1,1107 / 1,1105 / 1,1118 | 52,4 / 53,0 / 52,8 |
| M-PA | 0,7870 | **0,7841** | 0,7859 | 1,1233 / 1,1208 / 1,1217 | 52,2 / 51,9 / 52,2 |
| M-ARF | **0,7816** | 0,7818 | 0,7842 | 1,1138 / 1,1167 / 1,1195 | 51,8 / 52,6 / 51,7 |
| M-SGBR | 0,8261 | **0,8246** | 0,8287 | 1,1649 / 1,1737 / 1,1783 | 51,2 / 50,1 / 50,3 |

Kiểm định theo cặp (Diebold–Mariano trên |e| cho MAE; Holm trên 12 so sánh):

| Model | P2 vs P1: ΔMAE (p thô → Holm) | P3 vs P2 | P3 vs P1 |
|---|---|---|---|
| M-SGD | −0,07% (0,058 → 0,63) | +0,17% (0,019 → 0,23) | +0,10% (0,15 → 1) |
| M-PA | −0,36% (0,076 → 0,75) | +0,23% (0,26 → 1) | −0,14% (0,55 → 1) |
| M-ARF | +0,02% (0,93 → 1) | +0,31% (0,21 → 1) | +0,33% (0,24 → 1) |
| M-SGBR | −0,17% (0,83 → 1) | +0,49% (0,43 → 1) | +0,32% (0,70 → 1) |

- **Online thuần (P2) so với offline (P1):** MAE thấp hơn ở 3/4 model (SGD, PA, SGBR), cao hơn rất ít ở ARF; mọi chênh
  lệch < 0,4% và **không cặp nào có ý nghĩa sau Holm**. MSE và DA cũng không cặp nào có ý nghĩa.
- **Online + continual (P3) so với online thuần (P2):** P3 **kém hơn ở cả 4 model** (+0,17% đến +0,49% MAE), nhất quán
  về chiều nhưng không có ý nghĩa sau Holm.
- **DA:** 50–53%, sát mức luôn đoán "tăng" (52,7%). Pesaran–Timmermann chỉ có M-ARF P2 có p thô < 0,05 (p = 0,006).
- **Bỏ phiên roll GC=F** (D12-1): MAE giảm đều ~0,008 điểm ở mọi pipeline, thứ tự giữa các pipeline không đổi.
- **5 seed** (mục 5.5): độ lệch chuẩn MAE qua seed ≤ 0,012 điểm (lớn nhất SGBR P1); trung bình qua 5 seed: SGD
  0,7767 / 0,7761 / 0,7767, PA 0,7870 / 0,7841 / 0,7881, ARF 0,7807 / 0,7819 / 0,7846, SGBR 0,8285 / 0,8206 / 0,8281
  (P1 / P2 / P3) — P2 tốt nhất ở SGD, PA, SGBR; P3 không tốt hơn P2 ở model nào.
- **Offline train lại mỗi 63 phiên** (D12-2): MAE ≈ P2 ở SGD (0,7761 vs 0,7761), PA (0,7842 vs 0,7841), tốt hơn P1 / P2
  rất ít ở ARF; kém hơn ở SGBR (0,8363, DM so với P2 p = 0,045). Không cặp nào có ý nghĩa sau hiệu chỉnh.
- **Theo chế độ** (D8): P2 tốt hơn P1 ở đa số chế độ với SGD và PA; ở chế độ 5 (sốc COVID, ~45 phiên) P1 tốt nhất với
  cả 4 model (P2 kém hơn P1: SGD +0,4%, PA +3,7%, ARF +1,4%, SGBR +12,7%).
- **Quên** (D5, MAE ảnh chụp cuối − ảnh chụp cuối chế độ đó, trung bình 7 chế độ, đơn vị 1e-4): P2 −0,19 / +0,01 /
  −1,39 / +0,09 và P3 −0,39 / −1,30 / +1,02 / −3,84 (SGD / PA / ARF / SGBR) — rất nhỏ so với MAE (~78e-4), không có chiều
  nhất quán. P1 = 0 theo định nghĩa.
- **Thiệt hại quanh sự kiện** (MAE 60 phiên sau / 250 phiên trước): ×1,9–2,2 (2011, 2013), ×2,35–2,5 (COVID 2020),
  ×1,04–1,23 (2022, 2024); ba pipeline gần như như nhau.

### 7.2 Drift P3 tự phát hiện (D9, thiết kế A)

| Model | Mốc phát hiện (loại) | Trúng sự kiện | Bỏ sót | Báo động lạc |
|---|---|---|---|---|
| M-SGD, M-PA | 26/10/2011 (quan hệ + độ biến động), 24/04/2020 (quan hệ + độ biến động), 28/05/2025 (quan hệ + độ biến động), 02/04/2026 (quan hệ) | 06/09/2011 (trễ 36 phiên), 09/03/2020 (trễ 33 phiên) | 12/04/2013, 16/03/2022, 01/03/2024 | 2 |
| M-ARF, M-SGBR | 26/10/2011, 24/04/2020 (quan hệ + độ biến động), 28/05/2025 (độ biến động) | như trên | như trên | 1 |

**Bộ phát hiện drift trung bình lợi suất không báo lần nào** (đúng như giả lập dự báo: cần hàng nghìn phiên). Bộ "quan
hệ" gần như trùng bộ "độ biến động" vì dự báo lợi suất ngày rất nhỏ so với lợi suất thật, nên |sai số| ≈ |lợi suất|
— drift mà P3 thấy thực chất là đổi độ biến động, và giống nhau ở mọi model.

### 7.3 Thiết kế B và các mốc chia (độ vững, seed 1)

| Thiết kế (số phiên test) | Model có cặp ý nghĩa sau Holm (MAE) | Chiều P2 vs P1 (4 model) | Chiều P3 vs P2 (4 model) |
|---|---|---|---|
| B: 2024–2026 (716) | Không | P2 tốt hơn ở PA, ARF, SGBR; kém hơn ở SGD | P3 kém hơn ở SGD, PA, ARF; tốt hơn ở SGBR |
| S2012: 2013–2026 (3.481) | PA P2 < P1 (−0,87%, p Holm 0,023); SGBR P2 < P1 (−4,3%, 0,002), P3 < P1 (−4,6%, 0,0003) | P2 tốt hơn ở SGD, PA, SGBR | P3 kém hơn ở SGD, PA, ARF |
| S2016: 2017–2026 (2.475) | SGBR P2 < P1 (−8,5%), P3 < P1 (−8,7%), p Holm < 0,0001 | P2 tốt hơn hoặc bằng ở cả 4 | Lẫn lộn (±0,7%) |
| S2020: 2021–2026 (1.469) | SGBR P2 < P1 (−5,3%, 0,026), P3 < P1 (−5,9%, 0,011) | P2 kém hơn rất ít ở SGD, PA; tốt hơn ở SGBR | P3 kém hơn ở 3/4 |

Khi pretrain dài hơn (đến 2012 / 2016 / 2020), **P1 của SGBR kém hẳn** (MAE cao hơn P2 4–9%) — boosting cây học trên
nhiều năm rồi đóng băng thì hỏng nặng; học online sửa được phần lớn. Với ba model còn lại, chênh lệch vẫn < 1%.

### 7.4 Tóm tắt (mô tả, không có giả thuyết — D2)

1. Trên 17 năm (thiết kế A), **học online không làm sai số khác offline một cách có ý nghĩa** ở cả 4 model; chiều
   chênh lệch nghiêng về online ở 3/4 model nhưng nhỏ (≤ 0,36% MAE).
2. **Lớp continual (replay + phản ứng drift) không cải thiện thêm** — P3 kém P2 ở cả 4 model trong thiết kế A (nhỏ,
   không có ý nghĩa), và không giảm quên một cách nhất quán.
3. Ngoại lệ rõ nhất là **SGBR với pretrain dài**: offline đóng băng kém hơn online 4–9% MAE, có ý nghĩa sau Holm.
4. P3 tự phát hiện 3–4 lần drift trong 17 năm, trúng 2/5 sự kiện (2011, 2020), chủ yếu là đổi độ biến động; không phát
   hiện được đổi trung bình lợi suất.
5. Kết quả khớp kỳ vọng từ code cũ (mục 7 protocol): online ≥ offline một chút, continual ≈ hoặc kém online.

### 7.5 Bổ sung (11/11/2026): đủ 4 thước đo DA, MSE, MAE, RMSE

Mục 7.1–7.4 nói chủ yếu theo MAE (thước đo chính, D1). Protocol mục 4.1 yêu cầu báo cáo đủ bốn thước đo và chỉ ra khi
chúng mâu thuẫn — mục này bổ sung. Bảng sinh bởi `python -m final.experiment.report` (`results/summary_tables.md`,
có thêm ba mốc chia); `pairs.csv` thêm cột ΔRMSE, các số khác không đổi. RMSE xếp hạng giống MSE nên dùng chung kiểm
định Diebold–Mariano của MSE.

**Chiều chênh lệch** — số model (trên 4) mà pipeline đứng trước tốt hơn, theo từng thước đo:

| Thiết kế | Cặp | DA tốt hơn | MSE / RMSE tốt hơn | MAE tốt hơn | Có ý nghĩa sau Holm (p < 0,05) |
|---|---|---|---|---|---|
| A | P2 vs P1 | 2/4 | 2/4 | 3/4 | không |
| A | P3 vs P2 | 2/4 | 0/4 | 0/4 | không |
| A | P3 vs P1 | 2/4 | 1/4 | 1/4 | không |
| B | P2 vs P1 | 4/4 | 1/4 | 3/4 | không |
| B | P3 vs P2 | 2/4 | 1/4 | 1/4 | không |
| B | P3 vs P1 | 4/4 | 1/4 | 2/4 | không |
| S2012 | P2 vs P1 | 4/4 | 3/4 | 3/4 | PA (MAE), SGBR (MAE) |
| S2012 | P3 vs P2 | 1/4 | 1/4 | 1/4 | không |
| S2012 | P3 vs P1 | 3/4 | 2/4 | 3/4 | SGBR (MSE), SGBR (MAE) |
| S2016 | P2 vs P1 | 3/4 | 4/4 | 4/4 | SGBR (MSE), SGBR (MAE) |
| S2016 | P3 vs P2 | 2/4 | 1/4 | 2/4 | không |
| S2016 | P3 vs P1 | 4/4 | 2/4 | 3/4 | SGBR (MSE), SGBR (MAE) |
| S2020 | P2 vs P1 | 3/4 | 1/4 | 2/4 | SGBR (MAE) |
| S2020 | P3 vs P2 | 2/4 | 1/4 | 1/4 | không |
| S2020 | P3 vs P1 | 2/4 | 1/4 | 1/4 | SGBR (MSE), SGBR (MAE) |

#### Thiết kế A (2009–2026)

**Thiết kế A (2009–2026)** — 4487 phiên (DA trên 4469 phiên y ≠ 0). DA %, MSE %², MAE và RMSE %.

| Model | Pipeline | DA | MSE | MAE | RMSE | Pesaran–Timmermann p |
|---|---|---|---|---|---|---|
| SGD | P1 | 52,38 | 1,2336 | 0,7767 | 1,1107 | 0,363 |
| SGD | P2 | 52,96 | 1,2333 | 0,7761 | 1,1105 | 0,095 |
| SGD | P3 | 52,83 | 1,2360 | 0,7775 | 1,1118 | 0,149 |
| PA | P1 | 52,16 | 1,2619 | 0,7870 | 1,1233 | 0,139 |
| PA | P2 | 51,89 | 1,2562 | 0,7841 | 1,1208 | 0,217 |
| PA | P3 | 52,23 | 1,2583 | 0,7859 | 1,1217 | 0,172 |
| ARF | P1 | 51,85 | 1,2405 | 0,7816 | 1,1138 | 0,105 |
| ARF | P2 | 52,56 | 1,2471 | 0,7818 | 1,1167 | 0,006 |
| ARF | P3 | 51,71 | 1,2532 | 0,7842 | 1,1195 | 0,183 |
| SGBR | P1 | 51,22 | 1,3569 | 0,8261 | 1,1649 | 0,911 |
| SGBR | P2 | 50,15 | 1,3777 | 0,8246 | 1,1737 | 0,609 |
| SGBR | P3 | 50,30 | 1,3884 | 0,8287 | 1,1783 | 0,633 |

| Model | Cặp | ΔDA (điểm %) · McNemar p thô → Holm | ΔMSE % · DM p thô → Holm | ΔMAE % · DM p thô → Holm | ΔRMSE % |
|---|---|---|---|---|---|
| SGD | P2 vs P1 | 0,58 · 0,105 → 1,000 | -0,02 · 0,775 → 1,000 | -0,07 · 0,058 → 0,635 | -0,01 |
| SGD | P3 vs P2 | -0,13 · 0,752 → 1,000 | 0,22 · 0,184 → 1,000 | 0,17 · 0,019 → 0,232 | 0,11 |
| SGD | P3 vs P1 | 0,45 · 0,266 → 1,000 | 0,19 · 0,132 → 1,000 | 0,10 · 0,150 → 1,000 | 0,10 |
| PA | P2 vs P1 | -0,27 · 0,701 → 1,000 | -0,45 · 0,201 → 1,000 | -0,36 · 0,075 → 0,755 | -0,23 |
| PA | P3 vs P2 | 0,34 · 0,628 → 1,000 | 0,17 · 0,765 → 1,000 | 0,23 · 0,263 → 1,000 | 0,08 |
| PA | P3 vs P1 | 0,07 · 0,944 → 1,000 | -0,28 · 0,634 → 1,000 | -0,13 · 0,548 → 1,000 | -0,14 |
| ARF | P2 vs P1 | 0,72 · 0,474 → 1,000 | 0,53 · 0,251 → 1,000 | 0,02 · 0,933 → 1,000 | 0,27 |
| ARF | P3 vs P2 | -0,85 · 0,346 → 1,000 | 0,49 · 0,210 → 1,000 | 0,31 · 0,211 → 1,000 | 0,25 |
| ARF | P3 vs P1 | -0,13 · 0,903 → 1,000 | 1,03 · 0,037 → 0,442 | 0,33 · 0,239 → 1,000 | 0,51 |
| SGBR | P2 vs P1 | -1,07 · 0,301 → 1,000 | 1,53 · 0,394 → 1,000 | -0,17 · 0,832 → 1,000 | 0,76 |
| SGBR | P3 vs P2 | 0,16 · 0,883 → 1,000 | 0,78 · 0,549 → 1,000 | 0,49 · 0,435 → 1,000 | 0,39 |
| SGBR | P3 vs P1 | -0,92 · 0,364 → 1,000 | 2,32 · 0,217 → 1,000 | 0,32 · 0,697 → 1,000 | 1,15 |

#### Thiết kế B (2024–2026)

**Thiết kế B (2024–2026)** — 716 phiên (DA trên 714 phiên y ≠ 0). DA %, MSE %², MAE và RMSE %.

| Model | Pipeline | DA | MSE | MAE | RMSE | Pesaran–Timmermann p |
|---|---|---|---|---|---|---|
| SGD | P1 | 54,76 | 1,9594 | 0,9922 | 1,3998 | 0,233 |
| SGD | P2 | 55,46 | 1,9661 | 0,9937 | 1,4022 | 0,222 |
| SGD | P3 | 56,44 | 1,9693 | 0,9943 | 1,4033 | 0,057 |
| PA | P1 | 53,08 | 1,9698 | 0,9964 | 1,4035 | 0,114 |
| PA | P2 | 55,32 | 1,9826 | 0,9927 | 1,4080 | 0,071 |
| PA | P3 | 53,78 | 1,9971 | 0,9975 | 1,4132 | 0,752 |
| ARF | P1 | 50,70 | 2,0083 | 1,0032 | 1,4172 | 0,780 |
| ARF | P2 | 53,78 | 1,9798 | 0,9966 | 1,4071 | 0,287 |
| ARF | P3 | 52,80 | 1,9939 | 1,0017 | 1,4120 | 0,315 |
| SGBR | P1 | 48,04 | 2,0699 | 1,0472 | 1,4387 | 0,912 |
| SGBR | P2 | 52,66 | 2,2010 | 1,0443 | 1,4836 | 0,247 |
| SGBR | P3 | 53,64 | 2,0812 | 1,0300 | 1,4426 | 0,131 |

| Model | Cặp | ΔDA (điểm %) · McNemar p thô → Holm | ΔMSE % · DM p thô → Holm | ΔMAE % · DM p thô → Holm | ΔRMSE % |
|---|---|---|---|---|---|
| SGD | P2 vs P1 | 0,70 · 0,649 → 1,000 | 0,34 · 0,161 → 1,000 | 0,15 · 0,358 → 1,000 | 0,17 |
| SGD | P3 vs P2 | 0,98 · 0,494 → 1,000 | 0,16 · 0,662 → 1,000 | 0,06 · 0,803 → 1,000 | 0,08 |
| SGD | P3 vs P1 | 1,68 · 0,266 → 1,000 | 0,51 · 0,268 → 1,000 | 0,21 · 0,481 → 1,000 | 0,25 |
| PA | P2 vs P1 | 2,24 · 0,221 → 1,000 | 0,65 · 0,432 → 1,000 | -0,37 · 0,322 → 1,000 | 0,33 |
| PA | P3 vs P2 | -1,54 · 0,406 → 1,000 | 0,73 · 0,597 → 1,000 | 0,48 · 0,498 → 1,000 | 0,37 |
| PA | P3 vs P1 | 0,70 · 0,800 → 1,000 | 1,39 · 0,328 → 1,000 | 0,11 · 0,899 → 1,000 | 0,69 |
| ARF | P2 vs P1 | 3,08 · 0,141 → 1,000 | -1,42 · 0,067 → 0,804 | -0,65 · 0,209 → 1,000 | -0,71 |
| ARF | P3 vs P2 | -0,98 · 0,705 → 1,000 | 0,71 · 0,569 → 1,000 | 0,51 · 0,393 → 1,000 | 0,35 |
| ARF | P3 vs P1 | 2,10 · 0,436 → 1,000 | -0,72 · 0,557 → 1,000 | -0,14 · 0,834 → 1,000 | -0,36 |
| SGBR | P2 vs P1 | 4,62 · 0,066 → 0,724 | 6,33 · 0,110 → 1,000 | -0,27 · 0,877 → 1,000 | 3,12 |
| SGBR | P3 vs P2 | 0,98 · 0,715 → 1,000 | -5,45 · 0,076 → 0,838 | -1,38 · 0,406 → 1,000 | -2,76 |
| SGBR | P3 vs P1 | 5,60 · 0,042 → 0,510 | 0,54 · 0,875 → 1,000 | -1,64 · 0,363 → 1,000 | 0,27 |

### 7.6 Đọc lại kết quả theo đủ 4 thước đo

1. **Thiết kế A:**
   - P2 vs P1: các thước đo **không cùng chiều** — MAE nghiêng về online (3/4 model), MSE / RMSE và DA chia đôi (2/4).
     Mọi chênh lệch: MAE ≤ 0,36%, MSE ≤ 1,5%, DA ≤ 1,1 điểm %; không cặp nào có ý nghĩa sau Holm ở bất kỳ thước đo nào.
   - P3 vs P2: P3 **kém hơn ở cả 4 model theo cả MAE lẫn MSE / RMSE** (MSE +0,2% đến +0,8%); DA chia đôi. Chiều nhất
     quán nhưng không có ý nghĩa.
2. **Thiết kế B — các thước đo mâu thuẫn rõ:**
   - P2 vs P1: **DA nghiêng về online ở cả 4 model** (+0,7 đến +4,6 điểm %), MAE ở 3/4, nhưng **MSE / RMSE nghiêng về
     offline ở 3/4** (SGD, PA, SGBR; SGBR MSE +6,3%). Online đúng chiều hơn và lệch trung bình nhỏ hơn, nhưng sai nặng
     hơn ở vài ngày cực đoan (2026) — đúng trường hợp protocol mục 4.1 dặn phải báo cáo cả hai.
   - P3 vs P1: DA tốt hơn ở 4/4, MSE chỉ 1/4.
   - DA của mọi pipeline (48–56%) chỉ quanh mức luôn đoán "tăng" trong đoạn này (55,6%); Pesaran–Timmermann không
     pipeline nào có ý nghĩa.
   - Không cặp nào có ý nghĩa sau Holm ở bất kỳ thước đo nào (716 phiên).
3. **Mốc chia:** chỗ có ý nghĩa gần như chỉ ở **SGBR**: P3 tốt hơn P1 theo cả MSE lẫn MAE ở cả ba mốc; P2 tốt hơn
   P1 theo MAE ở cả ba mốc (theo MSE chỉ ở S2016). Ngoài ra **PA** ở S2012 (P2 tốt hơn P1 theo MAE). Không có kết quả
   có ý nghĩa nào theo DA.
4. **Kết luận chung không đổi** so với mục 7.4, nhưng phải nói rõ: chiều "online tốt hơn offline" **phụ thuộc thước
   đo** (DA và MAE nghiêng về online, MSE / RMSE thì không), và lớp continual không cải thiện theo thước đo nào.

## 8. Lưu model (11/11/2026)

**Thiếu sót của lần chạy đầu:** mục 7 chỉ lưu dự báo, mốc drift và ma trận MAE; model (trọng số, cây) chỉ nằm trong bộ
nhớ lúc chạy. Đã bổ sung: từ nay `run.py` luôn lưu model, và 36 lượt đã chạy được **trích lại**.

**Cách trích** (`python -m final.experiment.run --design <X> [--seeds ...] --extract-models`, code tại commit `be2fd85`):
chạy lại đúng lượt đó (tất định: cùng code, cùng seed), rồi **so với kết quả đã lưu** — dự báo P1/P2/P3 từng phiên
(sai khác tương đối ≤ 1e-8, tức chỉ do làm tròn khi ghi CSV), mốc và loại drift, ma trận quên. Chỉ khi trùng mới ghi
model; không trùng thì dừng. **36/36 lượt trùng khớp** (A: 4 model × 5 seed; B, S2012, S2016, S2020: 4 model × seed 1).
Đây là trích xuất, không phải chạy lại thử nghiệm: không con số nào ở mục 7 thay đổi.

**Lưu gì** (trong thư mục của mỗi lượt, `results/<thiết kế>/<model>/seed<k>/`):

| File | Nội dung | Có ở |
|---|---|---|
| `models/start.pkl.gz` | Model ngay sau pretrain 2003–2008 — điểm xuất phát chung của P2 và P3 | Mọi lượt |
| `models/p1.pkl.gz`, `p2.pkl.gz`, `p3.pkl.gz` | Model cuối của từng pipeline (sau phiên 05/11/2026; P1 = model đóng băng) | Mọi lượt |
| `models/regime<i>_p2.pkl.gz`, `regime<i>_p3.pkl.gz` | Ảnh chụp cuối mỗi chế độ i = 1..8 (D5) — chính các model đã dùng để tính ma trận quên | Thiết kế A |
| `weights_p2.csv`, `weights_p3.csv` | Trọng số dùng để dự báo ở **từng phiên online** (21 hệ số + `intercept`, 4.487 dòng) | M-SGD, M-PA |

Đọc lại: `final.experiment.models.load_model(path)` → dùng tiếp được `predict(x)`, `train(x, y)`, `clone()`. Đầu vào
`x` là 21 feature đã chuẩn hoá bằng bộ chuẩn hoá đóng băng của thiết kế đó; đầu ra nhân với σ20 để ra lợi suất
(xem `data.prepare`). Định dạng: pickle của JPype (cách lưu của CapyMOA, giữ được phần Java của model cây), nén gzip.

**Dung lượng và git:**

| Model | Mỗi lượt thiết kế A | Tổng 9 lượt | Vào git |
|---|---|---|---|
| M-SGD, M-PA | 84 KB (20 file) | 0,5 MB mỗi model | Có (model + `weights_*.csv`, 53 MB) |
| M-ARF | 216 MB | 1,3 GB | **Không** — chỉ trên máy (`module-3/.gitignore`) |
| M-SGBR | 559 MB | 3,3 GB | **Không** — chỉ trên máy |

Model cây nặng vì cây Hoeffding giữ cả thống kê tách nhánh ở mọi lá. Mất file thì trích lại bằng lệnh trên (mỗi lượt
vài phút, có kiểm tra trùng khớp). Model của bản offline train lại mỗi 63 phiên (D12, 72 model mỗi lượt) không lưu;
tái tạo được bằng `runner.run_offline_retrain`.

**Kiểm tra đọc lại từ đĩa** (thiết kế A, seed 1, cả 4 model):
- `p1.pkl.gz` đọc lại tái tạo đủ 4.487 dự báo P1 đã lưu, lệch lớn nhất 5e-13 đến 5e-12;
- `start.pkl.gz` ≡ `p1.pkl.gz` (thiết kế A: cùng điểm xuất phát); `regime8_p2.pkl.gz` ≡ `p2.pkl.gz` (ảnh chụp chế độ
  cuối chính là model cuối);
- `weights_p2.csv`, `weights_p3.csv` (SGD, PA) nhân với feature tái tạo dự báo P2, P3 đã lưu, lệch lớn nhất 6e-12.

Test tự động: thêm 5 test (lưu → đọc lại dự báo y hệt và học tiếp được, bản gốc không đổi; đường đi trọng số khớp dự
báo) → **41/41 đạt**.

## 9. Đối chiếu: P3 biết trước 8 chế độ D8 (12/11/2026, bổ sung sau kết quả)

**Vì sao:** KhanhDQ muốn xem P3 có khá hơn không nếu lấy đúng 8 chế độ D8 làm mốc drift, thay cho bộ phát hiện. **Chỉ để
đối chiếu:** protocol cấm P3 biết các mốc này (mục 3.6, D8), và mốc D8 được đặt khi đã biết lịch sử, nên đây là P3 "biết
trước" — chặn trên cho phần phát hiện drift, không phải một pipeline dùng được thật. Đoạn test đã dùng ở mục 7 nên mọi
p-value dưới đây chỉ để mô tả; kết luận chính ở mục 7 không đổi.

**Cách làm** (`python -m final.experiment.variants --variant p3_d8 --design A --seeds 1 2 3 4 5`, rồi `--summary`;
code mới: `experiment/variants.py`, lớp `RegimeDrift` trong `continual.py`, cờ `regime_drift` của `runner.run`):

- P3-D8 = P3, nhưng xác nhận drift đúng phiên học đầu tiên của mỗi chế độ mới: 01/09/2011, 04/01/2016, 02/01/2019,
  02/03/2020, 01/05/2020, 03/01/2022, 02/01/2024 (7 lần). Bỏ khởi động 200 / nghỉ 50 phiên, vì chế độ 5 (sốc COVID)
  chỉ có khoảng 40 phiên học: giữ giai đoạn nghỉ thì mất mốc 01/05/2020.
- Mọi thứ khác giữ nguyên, không tune lại: model, siêu tham số, k = 2, m = 2, N = 50, bộ nhớ replay, seed 1–5.
- Mỗi lượt chạy lại cả ba pipeline và **kiểm tra P1, P2 trùng hệt lượt chính** (sai khác tương đối ≤ 1e-8) rồi mới ghi:
  20/20 lượt trùng. Chỉ ghi dự báo P3-D8, mốc drift và ma trận quên (không ghi model). Kết quả ở
  `results/variants/A/` (lượt chạy trong `p3_d8/`; `summary.md` đủ 4 thước đo, thêm cặp P3-D8 vs P1; các CSV).
- Số lời gọi `train` của P3-D8: 12.456 mỗi lượt (P3: 12.267–12.317), tức 7 mốc × 50 phiên tăng tốc, trừ phần chồng nhau
  ở chế độ COVID.
- Test: thêm 3 (drift đúng phiên học đầu tiên của chế độ mới, kể cả khi phiên đầu chế độ là đề thi; P1, P2 không đổi và
  P3 có đúng một drift) → **44/44 đạt**.

**Kết quả** (MAE %, trung bình 5 seed; DM Newey–West trên sai số đã lấy trung bình qua seed, Holm trên 12 so sánh;
trong ngoặc: p Holm và số seed P3-D8 có MAE thấp hơn):

| Model | P2 | P3 | P3-D8 | P3-D8 so với P3 | P3-D8 so với P2 |
|---|---|---|---|---|---|
| M-SGD | 0,7761 | 0,7767 | 0,7766 | −0,01% (1,000; 3/5) | +0,06% (1,000; 0/5) |
| M-PA | 0,7841 | 0,7881 | 0,7876 | −0,06% (1,000; 3/5) | +0,44% (<0,001; 0/5) |
| M-ARF | 0,7819 | 0,7846 | 0,7854 | +0,10% (1,000; 1/5) | +0,44% (0,012; 0/5) |
| M-SGBR | 0,8206 | 0,8281 | 0,8313 | +0,38% (1,000; 2/5) | +1,30% (0,007; 0/5) |

Dự báo 0: MAE 0,7772%.

- **Biết trước mốc không làm P3 khá hơn:** so với P3 tự phát hiện, chênh −0,06% đến +0,38%, không cặp nào có ý nghĩa.
- **Vẫn kém online thuần:** P3-D8 kém P2 ở cả 4 model và cả 5 seed; có ý nghĩa sau Holm ở M-PA, M-ARF, M-SGBR.
- **Ngay sau mốc** (60 phiên sau mỗi lần đổi chế độ, 403 phiên), nơi P3-D8 học mẫu mới gấp đôi: kém P3 0,10–2,12% và
  kém P2 0,15–3,63%; M-SGBR kém nhất.
- **Quên (D5):** không khác đáng kể (phép đo kém nhạy).

**Đọc kết quả:** nút thắt của P3 không phải là phát hiện drift sai lúc: cho biết đúng lúc đổi chế độ cũng không giúp. P3
và P3-D8 kém P2 với mức gần như nhau (P3: +0,07 / +0,50 / +0,35 / +0,92%; P3-D8: +0,06 / +0,44 / +0,44 / +1,30%), khớp
với phép tách cơ chế của vòng thẩm định 11/11/2026: phần gây hại là replay luôn bật, còn phần phản ứng khi drift gần như
trung tính. Chế độ D8 được đặt theo xu hướng giá và bối cảnh vĩ mô; ở mức tín hiệu của lợi suất ngày, đổi chế độ không đi
kèm một thay đổi quan hệ feature → lợi suất mà model học kịp, nên biết trước mốc cũng không có gì để khai thác.

## 10. Đối chiếu: P3 không replay (12/11/2026, bổ sung sau kết quả)

**Vì sao:** mục 9 cho thấy biết trước mốc drift cũng không giúp, nên nghi phần gây hại là replay. KhanhDQ muốn xem P3 ra
sao nếu bỏ replay. **Chỉ để đối chiếu**, như mục 9: kết luận chính ở mục 7 không đổi, p-value chỉ để mô tả.

**Cách làm** (`python -m final.experiment.variants --variant p3_k0 --design A --seeds 1 2 3 4 5`, rồi `--summary`):

- P3 không replay = P3 với k = 0: không ôn mẫu cũ; giữ nguyên bộ phát hiện drift (cùng ngưỡng, khởi động 200, nghỉ 50)
  và phản ứng khi drift (đặt lại Polyak, học mẫu mới 2 lần trong 50 phiên). Không tune lại.
- Code: gộp biến thể của mục 9 và mục này vào `experiment/variants.py` (thay cho `regime_drift.py`). Kết quả P3-D8 được
  chuyển sang `results/variants/A/p3_d8/`, không chạy lại; đường dẫn ở mục 9 đã sửa theo. Bảng chung của cả hai biến
  thể: `results/variants/A/summary.md`.
- Kiểm tra P1, P2 trùng hệt lượt chính: 20/20 lượt. Test: thêm 1 (biến thể chỉ khác P3 chính đúng chỗ đã nêu) →
  **45/45 đạt**.
- Số lời gọi `train` mỗi lượt: 4.189–4.229 (P2: 4.039; P3: 12.267–12.317). Số lần drift 3,0–3,8; mốc trùng hệt P3
  chính ở 1–4/5 seed tuỳ model (dự báo khác thì sai số khác, nên bộ phát hiện có thể báo lệch vài phiên hoặc thêm,
  bớt một lần).

**Kết quả** (MAE %, trung bình 5 seed; DM Newey–West trên sai số đã lấy trung bình qua seed, Holm trên 12 so sánh;
trong ngoặc: p Holm và số seed P3 không replay có MAE thấp hơn):

| Model | P2 | P3 | P3 không replay | so với P3 | so với P2 |
|---|---|---|---|---|---|
| M-SGD | 0,7761 | 0,7767 | 0,7760 | −0,09% (0,605; 5/5) | −0,01% (0,589; 5/5) |
| M-PA | 0,7841 | 0,7881 | 0,7837 | −0,56% (<0,001; 5/5) | −0,06% (0,605; 5/5) |
| M-ARF | 0,7819 | 0,7846 | 0,7818 | −0,37% (0,185; 4/5) | −0,02% (1,000; 3/5) |
| M-SGBR | 0,8206 | 0,8281 | 0,8261 | −0,24% (1,000; 4/5) | +0,68% (0,273; 1/5) |

Dự báo 0: MAE 0,7772%. Đủ 4 thước đo và cặp so với P1: `results/variants/A/summary.md`.

- **Bỏ replay thì P3 khá lên ở cả 4 model** (18/20 lượt có MAE thấp hơn P3; có ý nghĩa sau Holm ở M-PA).
- **Và về ngang online thuần:** với M-SGD, M-PA, M-ARF chênh với P2 chỉ −0,06% đến −0,01%, không có ý nghĩa.
- **Riêng M-SGBR vẫn kém P2 0,68%** (p thô 0,027; sau Holm 0,273; 1/5 seed tốt hơn). Không có Polyak, nên khác biệt
  với P2 chỉ đến từ khoảng 190 lần học lặp mẫu mới sau drift (4.229 − 4.039 lời gọi): với cây, học lặp làm đổi cách
  tách nhánh về sau.

**Đọc kết quả (gộp mục 9–10):** replay là phần gây hại chính của P3; bỏ replay thì P3 gần như trùng online thuần. Phần
phản ứng khi drift (đặt lại Polyak, học tăng tốc) trung tính với M-SGD, M-PA, M-ARF và có hại với M-SGBR; biết trước mốc
chế độ (mục 9) cũng không làm nó có ích. Trên lợi suất vàng ngày, lớp continual không thêm giá trị so với online thuần.

## 11. Bảng tổng hợp 5 pipeline × 5 thiết kế (12/11/2026, bổ sung sau kết quả)

**Vì sao:** KhanhDQ cần một file thể hiện rõ 4 thước đo của 4 model trên từng pipeline ở cả 5 thiết kế, gồm cả hai biến
thể P3 không replay và P3-D8. **Chỉ để đối chiếu**, như mục 9–10.

**Cách làm:**

- Chạy thêm hai biến thể trên B, S2012, S2016, S2020 với seed 1, như lượt chính của các thiết kế này
  (`python -m final.experiment.variants --variant <p3_k0 | p3_d8> --design <X> --seeds 1`): 32 lượt, cả 32 kiểm P1, P2
  trùng hệt lượt chính. Bảng kiểm định từng thiết kế: `results/variants/<X>/summary.md`.
- Script mới `experiment/tables.py` → **`results/metrics_all_pipelines.md`** (kèm `.csv`): tổng quan MAE ở 5 thiết kế;
  từng thiết kế có DA, MSE, MAE, RMSE của 4 model × 5 pipeline, kèm dự báo 0 và trung bình lịch sử; thiết kế A có thêm
  bảng trung bình 5 seed. Số đậm = tốt nhất trong 5 pipeline của model đó.
- Sửa nhỏ `variants.py`: bảng "60 phiên sau mốc D8" bỏ phần không có phiên nào (thiết kế B: đoạn test nằm trọn trong
  chế độ 8). Bảng của thiết kế A không đổi.

**Kết quả** (MAE, seed 1):

- **M-SGD tốt nhất ở cả 5 thiết kế:** A, S2012, S2016 ở P3 không replay; B, S2020 ở P1. Trong cùng thiết kế, các
  pipeline của M-SGD chỉ chênh nhau 0,04–0,34% (không kể P3-D8).
- **Pipeline có MAE thấp nhất trong 20 ô (4 model × 5 thiết kế):** P3 không replay 8 ô, P2 5, P1 4, P3 3, **P3-D8 0**.
- Kiểm định DM (A gộp 5 seed, các thiết kế khác seed 1; Holm trong từng thiết kế):
  - P3 không replay tốt hơn P3 ở 17/20 ô (có ý nghĩa: A, M-PA −0,56%) và ngang P2 (tốt hơn 10/20 ô, không ô nào có
    ý nghĩa);
  - P3-D8 không tốt hơn P2 ở ô nào (kém có ý nghĩa: A ở M-PA, M-ARF, M-SGBR) và tốt hơn P3 ở 4/20 ô, không có ý nghĩa.
- Mốc ngây thơ: M-SGD chênh với trung bình lịch sử từ −0,4% đến +0,04%; không model nào hơn rõ rệt các mốc ngây thơ.

**Đọc kết quả:** kết luận của mục 9–10 đúng ở cả 5 thiết kế: bỏ replay thì P3 về ngang online thuần; biết trước mốc chế
độ không giúp; M-SGD tốt nhất trong 4 model nhưng không hơn rõ rệt các cách dự báo ngây thơ.

## 12. Xếp hạng gộp và chốt mô hình (12/11/2026)

- Thêm vào `results/metrics_all_pipelines.md` (sinh bởi `experiment/tables.py`) phần **Kết luận** và **bảng xếp hạng gộp
  20 tổ hợp model × pipeline**: hạng trong từng thiết kế rồi lấy trung bình qua 5 thiết kế (seed 1), kèm mức chênh so
  với trung bình lịch sử. Số liệu xếp hạng: `results/metrics_all_pipelines_ranking.csv`.
- **Chốt (KhanhDQ, 12/11/2026):**
  - **Mô hình tốt nhất: M-SGD.** MAE thấp nhất ở 5/5 thiết kế, chiếm 5 hạng đầu bảng xếp hạng gộp; M-SGBR chiếm 5
    hạng cuối.
  - **Tổ hợp tốt nhất: M-SGD + P2 (online thuần).** Tốt nhất trong ba pipeline chốt trước theo hạng trung bình của 4
    thước đo (2,9; P1: 3,2) và hơn trung bình lịch sử ở 4/5 thiết kế. M-SGD + P3 không replay đứng hạng 1 theo số nhưng
    là biến thể làm sau khi đã có kết quả.
  - **Demo dùng M-SGD + P3.** Đề tài là online + continual learning nên demo cần đủ lớp continual (phát hiện drift,
    replay, phản ứng khi drift). Đây không phải tổ hợp tốt nhất.

## 13. Dự báo hằng ngày cho demo và bàn giao (12/11/2026, không thuộc protocol)

Phần nghiên cứu đã xong; tích hợp vào hệ thống giao cho M1, M2. Để M1 có dự báo của M-SGD + P3 mà không phải tự
dựng lại phần học online (chuẩn hoá đóng băng, chia σ20, trễ nhãn, replay, bộ phát hiện drift), M3 thêm
`final/experiment/forecast.py`:

- Dựng lại đúng lượt chạy thiết kế B (chuẩn hoá và P1 chốt trên 2003–2023; P2/P3 pretrain 2003–2008 rồi học
  online liên tục, không có phiên đề thi) trên dữ liệu sống, rồi dự báo phiên cuối (chưa có nhãn) cho phiên kế
  tiếp.
- **Học tăng dần (bổ sung 27/11/2026).** Sau mỗi lần chạy, toàn bộ trạng thái được lưu vào
  `final/data/processed/forecast_state.pkl.gz`: model P1, P2, P3, bộ nhớ replay, bộ phát hiện drift (cả phần Java
  của MOA), bộ sinh số ngẫu nhiên, bộ chuẩn hoá, các dự báo đã đưa ra. Hôm sau nạp lại, học nhãn vừa biết của
  phiên trước rồi dự báo phiên mới: ngày thường là 1 phiên (P3 học 1 mẫu mới, ôn 2 mẫu cũ). Dựng lại từ 2003
  khi chưa có trạng thái, khi đổi cấu hình hay phiên bản thư viện, khi các phiên cũ trong dữ liệu đổi, hoặc khi
  gọi `--rebuild`. Test: dựng ở 30/06/2025, rồi học tăng dần 1, 1, 1 phiên và học bù 4 phiên — dự báo P1, P2, P3
  và các mốc drift trùng hệt lượt B liền mạch đã lưu; chạy lại cùng ngày không học thêm. Trên dữ liệu sống:
  dựng lần đầu 4.500 phiên; lần nạp lại mất khoảng 2 giây so với khoảng 16 giây khi dựng lại.
- Kiểm tra (`final/tests/test_forecast.py`, 6 test): cắt snapshot ở phiên 30/06/2025 và xoá nhãn của nó thì dự báo
  P1, P2, P3 trùng hệt lượt B đã lưu ở phiên đó; đường dự báo từ 2024 và 3 lần drift trước đó cũng trùng. Đây là
  kiểm tra kỹ thuật (chạy lại tất định rồi so, như `run --extract-models`), không dùng để ra quyết định nào.
- Đầu ra `final/data/processed/forecast_latest.json` (+ `forecast_log.csv`), không vào git; `run_daily_update.bat`
  chạy bước này ngay sau khi cập nhật dữ liệu. Các trường JSON và đề xuất endpoint cho M1: mục M3 trong
  `experiments/docs/CONCEPT_module2.md`.
- Lần chạy đầu trên dữ liệu sống (as_of 10/11/2026): P3 dự báo log return +0,00175 (P2 +0,00103); drift gần nhất
  03/06/2025 (relation + volatility), P3 không còn ở giai đoạn thích nghi sau drift.

## 14. Đối chiếu: offline truyền thống theo lô (27/11/2026, bổ sung sau kết quả)

**Lý do.** P1 của protocol là chính model online pretrain từng mẫu rồi đóng băng (mục 3 của protocol: "một thuật toán
từ pretrain đến online"), nên không phải offline truyền thống. Với M-SGD, 5 vòng SGD bước 1e-4 chưa hội tụ: hàm mục
tiêu 0,4993 so với 0,4945 của nghiệm theo lô, ‖w‖ nhỏ hơn khoảng 4,6 lần. Câu hỏi: nếu P1 là model theo lô chuẩn thì
kết luận "online ≈ offline" có đổi không? Phân tích làm sau khi đã có kết quả (L10), chỉ để đối chiếu.

**Cách làm** (`final/experiment/offline_batch.py`, 12 test trong `final/tests/test_offline_batch.py`):

- Bản theo lô của 4 model:
  - M-SGD → `BatchHuber`: tối ưu theo lô đúng hàm mục tiêu của SGDRegressor (Huber δ = 1,35 + α/2·‖w‖²), L-BFGS tới
    hội tụ. Bản `HuberRegressor` của scikit-learn đã bị bỏ, vì nó dừng theo ngưỡng tương đối của hàm mục tiêu: đổi
    hẳn nhãn của một phiên mà nghiệm không đổi, tức chưa hội tụ thật;
  - M-PA → `LinearSVR` (loss ε-insensitive, ε = 1,0);
  - M-ARF → `RandomForestRegressor` (30 cây, 60% feature);
  - M-SGBR → `GradientBoostingRegressor` (75% feature).
- Dữ liệu giữ như lượt chính: cùng feature chuẩn hoá đóng băng, cùng nhãn y/σ20, cùng phiên test.
- Train **một lần** trên đúng cửa sổ của P1 (A: 2003–2008, B: 2003–2023, S20xx: 2003–20xx) rồi đóng băng.
- Tune theo D3: học 2003–2006, chấm 2007–2008, quy tắc hoà 0,1%. Lưới lần đầu cho cả 4 model chọn đúng mép phạt mạnh
  nhất, nên đã nới lưới về phía đơn giản. Việc nới làm trước khi xem kết quả test.
- Kiểm độ nhạy: thêm cột bỏ quy tắc hoà, lấy bộ có MAE tune nhỏ nhất.
- Kiểm định: DM với Newey–West trên |e|, Holm trên 4 model × 4 phép so trong từng thiết kế.

**Kết quả** (`results/offline_batch/summary.md`):

- Tune chọn phạt rất mạnh ở cả 4 model: Huber alpha = 1.000 (MAE nhỏ nhất ở 3); SVR C = 1e-5; RF lá ≥ 50% số mẫu; GB 10 vòng, độ sâu 1,
  tốc độ học 0,002. Bản theo lô **gần như dự báo hằng số**: độ lệch chuẩn của dự báo 0,015–0,044%, trong khi độ lệch
  chuẩn lợi suất là 1,11%.
- MAE thiết kế A (seed 1): P1-lô SGD 0,7776 / PA 0,7762 / ARF 0,7764 / SGBR 0,7765. Để so: P1 SGD 0,7767, P2 SGD
  0,7761, trung bình lịch sử 0,7758, dự báo 0 là 0,7772.
- **PA, ARF, SGBR:** bản theo lô tốt hơn P1 và P2 của chính model đó ở thiết kế A, có ý nghĩa sau Holm. Theo MAE, so với
  P1: PA −1,37%, ARF −0,66%, SGBR −6,00%. So với P2: PA −1,01%, ARF −0,68%, SGBR −5,84%. Ở các thiết kế khác, SGBR
  theo lô luôn tốt hơn (−4,5 đến −12,8%), và có ý nghĩa, trừ phép so với P2 ở thiết kế B (p = 0,169); PA và ARF lúc
  tốt hơn có ý nghĩa, lúc ngang.
- **SGD:** bản theo lô hơi kém P1 và P2 ở mọi thiết kế (+0,11 đến +0,51%), không có ý nghĩa.
- **Không bản theo lô nào hơn có ý nghĩa trung bình lịch sử.** So với dự báo 0, chỉ PA ở S2016 có p = 0,038 sau Holm.

**Đọc kết quả.**

1. Offline truyền thống được tune đúng cách tự học ra rằng các feature gần như không có tín hiệu, nên co về một hằng
   số xấp xỉ trung bình của đoạn train.
2. Với M-SGD, P1 của protocol cũng gần như vậy: bước nhỏ và dừng sớm tương đương một mức điều chuẩn ngầm. Vì thế kết
   luận về M-SGD giữ nguyên.
3. Với PA, ARF, SGBR, kết luận "online ≈ offline" cần sửa thành: bản online của chúng kém bản theo lô đã tune, vì bản
   online học cả nhiễu (bước PA lớn; cây không tự co).
4. Kết luận chung không đổi: không tổ hợp nào, online hay theo lô, vượt rõ các mốc ngây thơ.

Chạy lại (cần `.venv`, scikit-learn 1.9.1): `python -m final.experiment.offline_batch --seeds 1 2 3 4 5`. Nhiều seed
chỉ áp dụng cho thiết kế A.

## 15. Đối chiếu: offline và online trên cùng tập test, cùng thông tin (27/11/2026, bổ sung sau kết quả)

**Lý do.** Offline và online là hai cơ chế học khác nhau. Offline mỗi lần học tối ưu trên toàn bộ dữ liệu cùng lúc;
online học từng mẫu, mỗi mẫu một bước. Bản OFF-1 ở mục 14 đúng cơ chế, nhưng chỉ biết dữ liệu đến mốc chia, trong khi
P2/P3 học tiếp trong tập test. Khi so hai bên, khác biệt cơ chế bị lẫn với khác biệt về thông tin. Mục này thêm OFF-R
để hai bên biết đúng cùng một lượng dữ liệu. Phân tích làm sau khi có kết quả (L10), chỉ để đối chiếu.

**Thiết kế so sánh** (plan đã duyệt; `final/experiment/offline_refit.py`, 8 test trong `final/tests/test_offline_refit.py`):

- **Tập test chung.** Trong mỗi thiết kế (A, B, S2012, S2016, S2020), mọi pipeline chấm đúng các phiên test của lượt
  chính.
- **Cùng thông tin.** Trước tập test, P2/P3 học online không chấm điểm (B, S20xx) hoặc chỉ pretrain (A). Trong tập test,
  tại phiên t, mọi pipeline chỉ dùng nhãn của các phiên < t. Không pipeline nào học phiên đề thi D5.
- **Các pipeline:**
  - **OFF-1:** train theo lô một lần trên đoạn trước test rồi đóng băng (mục 14).
  - **OFF-R:** mỗi phiên test train lại từ đầu theo lô trên mọi nhãn đã biết.
  - **P2, P3:** như lượt chính.
  - **P1** của protocol gọi lại là "online đóng băng", chỉ để tham khảo.
- **Còn lại giữ nguyên:** cùng bản theo lô và tham số D3 như mục 14; cùng feature, cùng nhãn y/σ20. DM (Newey–West)
  trên |e|, Holm trên 4 model × 7 cặp trong từng thiết kế. Thiết kế A chạy thêm 5 seed.
- **Chi phí OFF-R:** train lại mỗi phiên, 4.487 lần ở thiết kế A. Mỗi model mất 5–222 giây, so với khoảng 1–3,5 giây
  cho P2.

**Kết quả** (`results/offline_refit/summary.md`, seed 1):

- **MAE thiết kế A:**

  | Model | OFF-1 | OFF-R | P2 | P3 |
  |---|---|---|---|---|
  | SGD | 0,7776 | 0,7766 | 0,7761 | 0,7775 |
  | PA | 0,7762 | 0,7761 | 0,7841 | 0,7859 |
  | ARF | 0,7764 | 0,7761 | 0,7818 | 0,7842 |
  | SGBR | 0,7765 | 0,7760 | 0,8246 | 0,8287 |

- **OFF-R so với P2.** OFF-R có MAE thấp hơn ở 13/20 ô. 6 ô có ý nghĩa sau Holm, cả 6 nghiêng về OFF-R: A với PA, ARF,
  SGBR; SGBR ở S2012, S2016, S2020. P2 có MAE thấp hơn ở 7/20 ô, không ô nào có ý nghĩa; trong đó có cả 5/5 thiết kế
  của SGD, với P2 tốt hơn 0,06–0,30%.
- **OFF-R so với P3.** OFF-R có MAE thấp hơn ở 16/20 ô, 7 ô có ý nghĩa. P3 không thắng có ý nghĩa ô nào.
- **OFF-1 so với P2.** 12/20 ô (6 ô có ý nghĩa).
- **OFF-1 so với P3.** 15/20 ô (7 ô có ý nghĩa).
- **Online chưa thắng có ý nghĩa ô nào**, dù so với OFF-1 hay OFF-R.
- **OFF-R so với OFF-1:** chênh 0,00–0,16%, không có ý nghĩa ở thiết kế nào. Bản theo lô đã tune co gần về hằng số,
  nên thêm dữ liệu không đổi được bao nhiêu.
- **Kiểm độ vững.** Bỏ các phiên chuyển hợp đồng GC=F, và lấy trung bình 5 seed ở thiết kế A: cùng kết luận.

**Đọc kết quả.**

- **Với SGD, offline và online ngang nhau.** P2 nhỉnh hơn 0,06–0,30% so với OFF-R, nhưng không có ý nghĩa.
- **Với PA, ARF, SGBR, offline tốt hơn online và online + continual**, rõ nhất ở SGBR (4,5–6,4%). Học từng mẫu trên dữ
  liệu nhiều nhiễu làm các model này học theo nhiễu; bản theo lô đã tune tự co về gần hằng số.
- Lớp continual không đảo được kết luận này.

Chạy lại (cần `.venv`):

    python -m final.experiment.offline_refit
    python -m final.experiment.offline_refit --designs A --seeds 2 3 4 5

### 15.1 Các thước đo khác: DA, MSE, RMSE (OFF-R, P1, P2, P3)

Các số dưới đây tính từ `results/offline_refit/<thiết kế>/<model>/seed1/predictions.csv`, dùng các hàm có sẵn trong
`metrics.py`: `point_metrics`, `diebold_mariano` trên e², `mcnemar` cho DA, `holm`. Holm tính trên 12 so sánh mỗi thiết
kế (4 model × 3 cặp, OFF-R so với P1, P2, P3). Phần này **chưa có trong `offline_refit.py`** và `summary.md`.

**Thiết kế A, seed 1:**

| Model | DA OFF-R / P1 / P2 / P3 (%) | MSE OFF-R / P1 / P2 / P3 (%²) | RMSE OFF-R / P1 / P2 / P3 (%) |
|---|---|---|---|
| SGD | 52,92 / 52,38 / 52,96 / 52,83 | 1,2343 / 1,2336 / 1,2333 / 1,2360 | 1,1110 / 1,1107 / 1,1105 / 1,1118 |
| PA | 52,92 / 52,16 / 51,89 / 52,23 | 1,2311 / 1,2619 / 1,2562 / 1,2583 | 1,1096 / 1,1233 / 1,1208 / 1,1217 |
| ARF | 52,92 / 51,85 / 52,56 / 51,71 | 1,2321 / 1,2405 / 1,2471 / 1,2532 | 1,1100 / 1,1138 / 1,1167 / 1,1195 |
| SGBR | 52,94 / 51,22 / 50,15 / 50,30 | 1,2321 / 1,3569 / 1,3777 / 1,3884 | 1,1100 / 1,1649 / 1,1737 / 1,1783 |

**Đếm qua 20 ô (4 model × 5 thiết kế, seed 1).** Mỗi ô ghi số lần OFF-R thắng, trong ngoặc là số lần thắng có ý nghĩa
sau Holm; sau dấu gạch chéo là số lần pipeline online thắng.

| Thước đo | vs P1 | vs P2 | vs P3 |
|---|---|---|---|
| MSE (DM trên e²) | 15 (6) / 5 (0) | 16 (7) / 4 (0) | 20 (8) / 0 (0) |
| DA (McNemar) | 17 (3) / 3 (0) | 14 (0) / 6 (0) | 15 (0) / 5 (0) |
| MAE (mục 15, để đối chiếu) | — | 13 (6) / 7 (0) | 16 (7) / 4 (0) |

RMSE = √MSE nên xếp hạng trùng MSE; không kiểm định riêng.

**Đọc kết quả.**

- **MSE cho cùng kết luận với MAE, và rõ hơn.**
  - Mọi khác biệt có ý nghĩa đều nghiêng về OFF-R: 6, 7 và 8 ô khi so lần lượt với P1, P2, P3. Đó là PA và ARF ở A, PA
    ở S2012, ARF ở S2012 (so với P3), và SGBR ở hầu hết các thiết kế.
  - Pipeline online không thắng có ý nghĩa ô nào.
  - Với SGD, chênh MSE dưới 0,6%, không có ý nghĩa ở ô nào.
- **DA của OFF-R không phải kỹ năng đoán chiều.**
  - Gần như mọi dự báo của OFF-R đều dương: chỉ M-SGBR có 1 phiên không dương ở mỗi thiết kế A, S2012, S2016; mọi
    trường hợp khác dương 100%. Bản theo lô đã tune gần như thành "luôn đoán tăng".
  - Vì vậy DA của OFF-R chỉ bằng tỉ lệ phiên tăng của tập test (52,92% ở A, 55,74% ở B), giống nhau giữa các model.
  - So với P2 và P3, không khác biệt DA nào có ý nghĩa.
  - 3 lần OFF-R thắng P1 có ý nghĩa đều là SGBR (B, S2012, S2016). Ở đó P1 của SGBR chỉ đúng chiều 48,0–49,4%,
    kém cả việc luôn đoán tăng.
- **Kết luận theo cả 4 thước đo:**
  - SGD: offline và online ngang nhau.
  - PA, ARF, SGBR: offline tốt hơn về độ lớn sai số (MAE, MSE).
  - Về chiều, không pipeline nào có kỹ năng thật.

## 16. Dữ liệu sống đọc từ database module-1 (27/11/2026, không thuộc protocol)

- `forecast.py` và `forecast_xai.py` đọc bảng `features_daily` trong SQLite của module-1 (chỉ đọc, hàm
  `final.experiment.data.read_live`) thay cho `final/data/processed/features_daily.csv` và `gold_daily.csv`.
  `run_daily_update.bat` không tải dữ liệu nữa. Thí nghiệm và snapshot không đổi.
- `STATE_VERSION` lên 2: trạng thái model lưu theo dữ liệu cũ tự dựng lại ở lần chạy đầu.
- Giới hạn: học tăng dần chỉ so danh sách ngày của các phiên cũ; nguồn sửa giá trị (ví dụ GPR) mà ngày không đổi thì
  model đã học không được dựng lại (dùng `--rebuild` nếu cần).

## 17. Chi phí vận hành: thời gian cập nhật và dung lượng (07/12/2026, bổ sung sau kết quả)

- `final/experiment/cost.py` đo trên thiết kế B (cấu hình của `forecast.py`), seed 1:
  - thời gian mỗi phiên của P2, P3, P3-k0 (chạy lại vòng prequential, kiểm tra dự báo trùng kết quả đã lưu);
  - P1-R = model online của P1 train lại từ đầu trên toàn bộ dữ liệu có nhãn MỖI ngày, đo ở 6 mốc 2009–2026, tổng
    nội suy;
  - dung lượng trạng thái khi lưu bằng `capymoa.core.io.save_model`.

  Kết quả ở `final/results/cost/`, diễn giải ở `final/pipeline_cost.md`.
- Hôm nay (5.956 phiên), một ngày cập nhật: P1-R mất 2–3 ms (tuyến tính) và 0,67–3,3 s (cây), tăng tuyến tính theo
  lịch sử; P2 0,15–0,57 ms; P3 0,57–1,73 ms; P3-k0 0,26–0,70 ms, không phụ thuộc lịch sử.
- Dung lượng: P1-R phải giữ toàn bộ lịch sử (1,1 MB, +46 kB/năm); tuyến tính + P3 ≈ 359 kB (gần hết là bộ nhớ replay
  và bộ phát hiện); cây MOA 13–57 MB và tăng 0,6–2,7 MB mỗi năm vì cây không bị cắt tỉa. P3-k0 vẫn lưu bộ nhớ replay dù
  k = 0 (thừa ≈ 300 kB gzip).
- Dữ liệu tối thiểu phải lưu (`final/experiment/min_storage.py`, đuôi từng chuỗi đo bằng nhiễu từng giá trị rồi kiểm
  ngược ở 25 phiên): P1-R 719 kB (toàn bộ 14 chuỗi thô, +30 kB/năm); P2 2,2 kB (đuôi 22 phiên vàng, 32 phiên GPR,
  22 phiên CFTC, 7 phiên các chuỗi khác); P3 518 kB (thêm replay 434 kB, KS 67 kB, bộ phát hiện 14 kB); P3-k0 84 kB.
- Không đổi pipeline, tham số hay kết quả nào đã có.
- 07/12/2026, sau khi merge develop (module-3 không còn `features/build_features.py` và `data_pipeline/`):
  `min_storage.py` chuyển sang dùng `compute` của module-1 (`module-1/features/formulas.py`), `final.snapshot` và
  `final.features.schema`. Chạy lại cho ra `min_storage.csv`, `min_storage_windows.csv`, `min_storage.json` giống hệt
  từng byte so với bản cũ. `requirements.txt` thêm `python-dotenv`.

## 18. Hình mốc drift P3 tự phát hiện (07/12/2026, bổ sung sau kết quả)

- `final/experiment/drift_figure.py` → `results/figures/fig8_drift_detected_A_sgd.png`: chạy lại thiết kế A, SGD,
  seed 1 để bộ phát hiện của P3 tự báo mốc, đối chiếu với `results/A/sgd/seed1/drift_events.csv` (trùng 4 mốc).

## 19. Đo lại chi phí trên thiết kế A (08/12/2026, bổ sung sau kết quả)

- Bảng 3‑5 và `fig7` của báo cáo nay đo trên thiết kế A, cùng thiết kế với bảng kết quả chính. `cost.py` và
  `min_storage.py` nhận `--design` (mặc định A), ghi vào `results/cost/<thiết kế>/`. Kết quả thiết kế B cũ chuyển
  sang `results/cost/B/`; `fig7_pipeline_cost.py B` vẽ lại hình B giống hệt từng byte.
- Ở thiết kế A, vòng đo bỏ bước học ở phiên đề thi D5 (như `runner.run`). P1‑R train lại trên mọi phiên có nhãn trừ
  phiên đề thi. Dự báo của vòng đo trùng hệt kết quả đã lưu ở cả 4 model.
- Thời gian một ngày (ms, P1‑R / P2 / P3 / P3‑NR): SGD 3,00 / 0,22 / 0,84 / 0,31; PA 2,20 / 0,22 / 0,85 / 0,32;
  ARF 626 / 0,16 / 0,60 / 0,26; SGBR 2.908 / 0,58 / 1,74 / 0,70. Dữ liệu tối thiểu phải lưu (kB): 719 / 2,2 / 505 / 77.
- So với B: P2, P3, P3‑NR lệch ≤ 0,03 ms; P1‑R của model cây giảm 7–12 % vì train lại ít hơn 448 phiên; P3 lưu ít
  hơn 13 kB. Kết luận không đổi. Chi tiết ở mục 0 của `final/pipeline_cost.md`.
- Không đổi pipeline, tham số hay kết quả dự báo nào.

## 20. Dọn code phần mô hình: bỏ thí nghiệm theo lô và kiểm định thống kê (08/12/2026)

- Báo cáo chỉ dùng bốn thước đo MAE, DA, MSE, RMSE, không dùng kiểm định nào. Đã bỏ Diebold–Mariano (Newey–West),
  McNemar, Pesaran–Timmermann và hiệu chỉnh Holm khỏi `metrics.py`, `evaluate.py`, `report.py`, `variants.py` và
  test. Các bảng so sánh theo cặp chỉ còn chênh lệch của bốn thước đo. Chạy lại `evaluate` (5 thiết kế), `report`,
  `variants --summary`: các file kết quả chỉ mất cột kiểm định, mọi số còn lại giống hệt.
- Bỏ đối chiếu offline theo lô (mục 14, 15): `offline_batch.py`, `offline_refit.py`, test và `results/offline_*`.
  `cost.py` bỏ phần đo OFF-R. Chạy lại `cost.py` trên A: dự báo vẫn trùng hệt kết quả đã lưu ở cả 4 model; số thời
  gian giữ bản đo cũ (chỉ bỏ cột `offr_s`, `offr_total_s`), nên Bảng 3‑5 và `fig7` không đổi.
- Thiết kế B: xoá model đã lưu (ngoài git) và `results/cost/B/`, `fig7_pipeline_cost_B.png`. Giữ CSV kết quả của B vì
  `tables.py`, `report.py` và `test_forecast.py` còn đọc.
- `drift_detector_proposal.md`, `drift_metrics.md` chuyển sang `docs/`.
- Kiểm tra: `metrics_all_pipelines.{csv,md}`, `results/cost/A/summary.csv`, `min_storage*`, `fig6`, `fig7`, `fig8`
  giống hệt từng byte so với trước khi dọn. Test module‑3 (trừ `test_xai.py`, thiếu `fastapi`/`anthropic` trong
  `.venv`): 53 qua, 1 bỏ qua.
- `experiment_protocol.md` và `THEORY.md` vẫn mô tả các kiểm định như lúc chốt protocol; giữ nguyên làm hồ sơ.

## 21. Thiết kế A_noexam: A không có phiên đề thi (08/12/2026, không thuộc protocol)

- Thêm `A_noexam` vào `config/experiment.yaml`: mốc như A (P1 và bộ chuẩn hoá 2003–2008, P2/P3 học online từ 2009),
  nhưng không có phiên đề thi D5 nên P2/P3 học mọi phiên, và không chụp model cho ma trận quên. Mục đích: ứng viên
  thay thiết kế B cho dự báo hằng ngày (`forecast.py`), để demo dùng cùng bộ chuẩn hoá với P3 trong Bảng 3‑4.
  **Chưa đổi `forecast.py` hay phần XAI**; còn chờ trao đổi với nhóm.
- Chạy `run --design A_noexam --models sgd --seeds 1` → `results/A_noexam/sgd/seed1/`. P1 trùng hệt P1 của A.
- SGD, MAE % / DA % trên 2009–2026 (4.487 phiên): A_noexam P2 0,7759 / 53,08, P3 0,7767 / 53,10; A P2 0,7761 / 52,96,
  P3 0,7775 / 52,83.
- Trên đoạn test của B (02/01/2024 → 05/11/2026, 716 phiên): A_noexam P3 0,9942 / 55,04; B P3 0,9943 / 56,44.
- Mốc drift P3 của A_noexam trùng B: 17/10/2011, 30/04/2020, 03/06/2025 (A: thêm 02/04/2026, các mốc lệch vài phiên
  vì phiên đề thi).

## 22. Bỏ P3-D8, 8 chế độ D8, ma trận quên và seed 2–5 (08/12/2026)

- Báo cáo không dùng các phần này. Đã bỏ khỏi code:
  - `RegimeDrift` (`continual.py`), tham số `regime_drift` và phần chụp model / ma trận quên (`runner.py`);
  - `Design.snapshots`, `Prepared.regime` (`data.py`), khối `regimes:`, các khoá `snapshots:` và dòng `seeds:` (`config/experiment.yaml`);
  - biến thể `p3_d8` và các bảng `after_changes`, `forgetting` (`variants.py`);
  - `by_regime`, `forgetting`, `seeds` (`evaluate.py`) và `forgetting_summary` (`metrics.py`);
  - `fig5` (ma trận quên) và nền 8 chế độ của `fig1` (`figures.py`);
  - bảng trung bình 5 seed (`tables.py`);
  - các test tương ứng.
- Đã xoá kết quả:
  - `results/A/*/seed2..5` và `results/variants/A/p3_k0/*/seed2..5`;
  - `results/variants/*/p3_d8`;
  - `forgetting_*.csv`, `models/regime*_p*.pkl.gz`, `summary/{by_regime,forgetting,seeds}.csv`, `variants/*/{after_changes,forgetting}.csv` và `fig5`.

  `results/` giảm từ 4,4 GB xuống 674 MB. Seed 2–5 và P3-D8 vẫn có trong commit `88b9078` nếu cần xem lại.
- Cột `regime` bị cắt khỏi mọi `predictions.csv` đã lưu; các cột khác giữ nguyên từng byte.
- Kiểm tra:
  - chạy lại `runner.run` cho SGD trên A seed 1 (lượt chính và P3‑NR) và trên A_noexam: `predictions.csv` và `drift_events.csv` trùng từng byte với file đã lưu, chi phí chỉ khác phần thời gian;
  - `fig2`, `fig6`, `fig7`, `fig8` không đổi;
  - `fig1` cùng số liệu, chỉ bỏ nền chế độ;
  - `fig4` còn 4 pipeline.
- Ảnh hưởng đến bảng:
  - `metrics_all_pipelines.csv`: chỉ mất các dòng P3-D8 và các dòng trung bình 5 seed; mọi dòng seed 1 còn lại giữ nguyên.
  - Bảng xếp hạng gộp còn 16 tổ hợp. Thứ tự giữ nguyên, nhưng hạng trung bình nhích (SGD + P1: 2,6 → 2,4 theo MAE). SGD chiếm 4 hạng đầu, SGBR 4 hạng cuối.
  - `results/variants/A/` nay chỉ tính seed 1.
- `forecast.py` chỉ bỏ khoá `regime` trong dict nội bộ, JSON ra không đổi. Vì cấu hình B không còn khoá `snapshots`, dấu vân tay trạng thái dự báo đổi, nên lần chạy dự báo kế tiếp sẽ tự dựng lại trạng thái một lần. Runner cho ra đúng số cũ nên dự kiến số không đổi; chưa chạy thử `forecast.py`.
- Test module‑3 (trừ `test_xai.py`): 48 qua, 1 bỏ qua. 5 test D8 / ma trận quên đã bỏ.

## 23. Bỏ thiết kế S2012, S2016, S2020; chỉ giữ A và B (08/12/2026)

- Báo cáo chỉ dùng A. B được giữ tạm, chờ xác nhận có dùng cho dự báo hằng ngày không (ứng viên thay thế là
  A_noexam, mục 21).
- Đã bỏ:
  - khỏi `config/experiment.yaml`: ba thiết kế S2012, S2016, S2020;
  - khỏi `report.DESIGNS` và `tables.DESIGNS`: ba thiết kế này. Chữ trong bảng và `fig4` nay tự lấy số thiết kế theo `DESIGNS`;
  - kết quả `results/S20xx` và `results/variants/S20xx` (khoảng 515 MB; CSV vẫn còn trong commit `88b9078`).

  `results/` còn 160 MB.
- `metrics_all_pipelines.csv` chỉ mất các dòng S20xx; các dòng A và B giữ nguyên. `fig4` còn hai cột A, B và cột
  trung bình. `fig1`–`fig3` và `fig6`–`fig8` không đổi.
- Bảng xếp hạng gộp nay lấy trung bình qua 2 thiết kế, nên đổi:

  | Tổ hợp | Hạng theo MAE | Hạng theo 4 thước đo |
  |---|---|---|
  | SGD + P1 | 1 (2,0) | 3,0 |
  | SGD + P3‑NR | 2 (2,5) | 1,8 |
  | SGD + P2 (chốt tốt nhất) | 3 (3,5) | 2,8 |
  | SGD + P3 (demo) | 4 | — |

  - SGD vẫn chiếm 4 hạng đầu, SGBR 4 hạng cuối.
  - Trong ba pipeline chốt trước, SGD + P2 vẫn có hạng 4 thước đo tốt nhất.
  - Câu kết luận "tổ hợp hạng 1 là biến thể" chỉ còn in khi tổ hợp hạng 1 đúng là biến thể.
- Test module‑3 (trừ `test_xai.py`): 48 qua, 1 bỏ qua.

## 24. Bỏ D9, phiên roll, train lại mỗi 63 phiên, `evaluate.py`, `report.main`, hình 1–4 (08/12/2026)

- Phần mô hình nay chỉ giữ những gì quyển dùng: Bảng 3‑4 (`tables.py`), Bảng 3‑5 và hình 7 (`cost.py`,
  `min_storage.py`), hình 6 (`figures.py`), hình 8 (`drift_figure.py`), cùng `forecast.py` cho demo.
- Đã bỏ:
  - mốc sự kiện D9 (`drift_events`, `event_hit_window`; `metrics.drift_hits`, `event_damage`, `by_group`);
  - phiên roll GC=F (`roll` trong yaml, `data.roll_mask`, `Prepared.roll`, cột `roll`);
  - train lại offline mỗi 63 phiên (`runner.run_offline_retrain`, `run.py --retrain`, `offline_retrain_every`);
  - `evaluate.py`;
  - `report.main` (`report.py` chỉ còn `MODEL`, `number`);
  - hình 1–4 cùng các hàm và test của chúng.
- Đã xoá: `results/{A,B}/summary/`, `summary_tables.md`, `p1_retrain.csv`, `fig1`–`fig4`. Cột `roll` được cắt khỏi
  mọi `predictions.csv` đã lưu. Bản cũ còn trong commit `88b9078`.
- Số "trễ 36 và 33 phiên, bỏ sót đợt 04/2013" trong quyển trước lấy từ `drift_hits.csv` (D9). Kiểm lại bằng tay từ
  `drift_events.csv` và ngày trong `predictions.csv` vẫn ra đúng 36 phiên (06/09/2011 → 26/10/2011) và 33 phiên
  (09/03/2020 → 24/04/2020). `docs/doi_chieu_quyen_do_an_va_code.md` ghi cách kiểm này.
- Kiểm tra:
  - chạy lại SGD trên A (lượt chính và P3‑NR) và trên A_noexam: `predictions.csv`, `drift_events.csv` trùng từng byte;
  - các dòng A, B của `metrics_all_pipelines.csv` không đổi;
  - `fig6`, `fig7`, `fig8` không đổi;
  - test module‑3 (trừ `test_xai.py`): 44 qua, 1 bỏ qua.
- Dấu vân tay trạng thái của `forecast.py` không đọc các khoá đã bỏ, nên trạng thái dự báo sống không phải dựng lại vì
  đợt này.

## 25. Bỏ cảnh báo KS của P3 (08/12/2026)

- Đã bỏ `FeatureShiftWarning` (kiểm định KS 21 feature, cửa sổ 200 phiên, mỗi 20 phiên) khỏi `continual.py`, cùng
  khoá `continual.feature_ks` trong `experiment.yaml`, tham số `ks` của `runner.run`, `RunResult.feature_warnings`,
  file `feature_warnings.csv` đã lưu (9 file), cờ và loại phiên KS trong `cost.py`, cửa sổ KS trong `min_storage.py`.
- `forecast.py`: tín hiệu `D1` nay luôn là `"n/a"` (như D3, D4); JSON không còn khoá `drift.feature_warning`;
  `forecast_log.csv` không còn cột `feature_warning`. `STATE_VERSION` lên 3, nên trạng thái dự báo sống được dựng lại
  một lần.
- Cảnh báo KS chưa bao giờ đổi model hay RNG, nên dự báo không đổi:
  - chạy lại SGD trên A (lượt chính và P3‑NR) và trên A_noexam: `predictions.csv`, `drift_events.csv` trùng từng byte;
  - `cost.py` báo trùng kết quả đã lưu ở cả 4 model;
  - các dòng A, B của `metrics_all_pipelines.csv`, `fig6`, `fig8` không đổi;
  - test module‑3 (trừ `test_xai.py`): 44 qua, 1 bỏ qua.
- Chi phí (thiết kế A) đo lại, chi tiết ở `pipeline_cost.md` mục 0.1:
  - trung vị mỗi phiên gần như không đổi (SGD P3 0,84 → 0,82 ms); p99 của P3 giảm từ 4,85 xuống 1,20 ms;
  - dữ liệu tối thiểu: P3 505 → 438 kB, P3‑NR 77 → 9,4 kB;
  - `retrain.csv` (P1‑R) giữ số đo cũ vì P1‑R không có KS;
  - `fig7` vẽ lại (đổi theo các số trên).
- `THEORY.md` bỏ mục 8.4 (KS) và ba tài liệu Kolmogorov (1933), Smirnov (1948), Dunn (1961); `references.bib` giữ
  nguyên.

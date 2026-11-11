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

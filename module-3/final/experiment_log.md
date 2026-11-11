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
| **Chạy đoạn test 2009+** (A, B, S2012/2016/2020, seed 2–5) | **Chưa chạy** | — |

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

## 7. Chạy đoạn test (ghi khi chạy)

*Chưa chạy.* Thứ tự theo protocol mục 8: `run --design A --retrain` → `B`, `S2012`, `S2016`, `S2020` → `--design A
--seeds 2 3 4 5` → `evaluate`. Mỗi lượt chạy lưu commit, phiên bản thư viện, SHA-256 snapshot trong `run_info.json`.

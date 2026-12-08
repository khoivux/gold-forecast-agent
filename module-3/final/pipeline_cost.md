# Chi phí vận hành của các pipeline: thời gian cập nhật và dung lượng lưu trữ

Bổ sung ngày 07/12/2026, sau khi đã có kết quả. Tài liệu này chỉ đo chi phí, không đổi pipeline nào của protocol và
không dùng để chọn mô hình. Số liệu sinh bởi `python -m final.experiment.cost` (chạy từ `module-3/`), lưu ở
`final/results/cost/`.

## 0. Cập nhật 08/12/2026: số cho báo cáo đo trên thiết kế A

Bảng 3‑5 và Hình 3‑3 (`fig7`) của quyển đồ án nay lấy số đo trên **thiết kế A**, cùng thiết kế với bảng kết quả
chính (Bảng 3‑4). Trước đây chúng được đo trên thiết kế B. `cost.py` và `min_storage.py` nhận `--design` (mặc định A)
và ghi vào `results/cost/<thiết kế>/`. Kết quả B cũ chuyển nguyên sang `results/cost/B/`; vẽ lại từ đó cho ra
`fig7_pipeline_cost_B.png` giống hệt từng byte hình cũ.

Thiết kế A khác B ở hai điểm làm đổi số:

- **Phiên đề thi D5:** cứ 10 phiên test thì có 1 phiên chỉ chấm, không pipeline nào học. Vòng đo của `cost.py` bỏ qua
  bước học ở các phiên này, đúng như `runner.run`. Vì vậy P2, P3, P3‑NR có 4.039 lần học thay vì 4.487.
- **P1‑R** train lại trên mọi phiên có nhãn, trừ phiên đề thi: 5.508 phiên ở mốc cuối, thay vì 5.956.

Vòng đo vẫn kiểm tra dự báo trùng hệt kết quả đã lưu (`results/A/<model>/seed1/predictions.csv` và
`results/variants/A/p3_k0/`). Cả 4 model đều trùng. Máy đo, seed và tham số giữ nguyên như mục 2.

**Thời gian cập nhật một ngày mới (ms)**, phiên cuối 05/11/2026. P1‑R là thời gian train lại ở mốc cuối; P2, P3,
P3‑NR là trung vị mỗi phiên:

| Model | P1‑R | P2 | P3 | P3‑NR | (B cũ: P1‑R / P2 / P3 / P3‑NR) |
|---|---|---|---|---|---|
| SGD | 3,00 | 0,22 | 0,82 | 0,30 | 3,00 / 0,23 / 0,83 / 0,31 |
| PA | 2,20 | 0,22 | 0,83 | 0,31 | 2,30 / 0,22 / 0,83 / 0,31 |
| ARF | 626 | 0,15 | 0,59 | 0,26 | 675 / 0,15 / 0,57 / 0,26 |
| SGBR | 2.908 | 0,59 | 1,75 | 0,70 | 3.312 / 0,57 / 1,73 / 0,70 |

**Dữ liệu tối thiểu phải lưu (kB, không tính model)** theo `min_storage.csv`:

| | P1‑R | P2 | P3 | P3‑NR |
|---|---|---|---|---|
| Thiết kế A | 719 | 2,2 | 438 | 9,4 |
| B cũ | 719 | 2,2 | 518 | 84 |

Nhận xét:

- Thời gian mỗi phiên của P2, P3, P3‑NR gần như không đổi (lệch ≤ 0,03 ms), vì chi phí một lần học không phụ thuộc
  thiết kế.
- P1‑R của model cây giảm khoảng 7–12 %, vì tập train lại ít hơn 448 phiên đề thi. Tổng nội suy cho 4.487 ngày:
  SGD 10,8 s, PA 8,5 s, ARF 27 phút, SGBR 2,2 giờ (B: 10,9 s, 8,6 s, 29 phút, 2,6 giờ).
- P3 và P3‑NR lưu ít hơn. Bộ nhớ replay giữ 2.328 mẫu thay vì 2.360, bộ phát hiện drift nén còn 7 kB thay vì
  14 kB, và không còn cửa sổ KS (67 kB, xem mục 0.1).
- Mọi kết luận ở mục 7 vẫn giữ nguyên, trừ phần nói về KS.

### 0.1. Bỏ cảnh báo KS (08/12/2026)

P3 không còn cảnh báo P(x) bằng kiểm định KS (`FeatureShiftWarning`). Cảnh báo này không đổi model nên dự báo không
đổi; vòng đo vẫn báo trùng hệt kết quả đã lưu ở cả 4 model. Bảng trên đã là số đo lại sau khi bỏ KS
(`per_session.csv`, `summary.csv`, `storage.csv`, `min_storage*`). Riêng `retrain.csv` (P1‑R) giữ số đo cũ vì P1‑R
không có KS; lần đo lại cho SGBR lệch tới 90 % ở một mốc, do nhiễu của JVM.

| SGD, thiết kế A | Có KS | Bỏ KS |
|---|---|---|
| P3: trung vị / trung bình / p99 mỗi phiên | 0,84 / 1,05 / 4,85 ms | 0,82 / 0,85 / 1,20 ms |
| P3‑NR: trung vị / trung bình / p99 | 0,31 / 0,50 / 4,19 ms | 0,30 / 0,32 / 0,58 ms |
| P3: tổng 4.039 phiên | 4,2 s | 3,4 s |
| Dữ liệu tối thiểu P3 / P3‑NR | 505 / 77 kB | 438 / 9,4 kB |
| Trạng thái P3 sau gzip (model + replay + bộ phát hiện) | 350 kB | 334 kB |

- Trung vị gần như không đổi, vì cứ 20 phiên mới có một lần kiểm định KS. Phần đuôi (p95, p99, trung bình) giảm rõ,
  vì các phiên có KS (≈ 4 ms) nằm ở đó.
- Không còn loại phiên "có kiểm định KS" trong `summary.csv`, và `per_session.csv` không còn cột cờ KS.
- Mục 1–7 bên dưới đo khi P3 còn KS, nên các dòng nhắc tới KS ở đó là của lần đo cũ.

Các mục 1–7 bên dưới là phân tích chi tiết của lần đo đầu trên **thiết kế B** (cấu hình đang chạy thật trong
`forecast.py`). Bảng đầy đủ của thiết kế A (thống kê theo loại phiên, dung lượng model, tăng trưởng) nằm trong
`results/cost/A/`.

## 1. Tóm tắt

Các pipeline được so:

| Pipeline | Khi có một ngày mới |
|---|---|
| **P1-R** | Dùng **chính model của P1** (cùng thuật toán online, cùng tham số), nhưng **mỗi ngày train lại từ đầu trên toàn bộ dữ liệu** có nhãn từ 2003 |
| **P2** | Học tăng dần: học thêm 1 mẫu mới |
| **P3** | Như P2, thêm ôn 2 mẫu cũ (replay) và bộ phát hiện drift |
| **P3-NR** | Như P3 nhưng không ôn mẫu cũ (P3 không replay, k = 0; trong code là `p3_k0`) |

Số liệu đo ở thiết kế B. "Hôm nay" là phiên cuối, 05/11/2026, khi lịch sử đã có 5.956 phiên. Dung lượng là kích thước
file sau nén gzip.

| Pipeline | Thời gian/ngày hôm nay: tuyến tính (SGD, PA) | Thời gian/ngày hôm nay: cây (ARF, SGBR) | Tổng 4.487 ngày (2009–2026): tuyến tính | Tổng 4.487 ngày: cây | Phải lưu | Dung lượng: tuyến tính | Dung lượng: cây |
|---|---|---|---|---|---|---|---|
| **P1-R** | 2,3–3,0 ms | **0,67–3,31 s** | 9–11 s | **29 phút – 2,6 giờ** | Toàn bộ lịch sử (+ model, nếu muốn giữ) | 1,1 MB lịch sử + 0,8 kB | 1,1 MB lịch sử + 13–32 MB |
| **P2** | 0,23 ms | 0,15–0,57 ms | 1,0 s | 0,7–3,1 s | Model | 1,0 kB | 15–36 MB |
| **P3** | 0,83 ms | 0,57–1,73 ms | 4,6 s | 3,4–10,7 s | Model + bộ nhớ replay + bộ phát hiện | 359 kB | 21–57 MB |
| **P3-NR** | 0,31 ms | 0,26–0,70 ms | 2,2 s | 2,0–4,7 s | Model + bộ phát hiện (bộ nhớ replay hiện vẫn lưu dù không dùng) | 359 kB (56 kB nếu bỏ bộ nhớ) | 15–37 MB |

Cột "thời gian/ngày" là trung vị. Với P1-R, tổng 4.487 ngày được nội suy từ các mốc đo, không chạy thật đủ 4.487 lần
(mục 4.3).

**Bốn điểm chính:**

1. **P1-R càng ngày càng đắt, P2/P3 thì không.**
   - Mỗi ngày P1-R học lại toàn bộ lịch sử, nên chi phí tăng tuyến tính theo số phiên. Từ 2009 đến 2026, chi phí của model
     cây tăng 4–6 lần, của model tuyến tính khoảng 1,6 lần.
   - P2/P3 chỉ học 1–3 mẫu mỗi ngày, nên chi phí đứng yên dù lịch sử dài bao nhiêu.
2. **Model tuyến tính: P1-R vẫn rẻ.** Hôm nay nó mất 3 ms, gấp khoảng 10–13 lần P2. Chạy hằng ngày thì không đáng kể,
   nên với SGD/PA, tốc độ không phải lý do để chọn học tăng dần.
3. **Model cây: P1-R đắt hơn P2 khoảng 4.500–5.800 lần.**
   - Train lại SGBR mất 3,3 s mỗi ngày. Mô phỏng lại cả đoạn 2009–2026 tốn khoảng 2,6 giờ, so với 3 s của P2.
   - Đây là khác biệt thật, dù với lịch chạy một lần mỗi ngày thì 3 s vẫn chấp nhận được.
4. **Dung lượng:**
   - P1-R phải giữ **toàn bộ lịch sử**, còn P2 không cần lịch sử.
   - P3 thay lịch sử bằng bộ nhớ replay có trần (2.360 mẫu, 434 kB).
   - Model cây MOA nặng hàng chục MB và lớn dần, P3 lớn nhanh nhất.

## 2. Điều kiện đo

- **Thiết kế B**, đúng cấu hình đang chạy thật trong `forecast.py`:
  - P2 và P3 pretrain trên 2003–2008, rồi học online liên tục từ 02/01/2009 đến 05/11/2026 (4.487 phiên, không có
    phiên đề thi).
  - Bộ chuẩn hoá đóng băng trên 2003–2023, dùng chung cho mọi pipeline. P1-R dùng luôn bộ này, không tính lại mỗi
    ngày.
- **Seed 1.** Tham số lấy từ `config/tuned.yaml`, ngưỡng bộ phát hiện từ `config/detectors.yaml`. P3 dùng k = 2,
  m = 2, N = 50, quota = 500.
- **P2, P3, P3-NR:** script chạy lại đúng vòng prequential của `runner.run`. Mỗi phiên, nó học nhãn phiên trước rồi
  mới dự báo phiên này.
  - Bấm giờ riêng lời gọi học của từng pipeline, dùng `perf_counter_ns` và tắt GC của Python khi đo.
  - Script kiểm tra dự báo của vòng đo **trùng hệt** `results/B/<model>/seed1/predictions.csv` và
    `results/variants/B/p3_k0/`. Cả 4 model đều trùng.
- **P1-R:** dựng model mới bằng đúng hàm `runner.pretrain` của P1, rồi train trên mọi phiên có nhãn trước ngày cần dự
  báo (tuyến tính 5 vòng, cây 1 vòng).
  - Đo ở 6 mốc cách đều từ 02/01/2009 đến 05/11/2026, mỗi mốc 3 lần, lấy trung vị.
  - Tổng cho 4.487 ngày được nội suy tuyến tính giữa các mốc.
- **Dung lượng** là kích thước khi lưu bằng `capymoa.core.io.save_model` (cách `forecast.py` lưu trạng thái), gồm cả
  phần Java của MOA. Đo cả trước và sau gzip mức 6. Quy ước 1 kB = 1.000 byte, 1 MB = 10⁶ byte.
- **Máy đo:** Intel Core i9-14900, RAM 64 GB, Windows 11, Python 3.11.9, CapyMOA 0.15.1 (MOA chạy trên JVM),
  scikit-learn 1.9.1.
- **Không tính** thời gian đọc dữ liệu từ SQLite của M1 và thời gian nạp/lưu trạng thái của `forecast.py`. Đây là phần
  vào/ra, giống nhau giữa các pipeline.

## 3. Mỗi pipeline xử lý một ngày mới thế nào

Nhãn của phiên t là log return từ t đến t+1, nên chỉ biết khi phiên t+1 đóng cửa (**trễ nhãn 1 phiên**). Vì vậy mỗi
ngày mới, mọi pipeline đều làm theo thứ tự: **(1) nhận nhãn của phiên hôm trước, (2) cập nhật, (3) dự báo phiên hôm
nay.**

| Pipeline | Bước cập nhật khi có nhãn mới | Khối lượng học mỗi ngày |
|---|---|---|
| **P1-R** | Bỏ model cũ, dựng model mới chưa học gì, rồi pretrain trên **mọi** phiên có nhãn từ 18/02/2003 đến hôm qua, theo đúng thứ tự thời gian. Model tuyến tính đi qua dữ liệu 5 vòng, model cây 1 vòng | Toàn bộ lịch sử: 5.956 mẫu hôm nay, thêm khoảng 252 mẫu mỗi năm. Tuyến tính học 5 × 5.956 = 29.780 lượt |
| **P2** | `train(x, y)` một lần, rồi cập nhật trung bình Polyak (model tuyến tính) | 1 mẫu |
| **P3** | Xem các bước ngay dưới bảng | 3 mẫu (4 khi đang tăng cường) |
| **P3-NR** | Như P3, bỏ bước 4 (ôn mẫu cũ) | 1 mẫu (2 khi đang tăng cường) |

Các bước cập nhật của P3 mỗi ngày (`continual.ContinualLearner.learn`):

1. **Cảnh báo P(x):** thêm x vào cửa sổ 200 phiên. Cứ 20 phiên thì chạy kiểm định KS cho 21 feature (chỉ cảnh báo,
   không đổi model).
2. **Bộ phát hiện drift:** cập nhật ADWIN và Page-Hinkley trên |sai số|, lợi suất và |lợi suất|.
3. **Nếu xác nhận drift** (sau 200 phiên khởi động và 50 phiên nghỉ):
   - đặt lại các bộ phát hiện và đặt lại trung bình Polyak;
   - mở đoạn nhớ mới;
   - bật tăng cường trong 50 phiên tiếp theo.
4. **Học:** học mẫu mới 1 lần (2 lần nếu đang tăng cường), rồi ôn **k = 2 mẫu cũ** rút từ các đoạn nhớ đã đóng. Mẫu
   càng gần đây càng dễ được rút.
5. **Ghi nhớ:** thêm mẫu mới vào đoạn nhớ hiện tại (reservoir sampling, tối đa 500 mẫu mỗi đoạn), rồi cập nhật
   Polyak.

## 4. Thời gian cập nhật

### 4.1. P1-R: một lần train lại theo độ dài lịch sử

Mỗi ô là thời gian của **một ngày** cập nhật.

| Mốc | Số phiên đã có nhãn | SGD | PA | ARF | SGBR |
|---|---|---|---|---|---|
| 02/01/2009 | 1.469 | 1,8 ms | 1,5 ms | 0,12 s | 0,75 s |
| 25/07/2012 | 2.366 | 2,1 ms | 1,6 ms | 0,22 s | 1,25 s |
| 19/02/2016 | 3.263 | 2,4 ms | 1,8 ms | 0,33 s | 1,77 s |
| 17/09/2019 | 4.160 | 2,5 ms | 2,1 ms | 0,43 s | 2,31 s |
| 11/04/2023 | 5.057 | 2,7 ms | 2,1 ms | 0,57 s | 2,89 s |
| **05/11/2026 (hôm nay)** | **5.956** | **3,0 ms** | **2,3 ms** | **0,67 s** | **3,31 s** |
| Tăng mỗi năm | +252 phiên | +0,07 ms | +0,05 ms | +31 ms | +144 ms |
| Tổng nếu train lại mỗi ngày 2009–2026 | 4.487 lần | 10,9 s | 8,6 s | 1.742 s ≈ 29 phút | 9.197 s ≈ 2,6 giờ |

- **Model cây tăng gần đúng tuyến tính theo số phiên**, vì MOA học tuần tự từng mẫu qua JVM. Model tuyến tính tăng
  chậm hơn, vì `partial_fit` của scikit-learn chạy cả mảng bằng C nên có một phần chi phí cố định.
- Dự báo một phiên (trung vị) mất 0,004 ms với model tuyến tính, 0,03 ms với ARF và 0,07 ms với SGBR. Phần này
  giống nhau ở mọi pipeline.

### 4.2. P2, P3, P3-NR: mỗi phiên

Đơn vị ms, trên 4.487 phiên học online (2009–2026). Chi phí **không phụ thuộc độ dài lịch sử**.

| Model | Pipeline | Trung vị | p95 | p99 | Lớn nhất | Tổng 4.487 phiên |
|---|---|---|---|---|---|---|
| SGD | P2 | 0,23 | 0,26 | 0,35 | 1,5 | 1,0 s |
| | P3 | 0,83 | 1,55 | 4,72 | 7,7 | 4,6 s |
| | P3-NR | 0,31 | 0,68 | 4,06 | 5,9 | 2,2 s |
| PA | P2 | 0,22 | 0,26 | 0,32 | 0,9 | 1,0 s |
| | P3 | 0,83 | 1,39 | 4,69 | 5,6 | 4,6 s |
| | P3-NR | 0,31 | 0,63 | 4,05 | 5,1 | 2,2 s |
| ARF | P2 | 0,15 | 0,22 | 0,26 | 17,2 | 0,7 s |
| | P3 | 0,57 | 1,06 | 4,48 | 14,5 | 3,4 s |
| | P3-NR | 0,26 | 0,58 | 4,08 | 21,0 | 2,0 s |
| SGBR | P2 | 0,57 | 0,85 | 1,00 | 160,6 | 3,1 s |
| | P3 | 1,73 | 5,06 | 6,06 | 228,4 | 10,7 s |
| | P3-NR | 0,70 | 1,55 | 4,67 | 207,6 | 4,7 s |

Các giá trị lớn nhất cỡ 15–230 ms chỉ xuất hiện ở model MOA và chỉ ở một vài phiên. Có thể đó là lúc bộ dọn rác của
JVM chạy, vì GC của Python đã tắt khi đo, nhưng mình chưa kiểm chứng.

### 4.3. P3 tốn thêm thời gian ở đâu

P3 có ba loại phiên. Đơn vị ms, trung vị.

| Loại phiên | Số phiên | SGD P3 | SGD P3-NR | ARF P3 | ARF P3-NR | SGBR P3 | SGBR P3-NR |
|---|---|---|---|---|---|---|---|
| Thường | 4.128 | 0,83 | 0,31 | 0,56 | 0,25 | 1,71 | 0,68 |
| Tăng cường sau drift (3 drift × 50 phiên) | 150 | 1,09 | 0,55 | 0,70 | 0,34 | 2,21 | 1,09 |
| Có kiểm định KS (mỗi 20 phiên) | 215 | 4,56 | 3,94 | 4,37 | 3,96 | 5,66 | 4,42 |

So các mức với nhau (lấy SGD làm ví dụ, P2 = 0,23 ms):

- **Bộ phát hiện drift và việc ghi nhớ:** P3-NR phiên thường trừ P2, khoảng **0,08 ms**.
- **Replay** (2 lần `train` thêm và rút 2 mẫu từ bộ nhớ 2.360 mẫu): P3 trừ P3-NR ở phiên thường, khoảng **0,52 ms**.
  Đây là phần tốn nhất của P3 trong ngày thường.
- **Kiểm định KS:** khoảng **3,7 ms**, nhưng chỉ chạy 1 trong 20 phiên, nên chia đều ra chỉ khoảng 0,2 ms mỗi phiên.
- **Tăng cường sau drift:** thêm 1 lần `train`, khoảng 0,25 ms, chỉ trong 50 phiên sau mỗi drift.

### 4.4. So sánh trực tiếp: hôm nay, một ngày cập nhật

| Model | P1-R | P2 | P3 | P3-NR | P1-R gấp P2 | P1-R gấp P3 |
|---|---|---|---|---|---|---|
| SGD | 3,0 ms | 0,23 ms | 0,83 ms | 0,31 ms | 13 lần | 3,6 lần |
| PA | 2,3 ms | 0,22 ms | 0,83 ms | 0,31 ms | 10 lần | 2,8 lần |
| ARF | 675 ms | 0,15 ms | 0,57 ms | 0,26 ms | ≈ 4.500 lần | ≈ 1.200 lần |
| SGBR | 3.312 ms | 0,57 ms | 1,73 ms | 0,70 ms | ≈ 5.800 lần | ≈ 1.900 lần |

## 5. Dung lượng lưu trữ

### 5.1. Trạng thái phải lưu giữa hai ngày

Trạng thái ở phiên cuối (05/11/2026). Số chính là sau gzip, trong ngoặc là trước khi nén.

| Model | P1-R: model | P2 | P3 (tổng) | gồm: model | gồm: bộ nhớ replay | gồm: phát hiện drift + KS | P3-NR (tổng) |
|---|---|---|---|---|---|---|---|
| SGD | 0,8 kB | 1,0 kB | **359 kB** (615 kB) | 1,0 kB | 303 kB (511 kB) | 56 kB (103 kB) | 359 kB |
| PA | 0,8 kB | 1,0 kB | **359 kB** (615 kB) | 1,0 kB | 303 kB (511 kB) | 56 kB (103 kB) | 359 kB |
| ARF | 13,3 MB (45 MB) | 14,6 MB (50 MB) | **21,1 MB** (77 MB) | 20,8 MB (76 MB) | 0,30 MB | 0,06 MB | 15,1 MB (51 MB) |
| SGBR | 31,9 MB (99 MB) | 35,5 MB (110 MB) | **57,5 MB** (183 MB) | 57,1 MB (183 MB) | 0,30 MB | 0,06 MB | 37,0 MB (114 MB) |

- **Model của P1-R** là cỡ model P1: cùng thuật toán, học 2003–2023, tức 88% số phiên hiện nay. Mình không đo riêng
  model của P1-R.
  - P1-R **không bắt buộc lưu model** giữa hai ngày, vì hôm sau nó dựng lại từ đầu.
  - Đổi lại, nó **bắt buộc giữ toàn bộ lịch sử** (mục 5.2).
- **Bộ nhớ replay của P3** đang giữ 2.360 mẫu, chia thành 5 đoạn: đoạn pretrain, đoạn online đầu tiên, và 3 đoạn mở
  sau 3 lần drift. Mỗi mẫu gồm 21 feature float64, nhãn và chỉ số phiên, tức 184 byte. Phần dữ liệu thô là 434 kB.
- **Phát hiện drift + KS** gồm năm bộ ADWIN và Page-Hinkley (phần Java) và hai cửa sổ KS 200 × 21 (tham chiếu và gần
  nhất).
- **Với model tuyến tính, gần như toàn bộ trạng thái của P3 là bộ nhớ replay và bộ phát hiện**, không phải model.
- **P3-NR hiện vẫn lưu bộ nhớ replay**, vì `ContinualLearner.learn` luôn gọi `memory.add` kể cả khi k = 0. Đây là
  bộ nhớ thừa. Nếu bỏ thì trạng thái của P3-NR tuyến tính chỉ còn khoảng 56 kB. Kết quả dự báo không đổi, vì với k = 0
  bộ nhớ không bao giờ được đọc.
- **Tham chiếu thực tế:** trạng thái demo `final/data/processed/forecast_state.pkl.gz` (SGD P1 + P2 + P3, cộng bộ
  chuẩn hoá và các dự báo đã đưa ra) nặng 555 kB.

### 5.2. Dữ liệu tối thiểu phải lưu (không tính model)

Mỗi ngày mới, pipeline cần tính được feature của phiên t (để dự báo). Pipeline có học còn cần mẫu của phiên t − 1:
feature t − 1, nhãn ln(P_t/P_{t−1}) và σ20 của t − 1. Từ đó, dữ liệu tối thiểu của từng pipeline là:

- **P1-R:** toàn bộ bảng thô đã căn lịch (14 chuỗi, `gold_daily.csv`) từ đầu, vì mỗi ngày nó học lại trên mọi phiên.
- **P2:** chỉ phần đuôi của từng chuỗi thô, đủ để tính feature của t, t − 1 và nhãn của t − 1.
- **P3:** như P2, cộng thêm bộ nhớ replay, hai cửa sổ KS và trạng thái bộ phát hiện drift.
- **P3-NR:** như P3 nhưng không cần bộ nhớ replay.

**Phần đuôi cần giữ được đo, không suy từ công thức.** Script `final/experiment/min_storage.py` làm hai bước:

1. **Dò:** nhiễu từng giá trị của từng chuỗi ở phiên t − k (k = 0…79), tính lại feature, xem từ độ trễ nào trở đi
   feature của t, t − 1 và nhãn của t − 1 không còn đổi. Dò ở hai phiên (2014 và 2026), cả hai cho cùng kết quả.
2. **Kiểm ngược:** chỉ giữ đúng phần đuôi vừa tìm được (phần trước để trống), tính lại ở 25 phiên rải từ 2004 đến 2026.
   Kết quả trùng hệt bản tính trên toàn bộ lịch sử.

Feature được tính bằng `compute` của module-1 (`module-1/features/formulas.py`). Sau refactor 07/12/2026, đây là nơi
duy nhất còn công thức; module-3 không tự tính feature nữa. Bảng thô vẫn đọc từ snapshot qua
`final.snapshot.load_snapshot`. Chạy lại sau khi đổi sang công thức của module-1 cho ra ba file kết quả giống hệt từng
byte so với bản cũ. Cần thêm gói `python-dotenv`, vì `data_agent.config` của module-1 dùng gói này.

| Chuỗi thô | Số phiên cần giữ | Vì sao |
|---|---|---|
| Giá vàng | 22 | `vol_20` của phiên t − 1 cần 20 lợi suất, tức 21 giá; cộng phiên t |
| GPR, GPR threat, GPR act | 32 | Mức nền là trung bình 30 phiên **trước** phiên đang xét, tính cho cả t − 1 |
| CFTC | 22 | `cftc_net_chg_4w` = thay đổi 20 phiên, tính cho cả t − 1 |
| Bạc, lợi suất thực, lợi suất 2 năm, EFFR, DXY, breakeven, dầu, S&P 500, GLD | 7 | Thay đổi 5 phiên, tính cho cả t − 1 |

`gld_flow_5` bằng 0 trong 60 phiên đầu của GLD. Điều kiện này chỉ cần một bộ đếm (1 số nguyên), không cần giữ 60 phiên.

**Dung lượng tối thiểu** (float64, đo ngày 05/11/2026):

| Phần dữ liệu | P1-R | P2 | P3 | P3-NR |
|---|---|---|---|---|
| Bộ chuẩn hoá (21 trung bình + 21 độ lệch chuẩn) | 0,3 kB | 0,3 kB | 0,3 kB | 0,3 kB |
| Dữ liệu thô | **toàn bộ: 5.987 phiên × 14 chuỗi + ngày = 718 kB** | **đuôi: 203 giá trị + 32 ngày + bộ đếm = 1,9 kB** | 1,9 kB | 1,9 kB |
| Bộ nhớ replay (2.360 mẫu × (21 feature + nhãn + chỉ số phiên)) | — | — | 434 kB | — |
| Cửa sổ KS (tham chiếu 200 + gần nhất 200 phiên × 21 feature) | — | — | 67 kB | 67 kB |
| Trạng thái bộ phát hiện drift (5 bộ ADWIN / Page-Hinkley, gzip) | — | — | 14 kB | 14 kB |
| **Tổng** | **719 kB** | **2,2 kB** | **518 kB** | **84 kB** |
| Tăng theo thời gian | +30 kB mỗi năm, không có trần | Không tăng | Chỉ bộ nhớ replay tăng, khi có drift: tối đa 500 mẫu (92 kB) mỗi lần | Không tăng |

- **P1-R gấp P2 khoảng 320 lần**, và khoảng cách này lớn dần theo năm. P2 chỉ cần 2,2 kB dù chạy bao lâu.
- **P3 tốn thêm so với P2 chủ yếu vì bộ nhớ replay** (434 kB, chiếm 84% của P3).
  - Bỏ replay (P3-NR) thì còn 84 kB. Phần còn lại là cửa sổ KS (67 kB) và bộ phát hiện drift (14 kB).
  - Cửa sổ KS chỉ dùng để cảnh báo P(x), không ảnh hưởng dự báo.
- **Bộ nhớ replay có trần nhưng trần tăng theo số lần drift:** 500 × (số lần drift + 2) mẫu. Sau 17,8 năm và 3 lần
  drift, nó giữ 2.360 / 2.500 mẫu.
- **Trên thực tế** bảng `features_daily` của M1 đã giữ sẵn toàn bộ lịch sử, nên hệ thống hiện tại không tốn thêm chỗ
  cho P1-R. Khác biệt nằm ở ràng buộc: P1-R **phụ thuộc** vào việc lịch sử còn đầy đủ và không bị sửa, còn P2 và P3
  thì không.
- **Cộng với model** (mục 5.1) để ra tổng dung lượng:
  - Với model tuyến tính, model chỉ khoảng 1 kB, nên thứ tự vẫn giữ nguyên: P2 < P3-NR < P3 < P1-R.
  - Với model cây, model MOA (13–57 MB) lấn át toàn bộ phần dữ liệu.

### 5.3. Dung lượng tăng theo thời gian

Kích thước model sau gzip, đo ở 6 mốc dọc đoạn online.

| Mốc | Số phiên đã học | ARF P2 | ARF P3 | SGBR P2 | SGBR P3 | Bộ nhớ replay (mẫu) |
|---|---|---|---|---|---|---|
| 02/01/2009 | 0 | 3,9 MB | 3,9 MB | 9,9 MB | 9,9 MB | 500 |
| 25/07/2012 | 897 | 6,0 MB | 6,9 MB | 14,8 MB | 19,1 MB | 1.194 |
| 19/02/2016 | 1.794 | 8,0 MB | 11,1 MB | 18,4 MB | 29,1 MB | 1.500 |
| 17/09/2019 | 2.691 | 10,5 MB | 13,8 MB | 25,0 MB | 38,7 MB | 1.500 |
| 11/04/2023 | 3.588 | 12,7 MB | 17,7 MB | 30,4 MB | 48,9 MB | 2.000 |
| 05/11/2026 | 4.486 | 14,6 MB | 20,8 MB | 35,5 MB | 57,1 MB | 2.359 |

- **Model tuyến tính không đổi kích thước**, luôn khoảng 1 kB.
- **Model cây tăng gần tuyến tính** theo số mẫu đã học, vì cây Hoeffding chỉ mọc thêm nhánh: cơ chế drift nội bộ (cắt,
  thay cây) đã bị tắt ở mọi pipeline theo protocol. Mức tăng mỗi năm:

  | Model | P2 | P3 |
  |---|---|---|
  | ARF | +0,6 MB | +0,95 MB |
  | SGBR | +1,4 MB | +2,65 MB |

  Model của P1-R cũng lớn dần theo lịch sử, nhưng được dựng lại mỗi ngày nên chỉ bằng cỡ một model đã học toàn bộ
  lịch sử một lần.
- **Bộ nhớ replay chỉ tăng khi có drift.** Mỗi đoạn tối đa 500 mẫu, nên trần là 500 × (số lần drift + 2) mẫu. Trong
  17,8 năm có 3 lần drift, bộ nhớ đạt 2.360 mẫu. Đoạn đang mở chưa đầy, nên ở mốc 2019 bộ nhớ đứng yên ở 1.500 mẫu.

## 6. OFF-R (đã bỏ 08/12/2026)

Bản đo đầu có thêm OFF-R: model scikit-learn theo lô train lại toàn bộ lịch sử mỗi ngày (`offline_batch.py`, `offline_refit.py`). Báo cáo không dùng nên đã bỏ khỏi `cost.py` cùng hai file đó; số cũ còn trong lịch sử git (commit `7fe55ff`).

## 7. Kết luận

1. **Thời gian:**
   - Với **model tuyến tính**, mọi cách cập nhật đều tính bằng mili giây. P1-R (3 ms) và P2 (0,23 ms) khác nhau
     không đáng kể khi chạy mỗi ngày một lần.
   - Với **model cây**, P1-R mất 0,7–3,3 s mỗi ngày và tăng thêm 31–144 ms mỗi năm. P2/P3 giữ ở dưới 2 ms. Đây là chỗ
     học tăng dần có lợi thế rõ.
   - Lợi thế càng lớn nếu lịch sử dài hơn, hoặc tần suất dày hơn (theo giờ thì P1-R phải train lại 24 lần mỗi ngày).
   - P3 tốn khoảng 3–4 lần P2. Hai phần chính là replay (≈ 0,5 ms mỗi phiên) và kiểm định KS (≈ 4 ms, mỗi 20 phiên
     một lần).
2. **Dung lượng:**
   - Dữ liệu tối thiểu (không tính model): P1-R 719 kB, tăng 30 kB mỗi năm không có trần; P2 2,2 kB, chỉ là phần
     đuôi 7–32 phiên của từng chuỗi; P3 518 kB, gồm thêm bộ nhớ replay 434 kB; P3-NR 84 kB.
   - Với model tuyến tính, trạng thái P3 (359 kB) lớn hơn model gấp hàng trăm lần, nhưng vẫn nhỏ.
   - Model cây MOA nặng 13–57 MB và tăng 0,6–2,7 MB mỗi năm khi học tăng dần. Nếu chạy lâu dài, cần chính sách giới
     hạn (cắt tỉa cây hoặc dựng lại định kỳ).
3. **Có thể sửa ngay:** P3-NR đang lưu bộ nhớ replay không dùng tới, khoảng 300 kB gzip.
4. **Giới hạn của phép đo:**
   - Một máy, một seed.
   - Tổng chi phí của P1-R được nội suy từ 6 mốc, không chạy thật 4.487 lần.
   - Không tính vào/ra (đọc SQLite, nạp và lưu trạng thái).
   - Hai lần chạy liên tiếp của script lệch nhau khoảng 5% ở thời gian mỗi phiên.

## 8. Chạy lại

Từ `module-3/`, cần `.venv` có CapyMOA và Java. Cả 4 model mất khoảng 4 phút.

```powershell
.venv\Scripts\python.exe -m final.experiment.cost                 # thiết kế A (mặc định, số của báo cáo)
.venv\Scripts\python.exe -m final.experiment.min_storage
.venv\Scripts\python.exe final\results\cost\fig7_pipeline_cost.py
.venv\Scripts\python.exe -m final.experiment.cost --design B      # thiết kế B (cấu hình chạy thật)
.venv\Scripts\python.exe -m final.experiment.min_storage --design B
.venv\Scripts\python.exe final\results\cost\fig7_pipeline_cost.py B
```

Kết quả nằm trong `final/results/cost/A/` hoặc `final/results/cost/B/`:

| File | Nội dung |
|---|---|
| `per_session.csv` | Thời gian từng phiên (µs) và số lời gọi `train` của P2, P3, P3-NR |
| `summary.csv` | Thống kê thời gian theo model × pipeline × loại phiên |
| `retrain.csv` | Thời gian train lại của P1-R ở 6 mốc, tổng nội suy, thời gian pretrain và dự báo |
| `storage.csv` | Dung lượng từng phần trạng thái |
| `growth.csv` | Dung lượng model theo thời gian |
| `run_info.json` | Điều kiện đo và kết quả kiểm tra trùng khớp |
| `fig7_pipeline_cost.py` | Vẽ `results/figures/fig7_pipeline_cost.png` từ `retrain.csv`, `summary.csv`, `min_storage.csv` |
| `min_storage.csv`, `min_storage_windows.csv`, `min_storage.json` | Dữ liệu tối thiểu từng pipeline và số phiên cần giữ của từng chuỗi (`python -m final.experiment.min_storage`) |

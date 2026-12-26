# p3_trials — thử nghiệm phụ quanh bộ phát hiện drift và replay của P3

> **Bổ sung sau kết quả, chỉ để đối chiếu (L10).** Không thay code chính (`final/experiment/continual.py`, `runner.py`, các file config giữ nguyên). Mỗi file kế thừa lớp của `final/` trong file riêng và tự kiểm tra trước khi chạy: với tham số gốc, nó tái tạo đúng kết quả P3 đã lưu.
>
> Kết quả nằm trong `results/<tên>/`. MAE là trung bình 5 seed trên toàn bộ dữ liệu test. p là Diebold–Mariano trên chuỗi lỗi gộp seed, có hiệu chỉnh Holm.

Chạy từ `module-3/`:

```
.venv\Scripts\python.exe -m experiments.p3_trials.<tên> [--workers 6]
```

`scaled_relation` có thêm `--summary`, chỉ tổng hợp và vẽ lại.

## Mốc so sánh (MAE, 5 seed)

| model | P1 | P2 | P3 | P3 không replay (k=0) |
|---|---|---|---|---|
| SGD | 0.7767 | 0.7761 | 0.7767 | 0.7760 |
| PA | 0.7870 | 0.7841 | 0.7881 | 0.7837 |
| ARF | 0.7807 | 0.7819 | 0.7846 | 0.7818 |
| SGBR | 0.8285 | 0.8206 | 0.8281 | 0.8261 |

Dự báo bằng 0: 0.7772.

## 1. `scaled_relation.py`: kênh quan hệ trên lỗi chuẩn hoá

Kênh quan hệ gốc dùng `|e| / error_scale`, với error_scale = 3·std(y pretrain). Thử thay bằng `|e| / σ20 / z_scale`, tức lỗi theo thang z. Có 4 biến thể: `goc`, `z_all` (z cho mọi kênh), `z_only` (chỉ kênh quan hệ, dạng z) và `raw_only` (chỉ kênh quan hệ, dạng thô).

- `z_only`: 0 lần báo drift ở mọi model và seed. Khi bỏ phần biến động bằng σ20, lỗi không còn thay đổi đủ để ADWIN hay PH bắt được.
- `z_all`: mọi lần báo đều đến từ kênh volatility (15/15).
- `raw_only`: cho đúng các ngày của bản gốc.
- Hệ quả: drift mà P3 bắt được là thay đổi của P(Y) (biến động), không phải P(Y|X).

## 2. `p3_best_f1.py`: P3 với bộ detector khớp D8 nhất

Bộ tham số: clock ADWIN 4, δ 0.2, λ lỗi 3, λ mean 10, cooldown 50. Đây là F1 cao nhất trong lưới 384 cấu hình so với 7 ranh giới D8.

Kết quả detector:
- SGD và PA: 11 lần báo, trúng 4/7, precision 0.364, recall 0.571, F1 0.444, độ trễ trung vị khoảng 20 ngày.
- ARF và SGBR: kém hơn, vì lỗi của hai model này phụ thuộc seed.

| model | có replay (k=2) | không replay (k=0) |
|---|---|---|
| SGD | 0.7761 | 0.7760 |
| PA | 0.7850 | 0.7838 |
| ARF | 0.7841 | 0.7837 |
| SGBR | 0.8303 | 0.8278 |

Bắt drift sát D8 hơn không làm MAE tốt hơn P2 hay P3 không replay. Riêng PA và ARF, bỏ replay vẫn là thay đổi có ích nhất.

## 3. `p3_recent.py`: thay replay bằng ôn 3 mẫu gần nhất

Trong cửa sổ boost sau drift, model học lại 2 mẫu t−2 và t−1, rồi học mẫu mới ×boost_m. k = 0.

| model | MAE |
|---|---|
| SGD | 0.7760 |
| PA | 0.7838 |
| ARF | 0.7824 |
| SGBR | 0.8263 |

Không khác P3 không replay một cách có ý nghĩa (mọi p Holm bằng 1). So với P3 có replay, chỉ PA tốt hơn có ý nghĩa (p Holm 0.003), và đó là nhờ bỏ replay.

## 4. `p3_repeat.py`: học mẫu mới nhiều lần

Học mẫu mới r lần ở trạng thái thường và 8 lần trong cửa sổ sau drift. k = 0.

| model | ×2 / ×8 | ×1 / ×8 | ×2, không phản ứng drift |
|---|---|---|---|
| SGD | 0.7757 | 0.7758 | 0.7759 |
| PA | 0.7867 | 0.7852 | 0.7854 |
| ARF | 0.7855 | 0.7825 | 0.7857 |
| SGBR | 0.8430 | 0.8302 | 0.8410 |

- SGD: tốt hơn P2 khoảng 0.05% ở cả 5 seed, nhưng không có ý nghĩa (p Holm bằng 1).
- PA, ARF, SGBR: học lặp làm kém đi. Với ARF và SGBR, ×2 thường xuyên kém có ý nghĩa (p Holm < 1e-3).
- Gấp 8 lần sau drift gần như không tác động. Phần gây hại là học lặp ở trạng thái thường.

## 5. `cl_tasks.py`: continual learning theo task, task = đoạn giữa hai drift P3 phát hiện

Model đứng yên trong suốt một task. Khi P3 xác nhận drift, model học cả task vừa hết rồi lại đứng yên dự báo task kế. Ranh giới lấy từ `drift_events.csv` của P3 chính (cùng model, cùng seed), mỗi lượt có 4–5 task. Có và không replay dùng chung ranh giới.

Kiểm tra: P3 chạy lại với drift ép đúng ngày tái tạo đúng P3 chính. Model cuối của `seq_k2` trùng model cuối của P3, vì nó học đúng chuỗi mẫu đó, chỉ khác thời điểm học.

Các cột:
- **MAE**: dự báo trên toàn bộ test, ×100.
- **ACC**: MAE trung bình trên đề thi D5 của mọi task, đo bằng model sau task cuối.
- **BWT**: MAE cuối trừ MAE ngay sau khi học task đó. BWT > 0 nghĩa là quên.

| model | seq_k2 | seq_k0 | ep5_k2 | ep5_k0 | P1 | P2 | BWT seq k2 / k0 | BWT ep5 k2 / k0 |
|---|---|---|---|---|---|---|---|---|
| SGD | 0.7768 | 0.7764 | 0.7799 | 0.7771 | 0.7767 | 0.7761 | −0.005 / −0.001 | −0.000 / −0.001 |
| PA | 0.7900 | 0.7869 | 0.7952 | 0.7939 | 0.7870 | 0.7841 | −0.004 / +0.003 | −0.000 / +0.005 |
| ARF | 0.7857 | 0.7833 | 0.7950 | 0.7917 | 0.7807 | 0.7819 | +0.003 / +0.011 | +0.008 / +0.004 |
| SGBR | 0.8257 | 0.8245 | 0.8457 | 0.8504 | 0.8285 | 0.8206 | −0.006 / +0.010 | −0.019 / +0.043 |

Biến thể:
- `seq_k2`: theo thứ tự thời gian, đủ cơ chế P3.
- `seq_k0`: như `seq_k2`, không replay.
- `ep5_k2` / `ep5_k0`: xáo trộn trong task, 5 epoch, có / không replay.

Nhận xét:
- **CL theo task không thắng P2 ở model nào.** Kiểu `seq` gần như ngang P1, vì model đứng yên cả task đầu (2009–2011) và mỗi lượt chỉ được cập nhật 3–4 lần.
- **5 epoch làm kém đi có ý nghĩa** ở mọi model (p Holm < 0.05 so với P2), do học thuộc nhiễu trong task.
- **Gần như không có quên.** |BWT| ≤ 0.011 trên MAE khoảng 0.86, tức dưới 1,3%. Ngoại lệ duy nhất là SGBR 5 epoch không replay, BWT +0.043 (khoảng 5%); replay kéo về −0.019 nhưng MAE dự báo vẫn kém.
- **Replay chỉ có ích khi có quên để chống.** Ở dữ liệu này các task hầu như không khác nhau về P(Y|X), nên ôn mẫu cũ chỉ thêm nhiễu cũ. Với `seq`, k = 2 kém k = 0 ở cả 4 model; PA kém có ý nghĩa (p Holm 0.0001 so với P2).

## Thử nghiệm đã xoá (chỉ còn ghi chép)

`fast_drift.py` và `drift_search.py` đã bị xoá nhầm. Code chính không bị ảnh hưởng. Kết quả chính:

- **Độ trễ L0.** ADWIN của MOA chỉ kiểm tra mỗi 32 phần tử. Đặt clock 16 thì độ trễ giảm từ 38 xuống 20 ngày, còn 3 drift và 1 báo nhầm. Một oracle báo trễ đúng 15 ngày chỉ cho P3 tốt hơn P2 0.17%.
- **Lưới 384 cấu hình.** F1 cao nhất là 0.444. Ranh giới D8 thứ 4 không cấu hình nào bắt được, 0/384.

Hai thử nghiệm này cùng cho thấy chỉnh detector không đổi được MAE.

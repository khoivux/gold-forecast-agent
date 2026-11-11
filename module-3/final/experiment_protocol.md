# Yêu cầu thử nghiệm — Offline vs Online vs Online + Continual (log return)

> **Trạng thái: ĐÃ CHỐT YÊU CẦU ngày 10/11/2026** (sửa thiết kế P3 cùng ngày, mục 3.6; **mở rộng ra 4 model** cùng
> ngày, mục 3.1 / D14; chốt phép thử độ vững, số seed, đề thi của thiết kế B ngày 11/11/2026, mục 5 / D12). Ba pipeline × **bốn model** (SGDRegressor-Huber, PassiveAggressiveRegressor, ARF-Reg, SGBR);
> trong mỗi model, ba pipeline dùng **cùng một thuật toán từ pretrain đến online** và cùng bộ siêu tham số; hai thiết kế đánh giá (A chính: test 2009–2026, 4.487 phiên;
> B phụ: test 2024–2026, 716 phiên — mục 3.5); bốn thước đo DA/MSE/MAE/RMSE (MAE chính); z-score đóng băng ở cuối
> đoạn trước test. Mọi quyết định D1–D14 (mục 4b) và cách đặt tham số riêng của P3 (mục 3.6) đã chốt. Chỉ còn **giá
> trị** cụ thể: siêu tham số chung (D3) và tham số P3 — quyết bằng thử nghiệm trên 2003–2008 / dữ liệu giả lập, ghi lại
> khi viết code. Quy tắc L10: không sửa yêu cầu dựa trên
> kết quả 2009+.
>
> Đường dẫn tính từ thư mục `module-3/`. Dữ liệu và feature: xem `final/data/feature_shortlist.md`.

## 1. Mục tiêu

So sánh **ba cách học** trên cùng một bài toán dự báo lợi suất log của vàng theo ngày, để trả lời:

1. Mô hình **được cập nhật online** có tốt hơn mô hình **offline không cập nhật** khi quan hệ thị trường thay đổi
   (concept drift) không?
2. **Lớp continual learning** (replay luôn bật + phát hiện drift và phản ứng) có cải thiện thêm so với online thuần không,
   về độ chính xác và về khả năng không quên các chế độ thị trường cũ?

## 2. Ba pipeline

| # | Pipeline | Sau 01/01/2009 làm gì | Tương ứng code cũ |
|---|---|---|---|
| P1 | **Offline** | Dùng nguyên mô hình đã học trên 2003–2008, **không học thêm** | STATIC (`experiments/experiments/offline_vs_online.py`, vòng 17) |
| P2 | **Online thuần** | Mỗi phiên: dự báo → khi có nhãn thì cập nhật mô hình (một lời gọi `train`) | M2 (`experiments/experiments/run_experiment.py`; code cũ chỉ có PassiveAggressive, bản final chạy 4 model — mục 3.1) |
| P3 | **Online + continual** | Như P2, **cộng thêm hai cơ chế luôn hoạt động** (sửa 10/11/2026, mục 3.6): (1) **replay** — mỗi phiên, sau khi học mẫu mới, ôn lại k mẫu cũ từ bộ nhớ; (2) **phản ứng khi drift** — bộ phát hiện theo dõi cả drift quan hệ và drift của chính lợi suất; khi xác nhận drift thì mở đoạn nhớ mới và tăng tốc học tạm thời | M3 (`experiments/continual/`) — **khác thiết kế cũ**, xem mục 3.6 |

Điểm khác với code cũ (bắt buộc sửa): ở code cũ, **M3 không xuất phát từ trọng số pretrain** (học từ 0 từ
M1a) và **STATIC chạy ở script riêng**. Bản final: cả ba **cùng điểm xuất phát** và **chạy chung một lượt** (mục 3).

## 3. Ba yêu cầu bắt buộc: cùng model · cùng siêu tham số · cùng tập test

Ba yêu cầu: 3.1 (model, kèm lý do chọn hàm mất mát ở 3.3), 3.2 (siêu tham số), 3.4 (tập test).
Mục đích: **trong cùng một model**, chênh lệch giữa P1 và P2 chỉ đến từ **có cập nhật hay không**; chênh lệch giữa P2
và P3 chỉ đến từ **lớp continual**. Mọi thứ khác phải giống hệt nhau. Ba yêu cầu áp dụng **riêng cho từng model** trong
4 model; giữa các model thì khác nhau (đó là điều muốn thấy: kết luận có lặp lại qua nhiều họ model không).

### 3.1 Cùng một model — 4 model, mỗi model một thuật toán từ pretrain đến online (chốt 10/11/2026)

**Nguyên tắc (KhanhDQ, 10/11/2026):** offline và online phải là **y hệt một thuật toán**, từ bước pretrain đến bước
online. Vì mọi model dưới đây đều học **từng mẫu một**, nên:
- **Pretrain** = cho chính model đó học tuần tự các phiên 2003–2008 (lời gọi `train` / `partial_fit` từng phiên).
- **P1** = ảnh chụp model sau pretrain, từ đó **không gọi `train` nữa**.
- **P2 / P3** = cũng model đó, **tiếp tục gọi `train`** mỗi phiên.

Không dùng thuật toán fit theo lô riêng cho pretrain (bỏ `HuberRegressor` của bản trước): fit theo lô và học từng mẫu
là hai thuật toán khác nhau, trọng số xuất phát sẽ không phải của chính learner online.

| # | Model | Họ | Thư viện | Hàm mất mát | Pretrain 2003–2008 |
|---|---|---|---|---|---|
| M-SGD | **SGDRegressor** | Tuyến tính ŷ = w·x + b | `sklearn.linear_model.SGDRegressor(loss="huber", learning_rate="constant", penalty="l2")` qua `partial_fit` (chính là thứ `capymoa.regressor.SGDRegressor` bọc bên trong) | **Huber** (mục 3.3) | Nhiều vòng (số vòng là siêu tham số, D3), không xáo trộn thứ tự |
| M-PA | **PassiveAggressiveRegressor** (PA-I) | Tuyến tính | `sklearn.linear_model.SGDRegressor(loss="epsilon_insensitive", learning_rate="pa1", penalty=None, eta0=C, epsilon=ε)` — đúng cấu hình `capymoa.regressor.PassiveAggressiveRegressor` dùng, nhưng mở được ε (CapyMOA khoá ε = 0,1). Không dùng lớp `sklearn.linear_model.PassiveAggressiveRegressor` (bị bỏ ở scikit-learn 1.10) | **Epsilon-insensitive** (thuật toán PA chỉ đi với hàm này) | Nhiều vòng như M-SGD |
| M-ARF | **AdaptiveRandomForestRegressor** | Rừng cây Hoeffding (lá là mô hình tuyến tính) | `capymoa.regressor.AdaptiveRandomForestRegressor` (MOA, Java), cây `ARFFIMTDD` | Giảm phương sai (bình phương) khi tách nhánh | **Một vòng** |
| M-SGBR | **StreamingGradientBoostedRegression** | Boosting cây Hoeffding | `capymoa.regressor.StreamingGradientBoostedRegression` (MOA), cây gốc `OzaBag` + `FIMTDD` | Bình phương (boosting theo gradient) | **Một vòng** |

**Vì sao cây chỉ pretrain một vòng:** cây Hoeffding quyết định tách nhánh khi "đã thấy đủ mẫu" (giới hạn Hoeffding).
Cho học lại cùng một mẫu nhiều vòng thì cây đếm trùng, tưởng có nhiều bằng chứng hơn thực tế, nên tách nhánh sai.
Model tuyến tính không có vấn đề này (nhiều vòng = hội tụ tốt hơn).

**Tắt cơ chế drift có sẵn bên trong model (bắt buộc, cả ba pipeline):** ARF và cây FIMTDD tự có bộ phát hiện drift
(ADWIN cho từng cây của ARF; Page-Hinkley thay cây con của FIMTDD). Nếu để bật, P2 của hai model cây không còn là
"online thuần" và lẫn với lớp continual của P3. Cấu hình bắt buộc:
- M-ARF: `disable_drift_detection=True`, `disable_background_learner=True`, cây `ARFFIMTDD(page_hinckley_threshold=10**9,
  learning_ratio_const=True)`.
- M-SGBR: cây gốc `trees.FIMTDD ... -h 1000000000` (ngưỡng Page-Hinkley vô cùng lớn = không bao giờ báo).
- `learning_ratio_const=True` (bước học của mô hình tuyến tính ở lá giữ cố định): mặc định của MOA cho bước học này
  **giảm dần**, tức model tự đóng băng theo thời gian — cùng lý do bản final cấm `learning_rate="invscaling"` ở M-SGD.

Đã thử trên dữ liệu giả lập (10/11/2026, chỉ kiểm khả năng chạy, không xem dữ liệu vàng): với cấu hình trên, cả 4 model
(1) chụp được bản sao độc lập (sklearn: `deepcopy`; MOA: `moa_learner.copy()`), bản sao không đổi khi bản gốc học
tiếp; (2) học online có làm dự báo thay đổi; (3) cùng seed cho kết quả y hệt. Đã loại: SOKNL (bản sao không độc lập),
ORTO và StochasticGradientTree (500 mẫu online không đổi dự báo), HuberRegressor (chỉ fit theo lô).

**Trong mỗi model:**
- **Cùng điểm xuất phát:** P1, P2, P3 bắt đầu từ **cùng một ảnh chụp** sau pretrain 2003–2008 (học một lần, chụp ba
  bản). P3 không dựng mô hình thứ hai: nó cập nhật **chính model đó** (mục 3.6).
- **Cùng cách dự báo:** M-SGD và M-PA nếu dùng Polyak averaging (dự báo bằng trọng số trung bình w̄) thì áp dụng cho cả
  P2 và P3; với P1, w̄ = w. M-ARF và M-SGBR không có Polyak.
- **Cùng đầu vào và nhãn cho cả 4 model:** cùng 21 feature, cùng z-score đóng băng kẹp ±3σ (D4), cùng nhãn chia σ20 khi
  học. Cây không cần chuẩn hoá nhưng vẫn dùng chung để mọi model thấy đúng một dữ liệu.

### 3.2 Cùng một bộ siêu tham số

- **Mỗi model** tune **một lần, chỉ trên 2003–2008**, rồi áp dụng **nguyên bộ** cho cả ba pipeline của model đó. Không
  tune riêng từng pipeline, không tune trên 2009+. Bốn model tune độc lập với nhau, cùng một cách làm (D3).
- Chung cho cả 4 model: z-score đóng băng kẹp ±3σ (D4); học trên y/σ20, chấm điểm trên y gốc.
- **Tham số dùng chung giữa các model (chốt 11/11/2026, KhanhDQ):** tham số nào nhiều model cùng có thì các model
  đó dùng **cùng một giá trị**; chỉ tham số riêng của một model mới tune riêng. Cụ thể:
  - cả 4 model: tham số lớp continual k, m, N (và mọi tham số continual khác, vốn đã chung);
  - M-SGD và M-PA: số vòng pretrain, Polyak (có / không, decay);
  - M-ARF và M-SGBR: grace period, split confidence của cây Hoeffding.

  Cách chọn giá trị chung (D3): với mỗi giá trị, mỗi model chọn tham số riêng tốt nhất của mình; điểm của giá trị =
  trung bình qua các model của MAE / MAE nhỏ nhất của chính model đó (để so được giữa các model khác thang), theo
  pipeline của bước (hình dạng → P1, tốc độ → P2, continual → P3). Tham số cùng tên nhưng khác nghĩa không tính là
  dùng chung: `epsilon` (δ của Huber ở M-SGD, vùng bỏ qua ε ở M-PA), `eta0` (bước học η ở M-SGD, bước tối đa C ở M-PA).
- Siêu tham số riêng từng model (giá trị do lần tune quyết định, ghi lại kèm commit). Cột "Chọn theo" theo quy tắc D3:
  tham số **hình dạng model** chọn theo MAE của P1, tham số **tốc độ cập nhật** chọn theo MAE của P2.

  | Model | Tham số | Ý nghĩa | Chọn theo | Tham khảo |
  |---|---|---|---|---|
  | M-SGD | **δ của Huber** (`epsilon`) | Sai số nhỏ hơn δ phạt bình phương, lớn hơn δ phạt tuyến tính | P1 | 1,5 σ20 (code cũ) |
  | M-SGD | Regularization α (L2) | Chống quá khớp | P1 | 1e-4 |
  | M-SGD | Số vòng pretrain | Hội tụ trên 2003–2008 | P1 | — |
  | M-SGD | **Bước học η** (cố định) | Mỗi lần cập nhật nhích bao nhiêu = tốc độ "quên dần" | P2 | 1e-4 |
  | M-SGD | Polyak có / không, decay | Độ mượt của trọng số dùng để dự báo | P2 | 0,95 |
  | M-PA | **ε** | Vùng sai số bỏ qua, không cập nhật | P1 | 0,5 (code cũ, 8 feature) |
  | M-PA | Số vòng pretrain | | P1 | — |
  | M-PA | **C** (`eta0`, bước tối đa) | Mỗi lần cập nhật nhích tối đa bao nhiêu | P2 | — |
  | M-PA | Polyak có / không, decay | | P2 | 0,95 |
  | M-ARF | Số cây, tỉ lệ feature mỗi cây | Độ lớn rừng | P1 | 10 cây (code cũ vòng 31); 0,6 |
  | M-ARF | Grace period, split confidence | Cây tách nhánh nhanh hay chậm | P1 | 50; 0,01 |
  | M-ARF | λ (Poisson của online bagging) | Mỗi mẫu được học mấy lần trung bình | P2 | 6 |
  | M-ARF | Bước học ở lá (`learning_ratio`, cố định) | Mô hình tuyến tính ở lá nhích bao nhiêu | P2 | 0,02 |
  | M-SGBR | Số vòng boosting, kích thước OzaBag | Độ lớn model | P1 | 10; 10 |
  | M-SGBR | Grace period, split confidence của cây gốc | | P1 | 50; 0,01 |
  | M-SGBR | Tỉ lệ feature | | P1 | 75% |
  | M-SGBR | `learning_rate` của boosting | Mỗi cây góp bao nhiêu | P2 | 1,0 |

  Lưới cụ thể giữ nhỏ (2–4 giá trị mỗi tham số), ghi lại khi viết code tune. Không lấy lại số cũ (số cũ là của
  PassiveAggressive, 8 feature). Không dùng bước học giảm dần (`learning_rate="invscaling"` ở SGD, `learning_ratio_const=False`
  ở cây): bước học giảm về 0 thì mô hình online tự đóng băng.
- Tham số **riêng của lớp continual** (chỉ P3 có): liệt kê ở mục 3.6; chốt trước khi chạy, không chỉnh theo kết quả 2009+.
- **Chuẩn hoá feature: ĐÓNG BĂNG ở cuối 2008 cho cả ba pipeline** (chốt 10/11/2026; thiết kế B ở mục 3.5 đóng băng ở
  cuối 2023). Trung bình / độ lệch chuẩn của
  từng feature lấy trên đoạn pretrain rồi giữ nguyên suốt đoạn test (code cũ có `freeze_scaling_after`). Lý do: nếu
  bộ chuẩn hoá tiếp tục cập nhật, P1 "đóng băng" vẫn được chuẩn hoá lại đầu vào theo thống kê mới — tức là đã thích
  nghi một phần — làm mờ chênh lệch cần đo. Như vậy thứ khác nhau duy nhất giữa ba pipeline là **trọng số**.

### 3.3 Vì sao chọn Huber cho M-SGD (thuộc yêu cầu 3.1)

Áp dụng cho M-SGD — model tuyến tính chính. M-PA buộc dùng epsilon-insensitive (đó là định nghĩa của thuật toán PA);
hai model cây tách nhánh theo bình phương sai số. Hàm mất mát khác nhau **giữa các model** là chấp nhận được, vì
yêu cầu "giống hệt" chỉ áp dụng **giữa ba pipeline trong cùng một model**.

Lợi suất vàng theo ngày có **đuôi dày** (kurtosis 6,0): đa số ngày dao động nhỏ, thỉnh thoảng có ngày cực đoan
(−11,4% ngày 30/01/2026, +8,6% ngày 17/09/2008). Hàm mất mát quyết định mô hình "nghe" những ngày đó đến đâu:

| Hàm mất mát | Phạt sai số e | Ngày cực đoan | Ước lượng hướng tới | Hợp với thước đo |
|---|---|---|---|---|
| Bình phương (L2) | e² | Ảnh hưởng **rất lớn** (sai 5σ phạt gấp 25 lần sai 1σ) → vài ngày kéo lệch cả trọng số | Trung bình | MSE, RMSE |
| Tuyệt đối (L1) | \|e\| | Ảnh hưởng vừa phải | Trung vị | MAE |
| **Huber** | e²/2 nếu \|e\| ≤ δ; δ·(\|e\| − δ/2) nếu lớn hơn | **Bị chặn**: ngày thường học như L2, ngày cực đoan chỉ đẩy một lực tối đa δ | Giữa trung bình và trung vị | **Cả MAE lẫn MSE/RMSE** |
| Epsilon-insensitive (PassiveAggressive) | 0 nếu \|e\| ≤ ε; \|e\| − ε nếu lớn hơn | Như L1 | Không trùng thước đo nào | Không trực tiếp |

Lý do chọn Huber:
1. **Hợp với bộ thước đo đã chọn:** đánh giá đồng thời MAE (giống L1) và MSE/RMSE (giống L2); Huber nằm giữa nên không
   tối ưu lệch về một phía.
2. **Bền với ngày cực đoan:** cập nhật online w ← w + η·ψ(e)·x với ψ(e) = e khi |e| ≤ δ, = δ·sign(e) khi lớn hơn —
   một ngày cú sốc không thể kéo trọng số đi xa. Đặc biệt quan trọng cho học online vì mỗi phiên chỉ học một mẫu.
3. **Một hàm mất mát cho cả ba pipeline:** pretrain và cập nhật online là cùng một SGD loss Huber, nên trọng số
   pretrain nạp vào P2/P3 là điểm xuất phát đúng nghĩa. Code cũ lệch chỗ này (pretrain Huber, online PassiveAggressive).
4. **Dễ giải thích:** nhãn đã chia σ20, nên δ = 1,5 nghĩa là "sai quá 1,5 lần độ biến động bình thường thì coi là
   ngày bất thường".

Đánh đổi chấp nhận: epsilon-insensitive bỏ qua sai số nhỏ nên ít "chạy theo nhiễu" hơn — Huber không có vùng im lặng,
nên **bước học η phải nhỏ** (tune trên 2003–2008) để mô hình không rung theo từng ngày; Polyak averaging giúp thêm việc
này. Không hàm mất mát nào tối ưu trực tiếp **DA** (đúng chiều); DA là thước đo phụ của chất lượng dự báo.

### 3.4 Cùng một tập test (thiết kế chính A — mục 3.5)

- **Dữ liệu:** snapshot `final/data/snapshot_2026-11-06/`, đọc qua `final.data_pipeline.snapshot.load_snapshot()`
  (kiểm tra SHA-256). Không tải thêm, không dùng dữ liệu "sống" trong `final/data/processed/`.
- **Đoạn pretrain / tune:** 18/02/2003 → 31/12/2008, **1.469 phiên** (phiên đầu tiên có đủ 21 feature → hết 2008).
- **Đoạn test:** **02/01/2009 → 05/11/2026, 4.487 phiên** — mọi phiên có `target_return` (phiên 06/11/2026 chưa có
  nhãn).
- **Cùng từng phiên:** mỗi pipeline phải có đúng một dự báo cho **mọi** phiên của đoạn test; số phiên được chấm của
  ba pipeline **bằng nhau tuyệt đối**. Thiếu một phiên ở bất kỳ pipeline nào → lỗi, không được bỏ qua.
- **Cùng luật thông tin:** dự báo cho phiên t (lợi suất t → t+1) chỉ được dùng dữ liệu đến phiên t. Nhãn của phiên t
  chỉ được dùng để học **sau khi** đã chấm điểm (test-then-train, hàng đợi trễ h = 1 phiên).
- **Một lượt chạy chung:** ba pipeline đi chung một lượt theo thời gian; sai số **ghép cặp từng phiên** để làm kiểm
  định Diebold–Mariano.
- **Cùng nhãn và cùng thang chấm:** `target_return` gốc (không chia σ20, không quy USD).

### 3.5 Hai thiết kế đánh giá (chốt 10/11/2026: dùng cả hai)

Cả hai thiết kế giữ nguyên ba yêu cầu: **cùng model, cùng bộ siêu tham số (do D3 chọn trên 2003–2008, dùng nguyên cho
cả hai thiết kế, không tune lại), cùng tập test cho ba pipeline**. Khác nhau ở mốc bắt đầu test và lượng dữ liệu mỗi
pipeline được học trước đó.

| | **A — Thiết kế chính: "qua nhiều chế độ thị trường"** | **B — Phân tích phụ: "kịch bản triển khai 2024"** |
|---|---|---|
| Câu hỏi | Qua 17 năm có nhiều drift, cách học nào chịu drift và quên tốt hơn? | Nếu triển khai cuối 2023, sau ~3 năm cách nào tốt hơn? |
| P1 Offline | Pretrain trên 2003–2008, đóng băng | Pretrain trên **2003–2023** (cùng cách: tuyến tính nhiều vòng, cây một vòng), đóng băng |
| P2 Online | Từ ảnh chụp pretrain 2003–2008, học online từ 2009 | Từ ảnh chụp pretrain 2003–2008, học online **2009–2023 (không chấm điểm)**, tiếp tục học trong đoạn test |
| P3 Online + continual | Như P2, có lớp continual từ 2009 | Như P2; lớp continual hoạt động suốt 2009–2023 và trong đoạn test |
| Bộ chuẩn hoá (đóng băng, dùng chung ba pipeline) | Tính trên 2003–2008 | Tính trên **2003–2023** (toàn bộ đoạn trước test) |
| Tập test | **02/01/2009 → 05/11/2026, 4.487 phiên**, 8 chế độ | **02/01/2024 → 05/11/2026, 716 phiên**, ~1 chế độ |
| Thông tin lúc bắt đầu test | P1 chỉ biết đến 2008; P2/P3 cập nhật dần | **Ngang nhau:** cả ba đã "biết" dữ liệu đến hết 2023 |
| Thước đo | Đủ mục 4 (DA, MSE, MAE, RMSE; theo chế độ; tuổi mô hình; drift; quên; chi phí) | DA, MSE, MAE, RMSE + kiểm định; số lần drift của P3 theo từng loại. **Không đo quên** (chỉ ~1 chế độ trong test) |
| Cách diễn giải | Kết luận chính của luận văn | **Mô tả**, ghi rõ sức thống kê thấp: 716 phiên → sai số chuẩn của kiểm định lớn hơn ~2,5 lần so với A |

Ghi chú cho thiết kế B:
- **Không có phiên đề thi D5** (chốt 11/11/2026): B không đo quên, nên mọi phiên (2009–2023 và đoạn test) đều được
  học bình thường. Cũng áp dụng cho các mốc chia ở mục 5.3.
- **Lỗi roll GC=F dồn vào đoạn test** (2024 +5,6%/năm, 2025 +3,8%, 2026 +2,7%) → bắt buộc báo cáo kèm bản loại phiên roll.
- Bộ chuẩn hoá tính trên 2003–2023 không rò rỉ: toàn bộ đoạn đó là dữ liệu học, chỉ đoạn 2024+ được chấm điểm.
- P1 của B ứng với cách triển khai thông thường (train trên toàn bộ lịch sử rồi dùng), nên trả lời trực tiếp câu hỏi
  "offline có bị thiệt vì mô hình quá cũ không".

Lý do A là chính (không dùng chia kiểu 80/20): câu hỏi của luận văn là về drift và quên, cần đoạn test dài, nhiều chế
độ; với học online, đánh giá prequential cho mỗi phiên vừa là test vừa là train (Gama và cộng sự, 2013); văn liệu dự
báo lợi suất cũng đánh giá ngoài mẫu trên phần lớn chiều dài mẫu với cửa sổ mở rộng (Welch & Goyal, 2008); và chênh
lệch giữa các pipeline nhỏ (~0,3% MAE ở code cũ) cần nhiều phiên test về số tuyệt đối mới phân biệt được với nhiễu.

### 3.6 Thiết kế P3 (online + continual) — sửa ngày 10/11/2026

**Vì sao sửa:** thiết kế cũ chỉ khác P2 khi có mô hình ứng viên thắng cửa kiểm; ở code cũ cả 5 ứng viên đều bị loại nên
P3 cũ chạy y như online thuần — so P2 với P3 không đo được gì về continual learning. Continual learning đúng nghĩa là
**liên tục học cái mới mà vẫn giữ cái cũ**, với cơ chế giữ cái cũ **luôn hoạt động**.

**P3 = P2 + hai cơ chế:**

1. **Replay (ôn tập) luôn bật** (Rolnick et al. 2019; Chaudhry et al. 2019):
   - Bộ nhớ chia **đoạn** theo các lần drift **P3 tự phát hiện** (không dùng 8 chế độ của D8). Mỗi đoạn giữ một mẫu đều
     bằng reservoir sampling.
   - Mỗi phiên: học mẫu mới như P2, **rồi học thêm k mẫu cũ** lấy từ bộ nhớ (các đoạn trước), xác suất lấy giảm theo
     tuổi nhưng có sàn để đoạn cũ không bao giờ biến mất.
   - Mẫu là phiên **đề thi D5** không bao giờ được đưa vào bộ nhớ.
2. **Phản ứng khi drift:** khi xác nhận drift → mở đoạn nhớ mới; **tăng tốc học** trong N phiên bằng cách cho model
   học mẫu mới **m lần** (m lời gọi `train` thay vì 1) để thích nghi nhanh; M-SGD / M-PA đặt lại trung bình Polyak
   (w̄ = w) nếu có dùng Polyak.

**Lớp continual dùng chung cho cả 4 model (chốt 10/11/2026):** replay và tăng tốc học đều chỉ là **thêm lời gọi
`train`** (ôn mẫu cũ, học mẫu mới nhiều lần), không sửa bên trong model. Nhờ vậy cùng một lớp continual, cùng tham số
k, m, N, áp được nguyên vẹn cho cả tuyến tính lẫn cây, và P3 khác P2 đúng ở các lời gọi `train` thêm đó. (Với
M-SGD, học m lần ≈ bước học ×m; với cây, ≈ mẫu mới nặng gấp m lần.) Bộ phát hiện drift chạy trên sai số **của chính
model đó**, nên mỗi model có các mốc drift riêng; ghi lại để so (D9).

**Bộ phát hiện drift của P3 — theo dõi cả hai dạng drift:**

| Theo dõi | Bắt dạng drift nào | Cách | Quyền |
|---|---|---|---|
| \|sai số\| của chính P3 (thang gốc) | **Quan hệ feature → lợi suất đổi**, P(y \| x) | ADWIN + Page-Hinkley một phía (như code cũ) | Xác nhận drift |
| Trung bình lợi suất | **Xu hướng của chính lợi suất đổi**, P(y) | **CUSUM / Page-Hinkley hai phía trên độ lệch r_t − μ₀** (cộng dồn độ lệch so với trung bình tham chiếu μ₀ của đoạn hiện tại — không cộng dồn log return thô, vì đó là log giá, luôn trôi) | Xác nhận drift |
| Độ biến động lợi suất | **Mức sóng gió đổi**, P(y) | ADWIN trên \|r_t\| | Xác nhận drift |
| Phân phối feature | Đầu vào đổi, P(x) | Kiểm định KS (như code cũ) | Chỉ cảnh báo |

Quy tắc chung: khởi động 200 phiên, nghỉ 50 phiên sau mỗi drift, ghi lại **loại** drift để so với mốc lịch sử (D9).
Lưu ý: đổi trung bình lợi suất rất khó phát hiện nhanh (trung bình ~0,04%/phiên so với nhiễu ~1,16%) — có thể cần hàng
trăm đến hàng nghìn phiên; đổi độ biến động thì nhanh hơn nhiều.

**P2 không có bộ phát hiện drift, không replay, không tăng tốc** (online thuần); với M-ARF / M-SGBR, cơ chế drift có
sẵn bên trong model bị tắt ở cả ba pipeline (mục 3.1). Code cũ cho cả M1a/M2 phản xạ đặt lại Polyak khi drift — bản
final bỏ phản xạ đó khỏi P2.

**Tham số riêng của P3 — ĐÃ CHỐT CÁCH ĐẶT (10/11/2026)** theo cột cuối; giá trị cụ thể ghi lại khi viết code, trước khi
chạy 2009+:

| Tham số | Ý nghĩa | Gợi ý ban đầu | Cách chốt |
|---|---|---|---|
| k | Số mẫu cũ ôn lại mỗi phiên | 1 | Thi thử 2003–2008 như D3, theo MAE của P3 — **một giá trị chung cho 4 model** (mục 3.2) |
| Quota mỗi đoạn | Số mẫu giữ trong bộ nhớ mỗi đoạn | 500 | Giữ như code cũ, chung 4 model |
| Giảm theo tuổi / sàn | Ưu tiên mẫu gần đây nhưng không xoá mẫu cũ | 0,0005 / 0,05 | Giữ như code cũ, chung 4 model |
| m, N | Học mẫu mới mấy lần, trong bao nhiêu phiên sau drift | 3 lần, 50 phiên | Thi thử 2003–2008 — **một giá trị chung cho 4 model** (mục 3.2) |
| Tham số CUSUM (μ₀, ngưỡng, độ chừa) | Độ nhạy với đổi trung bình | μ₀ = trung bình đoạn hiện tại | Dữ liệu giả lập có tiêm drift (như `validate_detector.py` cũ), không nhìn 2009+ → **λ = 40, δ = 0,05** trên lợi suất chia σ20 (mục 8) |
| ADWIN / Page-Hinkley trên sai số và \|r_t\| | Độ nhạy | Như code cũ (δ = 0,05; ngưỡng PH 25) | Giữ như code cũ (đã chọn bằng dữ liệu giả lập) |

## 4. Thước đo

### 4.1 Bốn thước đo: DA, MSE, MAE, RMSE — **MAE là thước đo chính** (chốt 10/11/2026)

Tính cho **từng pipeline** trên **đúng 4.487 phiên test**, với y_t = `target_return` gốc (không chia σ20) và ŷ_t là
dự báo đã quy về thang gốc; e_t = y_t − ŷ_t; N = 4.487.

| # | Thước đo | Công thức | Đo cái gì | Tốt khi |
|---|---|---|---|---|
| 1 | **DA** — directional accuracy | (1/N) Σ 1[sign(ŷ_t) = sign(y_t)] | Tỉ lệ phiên dự báo **đúng chiều** tăng/giảm — thứ người dùng quan tâm khi ra quyết định mua/bán | Cao (mốc: 50%; trên đoạn test vàng tăng ở 52,7% số phiên, nên luôn đoán "tăng" đã được 52,7%) |
| 2 | **MSE** — mean squared error | (1/N) Σ e_t² | Sai số bình phương trung bình; phạt rất nặng ngày sai lớn | Thấp |
| 3 | **MAE** — mean absolute error | (1/N) Σ \|e_t\| | Trung bình độ lệch; không bị vài ngày cực đoan chi phối | Thấp |
| 4 | **RMSE** — root mean squared error | √MSE | Như MSE nhưng cùng đơn vị với lợi suất (đọc được: "sai trung bình ~x%") | Thấp |

Quy ước bắt buộc (chốt trước khi chạy):
- **DA khi có số 0:** phiên y_t = 0 (giá không đổi — 18 phiên, 0,4% đoạn test) **bị loại khỏi DA**, áp dụng giống nhau cho mọi
  pipeline; dự báo ŷ_t = 0 tính là **sai chiều**. Báo cáo kèm số phiên dùng để tính DA.
- **MSE và RMSE xếp hạng giống nhau** (RMSE chỉ là căn bậc hai) — báo cáo cả hai vì RMSE dễ đọc, nhưng chỉ làm kiểm
  định trên MSE.
- **MAE và MSE/RMSE có thể cho kết luận khác nhau:** MSE/RMSE do vài ngày cực đoan quyết định (2008, 2013, 2020,
  2026), MAE do đa số ngày thường quyết định. Nếu hai nhóm mâu thuẫn, báo cáo cả hai và chỉ ra ngày nào gây khác biệt —
  không chọn thước đo có lợi.
- **Không dùng mốc tham chiếu** (B0 trung bình lịch sử, B1 dự báo 0) — chốt 10/11/2026: chỉ so ba pipeline với nhau,
  báo cáo giá trị tuyệt đối của bốn thước đo và chênh lệch giữa các cặp pipeline.
- Trong mỗi model, ba pipeline cùng hàm mất mát nên không pipeline nào được lợi vì tối ưu đúng thước đo.
- Mọi thước đo tính cho **từng model × từng pipeline** (4 × 3 = 12 dãy dự báo trên cùng 4.487 phiên).

### 4.2 Kiểm định ý nghĩa (theo cặp trong cùng model: P2 vs P1, P3 vs P2, P3 vs P1)

| Thước đo | Kiểm định | Ghi chú |
|---|---|---|
| MAE | Diebold–Mariano trên chênh lệch \|e\| | Sai số chuẩn Newey–West |
| MSE / RMSE | Diebold–Mariano trên chênh lệch e² | Một kiểm định cho cả hai |
| DA | Kiểm định McNemar trên các phiên hai pipeline khác chiều; kèm Pesaran–Timmermann cho từng pipeline (DA có hơn ngẫu nhiên không) | |

Ba cặp × 4 model = **12 so sánh** cho mỗi thước đo → hiệu chỉnh Holm trên 12 so sánh đó (riêng cho MAE, MSE, DA).
Chỉ kiểm định **giữa các pipeline trong cùng model**. So giữa các model (model nào tốt nhất) chỉ báo cáo mô tả —
không phải câu hỏi của luận văn.

**Cách đọc kết quả 4 model:** kết luận chính là **chiều của chênh lệch** (P2 so với P1, P3 so với P2) có **lặp lại
qua cả 4 model** hay không. Lặp lại ở cả tuyến tính lẫn cây → kết luận về cách học, không phải về một model cụ thể.
Ngược chiều giữa các họ → báo cáo đúng như vậy, không chọn model có lợi.

### 4.3 Thước đo bổ sung

| Nhóm | Thước đo | Ghi chú |
|---|---|---|
| Theo chế độ | DA, MSE, MAE, RMSE từng chế độ trong 8 chế độ đã chốt (`experiments/config/online_config.yaml`) | Ai thắng ở đâu |
| Theo tuổi mô hình | Sai số của P1 theo số phiên kể từ 2008 | Chứng minh P1 xuống cấp vì không cập nhật |
| Drift | Thiệt hại và thời gian phục hồi quanh các mốc drift | |
| Quên | **Forgetting / BWT** trên các phiên giữ riêng của từng chế độ, đo **cho cả ba pipeline** | Phiên giữ riêng không được pipeline nào học |
| Chi phí | Số mẫu phải tính, thời gian mỗi lần cập nhật, dữ liệu phải lưu | |
| Riêng P3 | Số lần drift theo từng loại (quan hệ / trung bình lợi suất / độ biến động), thời điểm, số lần ôn replay, các giai đoạn tăng tốc học | So mốc tự tìm với mốc lịch sử (D9) |

## 4b. Các quyết định trước khi chạy (D1–D14, đã chốt 10–11/11/2026)

**Chặn — phải chốt trước khi tune:**

| # | Quyết định | Đề xuất | Vì sao phải chốt trước |
|---|---|---|---|
| D1 | **Thước đo chính** | **ĐÃ CHỐT (10/11/2026): MAE.** DA, MSE, RMSE báo cáo đầy đủ nhưng là phụ; kết luận "pipeline nào tốt hơn" dựa trên MAE | 4 thước đo × 3 cặp = 12 phép so; chốt trước thì không bị nói chọn thước đo có lợi |
| D2 | **Giả thuyết** | **ĐÃ CHỐT: không đặt giả thuyết.** Báo cáo so sánh mô tả trên 4 thước đo; kiểm định Diebold–Mariano / McNemar (mục 4.2) chỉ để cho biết chênh lệch có ý nghĩa thống kê hay không | — |
| D3 | **Cách tune trên 2003–2008** | **ĐÃ CHỐT CÁCH LÀM (10/11/2026): quyết bằng thử nghiệm.** Học trên 2003–2006, thi thử 2007–2008 (chạy online đúng như thật), **làm riêng cho từng model trong 4 model**, chọn theo MAE: tham số hình dạng model (δ, α, số vòng pretrain; ε của PA; kích thước rừng / boosting, grace period) theo MAE của P1 (offline), tham số tốc độ cập nhật (η, C, λ, bước học ở lá, learning rate boosting, có / không Polyak) theo MAE của P2 (online) — bảng ở mục 3.2; chênh dưới 0,1% thì chọn bộ đơn giản hơn; tham số nhiều model cùng có thì chọn **một giá trị chung** (mục 3.2); rồi pretrain lại trên toàn bộ 2003–2008. Giá trị cụ thể và lưới cuối cùng **ghi lại khi viết code tune** | Không được nhìn 2009+ |
| D4 | **Chuẩn hoá** | **ĐÃ CHỐT (10/11/2026): z-score** — z = (x − trung bình) / độ lệch chuẩn của từng feature, kẹp ±3σ; trung bình / độ lệch chuẩn tính **một lần trên toàn bộ đoạn trước test** rồi đóng băng, dùng chung cho cả ba pipeline, **cho cả hai thiết kế** (A: 2003–2008; B: 2003–2023). Lúc tune (D3): tính trên 2003–2006 | Đầu vào lúc học và lúc test cùng một thang; đoạn test không dùng thống kê tương lai |
| D5 | **Đo quên** | **ĐÃ CHỐT (10/11/2026).** **Đề thi:** cứ mỗi phiên thứ 10 trong đoạn test (~449 phiên): vẫn dự báo và chấm điểm như thường (tập test và 4 thước đo không đổi) nhưng **không pipeline nào học** phiên đó. **Chỉ một lượt chạy**: hết mỗi chế độ trong 8 chế độ của D8 thì **sao lưu model** ("ảnh chụp": trọng số với model tuyến tính, cả rừng / chuỗi cây với model cây) → 8 ảnh chụp mỗi model. Sau khi chạy xong, đem từng ảnh chụp làm đề thi của từng chế độ (chỉ tính dự báo, không train lại) → **ma trận 8 × 8 = 8 ảnh chụp × 8 bộ đề**, ô (i, j) = MAE của trọng số cuối chế độ i trên đề chế độ j. Quên của chế độ j = ô (8, j) − ô (j, j). Làm cho cả ba pipeline của cả 4 model (P1 có 8 ảnh chụp giống hệt nhau → quên = 0) | Phiên dùng đo quên phải chưa từng được học, kể cả bởi champion của P3 (code cũ lệch chỗ này) |
| D6 | **Cấu hình P3** | **ĐÃ CHỐT HƯỚNG (10/11/2026, sửa lại):** P3 = P2 + replay luôn bật + phản ứng khi drift, cùng **một model** xuất phát từ ảnh chụp pretrain, cùng bộ siêu tham số của model đó (mục 3.2) và cùng bộ chuẩn hoá. Lớp continual chỉ thêm lời gọi `train`, nên áp được cho cả 4 model (mục 3.6). Bỏ thiết kế cũ "ứng viên + shadow + cửa kiểm" (5/5 ứng viên bị loại → P3 cũ trùng P2, không đo được continual). Chi tiết và tham số riêng: mục 3.6 | Để P3 luôn khác P2 đúng ở cơ chế "nhớ" |
| D7 | **Môi trường và cài đặt learner** | **ĐÃ CÀI (10/11/2026):** môi trường ảo riêng `module-3/.venv` (Python 3.11, CapyMOA 0.15.1, JPype 1.7.1, scikit-learn 1.9.1, numpy 2.4.6, pandas 2.3.3; Java 25 có sẵn trên máy) — không đụng Python chung của máy. Code cũ chạy được: 13 test đạt, 1 bỏ qua; `final/tests` 10/10. **Learner (sửa 10/11/2026, 4 model — mục 3.1):** M-SGD và M-PA dùng `sklearn.linear_model.SGDRegressor` (cấu hình Huber / PA-I) cập nhật bằng `partial_fit` từng phiên, cả lúc pretrain lẫn online (chính là thứ CapyMOA bọc bên trong); M-ARF và M-SGBR dùng `capymoa.regressor` (MOA) với cơ chế drift nội bộ đã tắt; không dùng `HuberRegressor`. Khoá phiên bản scikit-learn 1.9.1 và CapyMOA 0.15.1. Bộ phát hiện drift của P3 dùng ADWIN / Page-Hinkley của CapyMOA như code cũ |
| D14 | **Số model** | **ĐÃ CHỐT (10/11/2026): 4 model** — SGDRegressor (Huber), PassiveAggressiveRegressor, AdaptiveRandomForestRegressor, StreamingGradientBoostedRegression; mỗi model chạy đủ P1/P2/P3 trên cả thiết kế A và B. Tiêu chí chọn: có sẵn trong CapyMOA / scikit-learn, cùng một thuật toán từ pretrain đến online, chụp được bản sao độc lập (cho P1 và D5), học online có thay đổi dự báo, chạy lại ra y hệt (mục 3.1) | Để kết luận online vs offline không phụ thuộc một model; chọn trước khi tune nên không bị nói chọn model có lợi | Lỗi "Windows fatal exception: access violation" in ra khi chạy test là JVM tự xử lý bên trong, không ảnh hưởng kết quả (tắt bằng `-p no:faulthandler`) |

**Không chặn — nên chốt cùng lúc:**

| # | Quyết định | Đề xuất |
|---|---|---|
| D8 | Mốc 8 chế độ thị trường | **ĐÃ CHỐT:** dùng nguyên 8 chế độ đã chốt từ 10/2026 (`experiments/config/online_config.yaml`). **Chỉ dùng để đánh giá** (chụp trọng số và đề thi của D5, báo cáo kết quả theo giai đoạn) — áp như nhau cho cả ba pipeline. **P3 không được biết các mốc này**: lớp continual phải tự chia đoạn bằng bộ phát hiện drift của nó |
| D9 | Mốc sự kiện drift | **ĐÃ CHỐT:** P3 **tự phát hiện** drift (không được cho trước mốc). Sau khi chạy, so các mốc P3 tự tìm với danh sách định trước theo lịch sử: 06/09/2011 (đỉnh vàng), 12/04/2013 (vàng sập), 09/03/2020 (COVID), 16/03/2022 (Fed bắt đầu tăng lãi suất), 01/03/2024 (vàng phá đỉnh) — thêm 15/09/2008 (Lehman) cho thiết kế B. Báo cáo: phát hiện trúng (trong vòng 60 phiên sau sự kiện), độ trễ (số phiên từ sự kiện đến lúc phát hiện), bỏ sót, báo động không gắn với sự kiện nào. Cùng danh sách này dùng để đo thiệt hại / phục hồi của cả ba pipeline quanh mỗi sự kiện |
| D10 | Kỳ hạn dự báo | **ĐÃ CHỐT:** chỉ h = 1 phiên |
| D11 | Mốc tham chiếu | **ĐÃ CHỐT: không dùng.** Chỉ so ba pipeline với nhau (bỏ B0, B1, RelMAE, R²oos) |
| D12 | Phép thử độ vững | **ĐÃ CHỐT (10/11/2026):** (1) chấm lại sau khi bỏ các phiên roll GC=F (~3 phiên đầu các tháng 2, 4, 6, 8, 10, 12; chỉ tính lại thước đo, không đổi dữ liệu hay kết quả chính) cho cả A và B; (2) offline train lại mỗi 63 phiên, cửa sổ mở rộng (thiết kế A) — báo cáo thêm, không thành pipeline thứ tư; (3) nhiều mốc chia 2012 / 2016 / 2020 (chốt 11/11/2026, mục 5.3). **Không làm** GPR trễ 7 ngày |
| D13 | Đề thi nội bộ của cửa kiểm P3 | **Không còn áp dụng** (10/11/2026): P3 mới không có cửa kiểm. Thước đo quên D5 giữ nguyên |

## 5. Kiểm tra độ vững (phân tích phụ, không đổi kết luận chính)

1. **Loại các phiên roll của GC=F** (~3 phiên đầu các tháng 2, 4, 6, 8, 10, 12) rồi chấm lại.
2. **Offline có train lại định kỳ** (cửa sổ mở rộng, mỗi 63 phiên) — để không bị nói là chỉ so với offline yếu nhất.
3. **Nhiều mốc chia** (**chốt làm 11/11/2026**): pretrain đến hết 2012 / 2016 / 2020, test từ phiên đầu năm sau đến
   05/11/2026 — kết luận có phụ thuộc việc chọn 2009 không. Cả 4 model × 3 pipeline (thêm 3 × 12 = 36 dãy dự báo).
   Giữ nguyên siêu tham số đã tune trên 2003–2008 (không tune lại); bộ chuẩn hoá tính trên toàn bộ đoạn trước test của
   mốc đó (như D4); P2 / P3 xuất phát từ ảnh chụp pretrain 2003–2008 và học online đến mốc chia không chấm điểm (như
   thiết kế B). (Mốc cuối 2023 chính là thiết kế B, mục 3.5.)
4. ~~Độ trễ GPR 7 ngày~~ — **không làm** (chốt 11/11/2026): phải dựng lại feature với độ trễ khác, đụng bộ 21 feature
   đã chốt. Giới hạn này ghi ở `final/data/feature_shortlist.md` mục 7.
5. **Nhiều seed** (**chốt 11/11/2026: đúng 5 seed, 1–5**): P3 (replay lấy mẫu ngẫu nhiên) và cả ba pipeline của
   M-ARF / M-SGBR (rừng và bagging có ngẫu nhiên). Kết quả chính dùng seed 1; báo cáo thêm trung bình và độ lệch qua 5
   seed. M-SGD / M-PA không xáo trộn nên P1, P2 không phụ thuộc seed.

## 6. Quy trình

1. Chốt các mục D1–D14 (mục 4b), commit file này (đăng ký trước).
2. Tune siêu tham số dùng chung trên 2003–2008, ghi kết quả và commit.
3. Kiểm tra trước khi chạy (chốt 10/11/2026) — viết thành test tự động, phải đạt hết:
   - **Test suy biến (cho từng model):** P2 không gọi `train` cho dự báo trùng hệt P1 (dạng η = 0 không làm được:
     scikit-learn không nhận η = 0; thay bằng so P1 với một model chỉ pretrain — mục 8);
     P3 với k = 0 và tắt phản ứng drift cho dự báo trùng hệt P2. Chứng minh khác biệt giữa các pipeline chỉ đến từ đúng
     cơ chế cần đo.
   - Trong mỗi model, ba pipeline xuất phát từ cùng một ảnh chụp pretrain; mỗi model × pipeline có đúng 4.487 dự báo
     trên cùng các ngày (thiết kế A).
   - M-ARF / M-SGBR: cơ chế drift nội bộ thật sự tắt (đếm số lần thay cây / cây nền = 0 trong P2).
   - Chống rò rỉ: dự báo trước, học sau; nhãn trễ 1 phiên; bộ chuẩn hoá không đổi trong đoạn test; phiên đề thi D5
     không ai học và không lọt vào bộ nhớ replay.
   - Learner dùng thư viện (D7): `sklearn.linear_model.SGDRegressor` cấu hình Huber / PA-I qua `partial_fit` cho cả
     pretrain và online; `capymoa.regressor.AdaptiveRandomForestRegressor` và `StreamingGradientBoostedRegression`;
     ADWIN / Page-Hinkley của CapyMOA. Không tự viết lại thuật toán.
   - Ngưỡng bộ phát hiện drift chọn trên **dữ liệu giả lập có tiêm drift** đã biết trước (đổi trung bình, đổi độ biến
     động, đổi quan hệ), rồi ghi giá trị vào config. Script giả lập và bảng kết quả **giữ lại trong repo** làm bằng
     chứng ngưỡng không chọn bằng cách nhìn 2009+.
   - Ghi lại seed, phiên bản thư viện và SHA-256 của snapshot cùng mọi kết quả.
   - Không chạy lại code cũ để đối chiếu: đây là thử nghiệm mới hoàn toàn.
4. Chạy **một lần** trên đoạn test, lưu dự báo từng phiên và mọi bảng kết quả.
5. Không đổi model / siêu tham số / feature / tập test sau khi đã xem kết quả 2009+. Nếu buộc phải sửa lỗi, ghi rõ
   lỗi, lý do và chạy lại toàn bộ.

## 6b. Đặc điểm dữ liệu đã kiểm tra trước khi xây model (chỉ xem feature, không xem kết quả — 10/11/2026)

- **Đa cộng tuyến nhóm vàng / bạc** (2003–2008): VIF `silver_ret_5` 19,2, `gold_silver_ratio_chg_5` 10,1, `mom_5` 7,1,
  còn lại ≤ 3,8 (số điều kiện ma trận tương quan 126). Lý do: tỉ số vàng/bạc ≈ đà vàng − đà bạc. Bộ feature đã chốt
  nên giữ nguyên; trọng số của ba feature này kém ổn định — regularization α (M-SGD) trong lưới tune (D3) để giảm; model cây không bị ảnh hưởng bởi đa cộng tuyến theo cách này. Không ảnh
  hưởng việc so sánh ba pipeline (cả ba cùng bộ feature).
- `gld_flow_5` bằng 0 ở 46% đoạn pretrain (trước khi có GLD + 60 phiên đầu).
- Covariate drift trong đoạn test so với bộ chuẩn hoá đóng băng 2008: `cftc_net` lệch tâm +0,43σ, `vol_20` +0,33σ,
  `gld_flow_5` +0,27σ; `gpr_threat_minus_act` bị kẹp ±3σ ở 4,2% phiên test (pretrain 0,8%).
- Cỡ mẫu: pretrain 1.469 phiên (tune: học 965, thi thử 504), test 4.487 phiên.

## 7. Kỳ vọng ban đầu (từ code cũ, 8 feature — để đối chiếu, không phải tiêu chí)

- Số liệu dưới đây là của learner PassiveAggressive + 8 feature; bản final dùng 4 model + 21 feature nên có thể khác.
- Code cũ vòng 31 (ARF trên log return) kém hơn model tuyến tính — với ~1.500 phiên pretrain, cây Hoeffding có thể
  tách rất ít nhánh; đây là điều cần báo cáo, không phải lý do bỏ model.
- Online thắng offline đóng băng: M2 0,9975 vs STATIC 1,0005 (p = 0,028).
- Online + continual ≈ online: cả 5 ứng viên của M3 bị loại, M3 ≈ M1a.
- Online hoà offline train lại cửa sổ mở rộng (p = 0,49) nhưng rẻ hơn ~63 lần.

## 8. Triển khai (code `final/experiment/`, 11/11/2026)

Thứ tự chạy (từ thư mục `module-3/`, môi trường `.venv`):

| Bước | Lệnh | Đọc dữ liệu | Sinh ra |
|---|---|---|---|
| 1 | `python -m final.experiment.calibrate_detectors` | Chỉ dữ liệu giả lập | `config/detectors.yaml`, `results/calibration/` |
| 2 | `python -m final.experiment.tune` | Snapshot cắt đến 31/12/2008 | `config/tuned.yaml`, `results/tuning/` |
| 3 | `python -m pytest final/tests -p no:faulthandler` | Đến hết 2008 | Kiểm tra mục 6.3 |
| 4 | `python -m final.experiment.run --design A --retrain`, rồi `--design B`, `S2012`, `S2016`, `S2020`; `--seeds 2 3 4 5` | Đoạn test — **chạy một lần** | `results/<thiết kế>/<model>/seed<k>/` |
| 5 | `python -m final.experiment.evaluate --design A` (và B, ...) | Kết quả bước 4 | `results/<thiết kế>/summary/` |
| 6 | `python -m final.experiment.report` | Bảng của bước 5 | `results/summary_tables.md` (đủ 4 thước đo, mọi thiết kế) |

| File | Nội dung |
|---|---|
| `config/experiment.yaml` | Mốc thời gian 6 thiết kế (A, B, S2012/2016/2020, tune), 8 chế độ, sự kiện D9, lưới tune, tham số continual chung |
| `experiment/data.py` | Snapshot → mảng; z-score đóng băng kẹp ±3σ; nhãn chia σ20; mặt nạ đề thi D5, chế độ D8, roll D12 |
| `experiment/models.py` | 4 model cùng giao diện `fit` (pretrain) / `train` / `predict` / `clone`; Polyak cho M-SGD, M-PA |
| `experiment/continual.py` | Lớp continual của P3: bộ nhớ replay chia đoạn, bộ phát hiện drift, tăng tốc học |
| `experiment/runner.py` | Một lượt prequential chung P1/P2/P3; ảnh chụp D5; offline train lại D12 |
| `experiment/metrics.py` | DA/MSE/MAE/RMSE, Diebold–Mariano (Newey–West), McNemar, Pesaran–Timmermann, Holm, quên, D9 |
| `tests/test_experiment.py` | 26 test của mục 6.3, chỉ dùng dữ liệu đến hết 2008 |

Chi tiết chốt khi viết code (trước khi chạy đoạn test, không nhìn 2009+):

- **Pretrain = cùng thuật toán:** M-SGD / M-PA pretrain bằng `partial_fit` trên cả mảng, không xáo trộn — test chứng minh
  trùng khớp (sai khác ≤ 1e-12) với gọi `train` từng mẫu. **Bước học η (M-SGD) và C (M-PA) dùng chung cho pretrain và
  online**; vì vậy ở D3 bước 1 (hình dạng, theo P1) tham số tốc độ để ở giá trị đầu lưới, bước 2 (tốc độ, theo P2)
  pretrain lại với từng giá trị.
- **Thứ tự một phiên:** học nhãn phiên trước (P2, P3) → nếu vừa hết một chế độ thì chụp model → ba pipeline dự báo
  phiên hiện tại. P3 học một phiên theo thứ tự: cập nhật bộ phát hiện bằng sai số dự báo của chính nó → nếu xác nhận
  drift: mở đoạn nhớ mới, đặt lại Polyak, bật tăng tốc → học mẫu mới (m lần nếu đang tăng tốc) → ôn k mẫu cũ → ghi
  nhớ mẫu mới → cập nhật Polyak (một lần mỗi phiên, như P2).
- **Bộ nhớ replay:** đoạn 0 = toàn bộ đoạn pretrain của P2/P3 (reservoir 500 mẫu); ôn tập chỉ lấy từ các đoạn đã đóng.
- **Bộ phát hiện drift** (`config/detectors.yaml`): |sai số| và |lợi suất| chia cho 3 × độ lệch chuẩn lợi suất đoạn
  pretrain rồi kẹp ≤ 1 (như code cũ, ADWIN cần dòng bị chặn). Drift trung bình: Page-Hinkley hai phía trên **lợi suất
  chia σ20** (kẹp ±5) — chia σ20 để đổi độ biến động không bị nhầm thành đổi trung bình; độ chừa δ = 0,05; ngưỡng
  **λ = 40** chọn trên giả lập (nhỏ nhất có báo động lạc ≤ 5% trên dòng Student-t(4) dài 4.487 phiên). Ở ngưỡng này,
  dịch trung bình 0,2σ được phát hiện ở 92% dòng giả lập nhưng trễ trung vị ~1.100 phiên — đúng như dự kiến ở mục 3.6.
  Bộ phát hiện quan hệ và độ biến động (giữ tham số cũ): 0 báo động lạc, phát hiện độ biến động ×2 ở 100% dòng, trễ
  trung vị 79 và 47 phiên.
- **Mốc D9 của thiết kế B:** sự kiện 15/09/2008 nằm trong đoạn pretrain của P2/P3 (P3 chỉ chạy online từ 2009), nên
  P3 không thể phát hiện; bảng D9 ghi riêng nó là "trước đoạn online" thay vì tính là bỏ sót.
- **Chống chạy lại:** `run.py` không ghi đè kết quả đã có; mỗi lượt lưu commit git, phiên bản thư viện, SHA-256
  snapshot, mọi tham số và chi phí (số lời gọi `train`, thời gian học).

**Kết quả tune D3 (11/11/2026, chỉ 2003–2008; `config/tuned.yaml`, bảng đầy đủ ở `results/tuning/`):**

| Nhóm | Tham số | Giá trị |
|---|---|---|
| **Chung 4 model** | Lớp continual k / m / N | **2 / 2 / 50** (ôn 2 mẫu cũ mỗi phiên; sau drift học mẫu mới 2 lần trong 50 phiên) |
| **Chung M-SGD, M-PA** | Số vòng pretrain; Polyak | **5 vòng; Polyak 0,95** |
| **Chung M-ARF, M-SGBR** | Grace period; split confidence | **200; 0,01** |
| Riêng M-SGD | δ của Huber; α; η | 1,35; 1e-4; 1e-4 |
| Riêng M-PA | ε; C | 1,0; 0,001 |
| Riêng M-ARF | Số cây; λ; bước học ở lá | 30; 6; 0,02 |
| Riêng M-SGBR | Số vòng boosting; learning rate | 10; 1,0 |

Ghi chú: k / m / N chung lấy (2, 2, 50) vì là bộ đứng trước trong lưới có điểm chênh < 0,1% so với bộ tốt nhất
(4, 3, 50); bước học ở lá của M-ARF (0,02 hay 0,005) không làm đổi dự báo trên 2007–2008 nên lấy giá trị đầu. Các con
số MAE ở bảng tune là của đoạn thi thử 2007–2008 — không phải kết quả thử nghiệm.

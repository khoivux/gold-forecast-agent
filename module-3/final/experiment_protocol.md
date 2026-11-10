# Yêu cầu thử nghiệm — Offline vs Online vs Online + Continual (log return)

> **Trạng thái: ĐÃ CHỐT YÊU CẦU ngày 10/11/2026** (sửa thiết kế P3 cùng ngày, mục 3.6). Ba pipeline; cùng model
> tuyến tính + hàm mất mát Huber; cùng bộ siêu tham số; hai thiết kế đánh giá (A chính: test 2009–2026, 4.487 phiên;
> B phụ: test 2024–2026, 716 phiên — mục 3.5); bốn thước đo DA/MSE/MAE/RMSE (MAE chính); z-score đóng băng ở cuối
> đoạn trước test. Mọi quyết định D1–D13 (mục 4b) và cách đặt tham số riêng của P3 (mục 3.6) đã chốt. Chỉ còn **giá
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
| P1 | **Offline** | Dùng nguyên trọng số đã fit trên 2003–2008, **không học thêm** | STATIC (`experiments/experiments/offline_vs_online.py`, vòng 17) |
| P2 | **Online thuần** | Mỗi phiên: dự báo → khi có nhãn thì cập nhật trọng số | M2 (`experiments/experiments/run_experiment.py`; code cũ dùng PassiveAggressive, bản final đổi sang SGD-Huber) |
| P3 | **Online + continual** | Như P2, **cộng thêm hai cơ chế luôn hoạt động** (sửa 10/11/2026, mục 3.6): (1) **replay** — mỗi phiên, sau khi học mẫu mới, ôn lại k mẫu cũ từ bộ nhớ; (2) **phản ứng khi drift** — bộ phát hiện theo dõi cả drift quan hệ và drift của chính lợi suất; khi xác nhận drift thì mở đoạn nhớ mới và tăng tốc học tạm thời | M3 (`experiments/continual/`) — **khác thiết kế cũ**, xem mục 3.6 |

Điểm khác với code cũ (bắt buộc sửa): ở code cũ, **M3 không xuất phát từ trọng số pretrain** (học từ 0 từ
M1a) và **STATIC chạy ở script riêng**. Bản final: cả ba **cùng điểm xuất phát** và **chạy chung một lượt** (mục 3).

## 3. Ba yêu cầu bắt buộc: cùng model · cùng siêu tham số · cùng tập test

Ba yêu cầu: 3.1 (model, kèm lý do chọn hàm mất mát ở 3.3), 3.2 (siêu tham số), 3.4 (tập test).
Mục đích: chênh lệch giữa P1 và P2 chỉ đến từ **có cập nhật hay không**; chênh lệch giữa P2 và P3 chỉ đến từ
**lớp continual**. Mọi thứ khác phải giống hệt nhau.

### 3.1 Cùng một model

- **Cùng loại mô hình:** tuyến tính, ŷ = w·x + b, trên **21 feature đã chốt** (`final/config/concepts.yaml`).
- **Cùng hàm mất mát: Huber** cho cả bước fit theo lô (pretrain) và bước cập nhật online (kể cả các bước ôn replay của P3)
  (**chọn ngày 10/11/2026**, lý do ở mục 3.3). Code cũ lệch nhau — pretrain dùng Huber (δ = 1,5) nhưng cập nhật online
  dùng epsilon-insensitive (PassiveAggressive, ε = 0,5) — nên bản final **đổi learner online từ PassiveAggressive sang
  SGD bước học cố định với loss Huber** (code cũ có sẵn: `make_learner("sgd", ...)`, `loss="huber"`,
  `learning_rate="constant"`). Fit theo lô dùng `HuberRegressor` cùng δ.
- **Cùng điểm xuất phát:** P1, P2 và champion của P3 đều bắt đầu từ **cùng một vector trọng số** fit trên 2003–2008.
  P3 không dựng mô hình thứ hai: nó cập nhật **chính vector trọng số đó** (mục 3.6).
- **Cùng cách dự báo:** nếu dùng Polyak averaging (dự báo bằng trọng số trung bình w̄) thì áp dụng cho cả P2 và P3;
  với P1, w̄ = w (không đổi).

### 3.2 Cùng một bộ siêu tham số

- Tune **một lần, chỉ trên 2003–2008**, rồi áp dụng **nguyên bộ** cho cả ba pipeline. Không tune riêng từng pipeline,
  không tune trên 2009+.
- Bộ siêu tham số dùng chung (giá trị do lần tune quyết định, ghi lại kèm commit):

  | Tham số | Ý nghĩa | Giá trị code cũ (tham khảo) |
  |---|---|---|
  | **δ của Huber** | Sai số nhỏ hơn δ phạt bình phương, lớn hơn δ phạt tuyến tính | 1,5 (đơn vị σ20) |
  | **Bước học η** (cố định) | Mỗi lần cập nhật online nhích nhiều hay ít = tốc độ "quên dần" | 1e-4 (SGD ở nhiệm vụ biến động) |
  | Regularization α (L2) | Chống quá khớp, dùng chung cho fit theo lô và SGD | 1e-4 |
  | Polyak decay | Độ mượt của trọng số dùng để dự báo | 0,95 |
  | Chuẩn hoá feature | Trượt nhân quả (Welford), kẹp ±3σ | ±3σ |
  | Chia nhãn cho σ20 | Học trên y/σ20, chấm điểm trên y gốc | có |

  **Phải tune lại δ và η** trên 2003–2008 cho 21 feature và learner SGD-Huber; không lấy lại số cũ (số cũ của nhiệm
  vụ log return là của PassiveAggressive, 8 feature). Không dùng `learning_rate="invscaling"`: bước học giảm dần về 0
  thì mô hình online tự đóng băng.
- Tham số **riêng của lớp continual** (chỉ P3 có): liệt kê ở mục 3.6; chốt trước khi chạy, không chỉnh theo kết quả 2009+.
- **Chuẩn hoá feature: ĐÓNG BĂNG ở cuối 2008 cho cả ba pipeline** (chốt 10/11/2026; thiết kế B ở mục 3.5 đóng băng ở
  cuối 2023). Trung bình / độ lệch chuẩn của
  từng feature lấy trên đoạn pretrain rồi giữ nguyên suốt đoạn test (code cũ có `freeze_scaling_after`). Lý do: nếu
  bộ chuẩn hoá tiếp tục cập nhật, P1 "đóng băng" vẫn được chuẩn hoá lại đầu vào theo thống kê mới — tức là đã thích
  nghi một phần — làm mờ chênh lệch cần đo. Như vậy thứ khác nhau duy nhất giữa ba pipeline là **trọng số**.

### 3.3 Vì sao chọn Huber (thuộc yêu cầu 3.1)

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
3. **Một hàm mất mát cho cả ba pipeline:** fit theo lô (`HuberRegressor`) và cập nhật online (SGD loss Huber) tối ưu
   **cùng một mục tiêu**, nên trọng số pretrain nạp vào P2/P3 là điểm xuất phát đúng nghĩa. Code cũ lệch chỗ này.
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
| P1 Offline | Fit Huber trên 2003–2008, đóng băng | Fit Huber trên **2003–2023**, đóng băng |
| P2 Online | Nạp trọng số fit 2003–2008, học online từ 2009 | Nạp trọng số fit 2003–2008, học online **2009–2023 (không chấm điểm)**, tiếp tục học trong đoạn test |
| P3 Online + continual | Như P2, có lớp continual từ 2009 | Như P2; lớp continual hoạt động suốt 2009–2023 và trong đoạn test |
| Bộ chuẩn hoá (đóng băng, dùng chung ba pipeline) | Tính trên 2003–2008 | Tính trên **2003–2023** (toàn bộ đoạn trước test) |
| Tập test | **02/01/2009 → 05/11/2026, 4.487 phiên**, 8 chế độ | **02/01/2024 → 05/11/2026, 716 phiên**, ~1 chế độ |
| Thông tin lúc bắt đầu test | P1 chỉ biết đến 2008; P2/P3 cập nhật dần | **Ngang nhau:** cả ba đã "biết" dữ liệu đến hết 2023 |
| Thước đo | Đủ mục 4 (DA, MSE, MAE, RMSE; theo chế độ; tuổi mô hình; drift; quên; chi phí) | DA, MSE, MAE, RMSE + kiểm định; số lần drift của P3 theo từng loại. **Không đo quên** (chỉ ~1 chế độ trong test) |
| Cách diễn giải | Kết luận chính của luận văn | **Mô tả**, ghi rõ sức thống kê thấp: 716 phiên → sai số chuẩn của kiểm định lớn hơn ~2,5 lần so với A |

Ghi chú cho thiết kế B:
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
2. **Phản ứng khi drift:** khi xác nhận drift → mở đoạn nhớ mới; **tăng bước học** lên m lần trong N phiên để thích
   nghi nhanh; đặt lại trung bình Polyak (w̄ = w) nếu có dùng Polyak.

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

**P2 không có bộ phát hiện drift, không replay, không tăng tốc** (online thuần). Code cũ cho cả M1a/M2 phản xạ đặt lại
Polyak khi drift — bản final bỏ phản xạ đó khỏi P2.

**Tham số riêng của P3 — ĐÃ CHỐT CÁCH ĐẶT (10/11/2026)** theo cột cuối; giá trị cụ thể ghi lại khi viết code, trước khi
chạy 2009+:

| Tham số | Ý nghĩa | Gợi ý ban đầu | Cách chốt |
|---|---|---|---|
| k | Số mẫu cũ ôn lại mỗi phiên | 1 | Thi thử 2003–2008 như D3, theo MAE của P3 |
| Quota mỗi đoạn | Số mẫu giữ trong bộ nhớ mỗi đoạn | 500 | Giữ như code cũ |
| Giảm theo tuổi / sàn | Ưu tiên mẫu gần đây nhưng không xoá mẫu cũ | 0,0005 / 0,05 | Giữ như code cũ |
| m, N | Tăng bước học bao nhiêu lần, trong bao nhiêu phiên sau drift | 3 lần, 50 phiên | Thi thử 2003–2008 |
| Tham số CUSUM (μ₀, ngưỡng, độ chừa) | Độ nhạy với đổi trung bình | μ₀ = trung bình đoạn hiện tại | Dữ liệu giả lập có tiêm drift (như `validate_detector.py` cũ), không nhìn 2009+ |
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
- Cùng hàm mất mát Huber (mục 3.3) cho mọi pipeline nên không pipeline nào được lợi vì tối ưu đúng thước đo.

### 4.2 Kiểm định ý nghĩa (theo cặp: P2 vs P1, P3 vs P2, P3 vs P1)

| Thước đo | Kiểm định | Ghi chú |
|---|---|---|
| MAE | Diebold–Mariano trên chênh lệch \|e\| | Sai số chuẩn Newey–West |
| MSE / RMSE | Diebold–Mariano trên chênh lệch e² | Một kiểm định cho cả hai |
| DA | Kiểm định McNemar trên các phiên hai pipeline khác chiều; kèm Pesaran–Timmermann cho từng pipeline (DA có hơn ngẫu nhiên không) | |

Ba cặp so sánh × nhiều thước đo → báo cáo p-value đã hiệu chỉnh Holm.

### 4.3 Thước đo bổ sung

| Nhóm | Thước đo | Ghi chú |
|---|---|---|
| Theo chế độ | DA, MSE, MAE, RMSE từng chế độ trong 8 chế độ đã chốt (`experiments/config/online_config.yaml`) | Ai thắng ở đâu |
| Theo tuổi mô hình | Sai số của P1 theo số phiên kể từ 2008 | Chứng minh P1 xuống cấp vì không cập nhật |
| Drift | Thiệt hại và thời gian phục hồi quanh các mốc drift | |
| Quên | **Forgetting / BWT** trên các phiên giữ riêng của từng chế độ, đo **cho cả ba pipeline** | Phiên giữ riêng không được pipeline nào học |
| Chi phí | Số mẫu phải tính, thời gian mỗi lần cập nhật, dữ liệu phải lưu | |
| Riêng P3 | Số lần drift theo từng loại (quan hệ / trung bình lợi suất / độ biến động), thời điểm, số lần ôn replay, các giai đoạn tăng tốc học | So mốc tự tìm với mốc lịch sử (D9) |

## 4b. Còn phải chốt trước khi chạy (đề xuất của Claude, chờ KhanhDQ duyệt — 10/11/2026)

**Chặn — phải chốt trước khi tune:**

| # | Quyết định | Đề xuất | Vì sao phải chốt trước |
|---|---|---|---|
| D1 | **Thước đo chính** | **ĐÃ CHỐT (10/11/2026): MAE.** DA, MSE, RMSE báo cáo đầy đủ nhưng là phụ; kết luận "pipeline nào tốt hơn" dựa trên MAE | 4 thước đo × 3 cặp = 12 phép so; chốt trước thì không bị nói chọn thước đo có lợi |
| D2 | **Giả thuyết** | **ĐÃ CHỐT: không đặt giả thuyết.** Báo cáo so sánh mô tả trên 4 thước đo; kiểm định Diebold–Mariano / McNemar (mục 4.2) chỉ để cho biết chênh lệch có ý nghĩa thống kê hay không | — |
| D3 | **Cách tune trên 2003–2008** | **ĐÃ CHỐT CÁCH LÀM (10/11/2026): quyết bằng thử nghiệm.** Học trên 2003–2006, thi thử 2007–2008 (chạy online đúng như thật), chọn theo MAE: δ và α theo MAE của P1 (offline), η và có / không Polyak theo MAE của P2 (online); chênh dưới 0,1% thì chọn bộ đơn giản hơn; rồi fit lại trên toàn bộ 2003–2008. Giá trị cụ thể và lưới cuối cùng **ghi lại khi viết code tune** | Không được nhìn 2009+ |
| D4 | **Chuẩn hoá** | **ĐÃ CHỐT (10/11/2026): z-score** — z = (x − trung bình) / độ lệch chuẩn của từng feature, kẹp ±3σ; trung bình / độ lệch chuẩn tính **một lần trên toàn bộ đoạn trước test** rồi đóng băng, dùng chung cho cả ba pipeline, **cho cả hai thiết kế** (A: 2003–2008; B: 2003–2023). Lúc tune (D3): tính trên 2003–2006 | Đầu vào lúc học và lúc test cùng một thang; đoạn test không dùng thống kê tương lai |
| D5 | **Đo quên** | **ĐÃ CHỐT (10/11/2026).** **Đề thi:** cứ mỗi phiên thứ 10 trong đoạn test (~449 phiên): vẫn dự báo và chấm điểm như thường (tập test và 4 thước đo không đổi) nhưng **không pipeline nào học** phiên đó. **Chỉ một lượt chạy**: hết mỗi chế độ trong 8 chế độ của D8 thì **sao lưu trọng số** ("ảnh chụp") → 8 ảnh chụp. Sau khi chạy xong, đem từng ảnh chụp làm đề thi của từng chế độ (chỉ tính dự báo, không train lại) → **ma trận 8 × 8 = 8 ảnh chụp × 8 bộ đề**, ô (i, j) = MAE của trọng số cuối chế độ i trên đề chế độ j. Quên của chế độ j = ô (8, j) − ô (j, j). Làm cho cả ba pipeline (P1 có 8 ảnh chụp giống hệt nhau → quên = 0) | Phiên dùng đo quên phải chưa từng được học, kể cả bởi champion của P3 (code cũ lệch chỗ này) |
| D6 | **Cấu hình P3** | **ĐÃ CHỐT HƯỚNG (10/11/2026, sửa lại):** P3 = P2 + replay luôn bật + phản ứng khi drift, cùng **một vector trọng số** xuất phát từ pretrain, cùng bộ siêu tham số của model (δ, η, α, Polyak, bộ chuẩn hoá). Bỏ thiết kế cũ "ứng viên + shadow + cửa kiểm" (5/5 ứng viên bị loại → P3 cũ trùng P2, không đo được continual). Chi tiết và tham số riêng: mục 3.6 | Để P3 luôn khác P2 đúng ở cơ chế "nhớ" |
| D7 | **Môi trường và cài đặt learner** | **ĐÃ CÀI (10/11/2026):** môi trường ảo riêng `module-3/.venv` (Python 3.11, CapyMOA 0.15.1, JPype 1.7.1, scikit-learn 1.9.1, numpy 2.4.6, pandas 2.3.3; Java 25 có sẵn trên máy) — không đụng Python chung của máy. Code cũ chạy được: 13 test đạt, 1 bỏ qua; `final/tests` 10/10. **Learner:** `sklearn.linear_model.SGDRegressor(loss="huber", learning_rate="constant")` cập nhật bằng `partial_fit` từng phiên (chính là thứ CapyMOA bọc bên trong); bộ phát hiện drift của P3 dùng ADWIN / Page-Hinkley của CapyMOA như code cũ | Lỗi "Windows fatal exception: access violation" in ra khi chạy test là JVM tự xử lý bên trong, không ảnh hưởng kết quả (tắt bằng `-p no:faulthandler`) |

**Không chặn — nên chốt cùng lúc:**

| # | Quyết định | Đề xuất |
|---|---|---|
| D8 | Mốc 8 chế độ thị trường | **ĐÃ CHỐT:** dùng nguyên 8 chế độ đã chốt từ 10/2026 (`experiments/config/online_config.yaml`). **Chỉ dùng để đánh giá** (chụp trọng số và đề thi của D5, báo cáo kết quả theo giai đoạn) — áp như nhau cho cả ba pipeline. **P3 không được biết các mốc này**: lớp continual phải tự chia đoạn bằng bộ phát hiện drift của nó |
| D9 | Mốc sự kiện drift | **ĐÃ CHỐT:** P3 **tự phát hiện** drift (không được cho trước mốc). Sau khi chạy, so các mốc P3 tự tìm với danh sách định trước theo lịch sử: 06/09/2011 (đỉnh vàng), 12/04/2013 (vàng sập), 09/03/2020 (COVID), 16/03/2022 (Fed bắt đầu tăng lãi suất), 01/03/2024 (vàng phá đỉnh) — thêm 15/09/2008 (Lehman) cho thiết kế B. Báo cáo: phát hiện trúng (trong vòng 60 phiên sau sự kiện), độ trễ (số phiên từ sự kiện đến lúc phát hiện), bỏ sót, báo động không gắn với sự kiện nào. Cùng danh sách này dùng để đo thiệt hại / phục hồi của cả ba pipeline quanh mỗi sự kiện |
| D10 | Kỳ hạn dự báo | **ĐÃ CHỐT:** chỉ h = 1 phiên |
| D11 | Mốc tham chiếu | **ĐÃ CHỐT: không dùng.** Chỉ so ba pipeline với nhau (bỏ B0, B1, RelMAE, R²oos) |
| D12 | Phép thử độ vững | **ĐÃ CHỐT (10/11/2026):** (1) chấm lại sau khi bỏ các phiên roll GC=F (~3 phiên đầu các tháng 2, 4, 6, 8, 10, 12; chỉ tính lại thước đo, không đổi dữ liệu hay kết quả chính) cho cả A và B; (2) offline train lại mỗi 63 phiên, cửa sổ mở rộng (thiết kế A) — báo cáo thêm, không thành pipeline thứ tư. Tuỳ chọn: nhiều mốc chia, GPR trễ 7 ngày |
| D13 | Đề thi nội bộ của cửa kiểm P3 | **Không còn áp dụng** (10/11/2026): P3 mới không có cửa kiểm. Thước đo quên D5 giữ nguyên |

## 5. Kiểm tra độ vững (phân tích phụ, không đổi kết luận chính)

1. **Loại các phiên roll của GC=F** (~3 phiên đầu các tháng 2, 4, 6, 8, 10, 12) rồi chấm lại.
2. **Offline có train lại định kỳ** (cửa sổ mở rộng, mỗi 63 phiên) — để không bị nói là chỉ so với offline yếu nhất.
3. **Nhiều mốc chia** (pretrain đến 2008 / 2012 / 2016 / 2020) — kết luận có phụ thuộc việc chọn 2009 không. (Mốc cuối
   2023 chính là thiết kế B, mục 3.5.)
4. **Độ trễ GPR 7 ngày** thay vì 1 ngày.
5. **Nhiều seed** cho P3 (replay có lấy mẫu ngẫu nhiên): báo cáo kết quả qua ≥ 5 seed.

## 6. Quy trình

1. Chốt các mục D1–D13 (mục 4b), commit file này (đăng ký trước).
2. Tune siêu tham số dùng chung trên 2003–2008, ghi kết quả và commit.
3. Kiểm tra trước khi chạy: test chống rò rỉ đạt; số phiên test của ba pipeline bằng nhau; ba pipeline xuất phát từ
   cùng trọng số (so khớp vector).
4. Chạy **một lần** trên đoạn test, lưu dự báo từng phiên và mọi bảng kết quả.
5. Không đổi model / siêu tham số / feature / tập test sau khi đã xem kết quả 2009+. Nếu buộc phải sửa lỗi, ghi rõ
   lỗi, lý do và chạy lại toàn bộ.

## 7. Kỳ vọng ban đầu (từ code cũ, 8 feature — để đối chiếu, không phải tiêu chí)

- Số liệu dưới đây là của learner PassiveAggressive + 8 feature; bản final dùng SGD-Huber + 21 feature nên có thể khác.
- Online thắng offline đóng băng: M2 0,9975 vs STATIC 1,0005 (p = 0,028).
- Online + continual ≈ online: cả 5 ứng viên của M3 bị loại, M3 ≈ M1a.
- Online hoà offline train lại cửa sổ mở rộng (p = 0,49) nhưng rẻ hơn ~63 lần.

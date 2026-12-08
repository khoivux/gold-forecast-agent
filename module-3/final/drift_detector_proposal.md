# Đề cương — Phát hiện drift khi tín hiệu yếu: tách concept drift khỏi độ biến động

> **Trạng thái: BẢN NHÁP ngày 12/11/2026 — chưa chốt, chưa có code.** Hướng nghiên cứu nối tiếp thử nghiệm 3 pipeline
> (yêu cầu: `final/experiment_protocol.md`; kết quả: `final/experiment_log.md`). Khi KhanhDQ chốt các điểm ở mục 11,
> phần thiết kế (mục 5–6) sẽ được viết lại thành protocol đăng ký trước, như `experiment_protocol.md`.
>
> Đường dẫn tính từ thư mục `module-3/`. Quy tắc L10 vẫn áp dụng: không quyết định thiết kế dựa trên kết quả 2009+.

**Tóm tắt.** Bộ phát hiện drift của P3 báo 3–4 lần trong 17 năm, và mọi lần đều là đợt biến động tăng. Đề cương này:

1. giải thích vì sao bằng một giới hạn lý thuyết: với lợi suất ngày, thay đổi quan hệ feature → lợi suất cần hàng năm
   mới phát hiện được, còn thay đổi biến động chỉ cần vài tuần; bộ chỉ nhìn độ lớn sai số còn chậm thêm 6–400 lần;
2. đề xuất bộ phát hiện ba kênh (quan hệ, biến động, đầu vào), hiệu chuẩn dưới cụm biến động;
3. đánh giá trên dữ liệu bán-giả-lập có drift biết trước, rồi áp dụng **một lần** lên vàng 2009–2026.

## 1. Bối cảnh: bộ phát hiện của P3 đang đo độ biến động

P3 dùng ADWIN và Page-Hinkley của CapyMOA 0.15.1 (bọc MOA) trên ba dòng số (`final/experiment/continual.py`, tham số ở
`final/config/detectors.yaml`):

| Nhãn | Dòng theo dõi mỗi phiên | Bộ phát hiện |
|---|---|---|
| `relation` | min(\|y − ŷ\| / thang, 1), thang = 3 × độ lệch chuẩn y trên đoạn pretrain | ADWIN (δ 0,05) hoặc Page-Hinkley (δ 0,005, λ 25) |
| `mean` | y / σ20, kẹp ±5 | 2 Page-Hinkley, phía tăng và phía giảm (δ 0,05, λ 40) |
| `volatility` | min(\|y\| / thang, 1) | ADWIN (δ 0,05) |
| (không nhãn) | 21 feature | KS từng feature, chỉ cảnh báo |

Kết quả (`experiment_log.md` mục 7.2) và vòng thẩm định 11/11/2026 (đã tái lập độc lập):

- Cả 36 lượt báo 3–4 lần. Trong mỗi thiết kế, ba mốc chính trùng ngày ở mọi model và seed (A: 26/10/2011,
  24/04/2020, 28/05/2025). Bộ `mean` không góp mặt lần nào; thống kê của nó cao nhất 17,9 / 13,7 so với ngưỡng 40 (thiết kế A).
- Dòng `relation` và dòng `volatility` tương quan 0,90–0,99, vì dự báo rất nhỏ so với lợi suất nên \|sai số\| ≈
  \|lợi suất\|. Chia sai số cho σ20 thì không còn lần báo nào ở cả 4 model (thiết kế A, seed 1).
- ADWIN của MOA chỉ báo khi trung bình dòng **tăng**, và chỉ xét mỗi 32 phần tử.
- Trên chuỗi dừng không có drift nhưng có cụm biến động (GARCH(1,1)-t ước lượng trên vàng 2003–2008: α 0,035,
  β 0,963, ν 6,8), cùng bộ đó báo ≥ 1 lần ở 100% số dòng, trung vị 3 lần trên 4.039 phiên. 3–4 lần báo thật không
  phân biệt được với trường hợp không có drift.
- Giả lập quan hệ đảo dấu (model biết quan hệ cũ), điểm đổi tại phiên 2.000 / 4.039: R² 1% → bắt 2–2,5% số lần;
  R² 2% → 7,5–9,5%; R² 5% → 92–94%, trễ trung vị 751–879 phiên; R² 10% → 99,5–100%, trễ 271–335 phiên. Biến động
  tăng gấp đôi → bắt 100%, trễ 47 phiên.

**Vấn đề:** không bộ nào trong pipeline phân biệt được drift quan hệ với biến động, và nhãn `relation` gây hiểu sai.

## 2. Mục tiêu và câu hỏi nghiên cứu

- **RQ1 (lý thuyết).** Với độ lớn thay đổi (tính theo R²) và mức báo lạc cho trước, trễ phát hiện tối thiểu của drift
  quan hệ là bao nhiêu, so với drift biến động? Vì sao bộ dựa trên độ lớn sai số suy biến thành bộ đo biến động?
- **RQ2 (phương pháp).** Có xây được bộ phát hiện (a) giữ đúng mức báo lạc khi có cụm biến động và khi mức biến động
  đổi, (b) tiến gần giới hạn của RQ1, (c) gắn đúng nhãn loại drift, (d) dùng được với mọi model online, kể cả cây?
- **RQ3 (thực nghiệm).** Trên lợi suất vàng ngày 2009–2026, bộ mới báo gì, và kết luận về concept drift khác bộ cũ
  thế nào?
- **RQ4 (phụ).** Thay bộ cũ bằng bộ mới trong P3 có đổi kết quả dự báo không?

**Không phải mục tiêu:** tìm ra nhiều drift hơn trong giá vàng, hay làm dự báo vàng tốt hơn. Theo mục 4, cả hai gần như
chắc chắn không xảy ra.

## 3. Khung bài toán

Mỗi phiên: y_t = f_t(x_t) + σ_t ε_t. Trong đó x_t là 21 feature; σ_t là độ biến động có điều kiện, ước lượng bằng σ̂_t
chỉ dùng dữ liệu đến phiên t (σ20 tính từ 20 lợi suất đến phiên t, còn y_t là lợi suất phiên kế); ε_t độc lập, trung
bình 0, phương sai 1, có thể đuôi dày.

| Loại drift | Cái gì đổi | Ví dụ |
|---|---|---|
| Quan hệ (concept drift đúng nghĩa) | f_t | hệ số của một feature đổi dấu; khả năng dự báo xuất hiện hoặc biến mất |
| Biến động | quy luật của σ_t | mức biến động tăng gấp đôi sau một cú sốc |
| Đầu vào | phân phối của x_t | feature lệch phân phối, quan hệ giữ nguyên |

- **Giả thuyết không của kênh quan hệ:** f_t không đổi; σ_t tuỳ ý (GARCH dừng, hoặc đổi mức); phân phối x_t có thể đổi.
  Kênh quan hệ phải giữ mức báo lạc dưới **mọi** dạng đó.
- **Độ lớn thay đổi:** κ = E[(f₁(x) − f₀(x))² / σ_t²]. Với quan hệ tuyến tính có R² = ρ: đảo dấu cho κ = 4ρ / (1 − ρ);
  xuất hiện từ 0 cho κ = ρ / (1 − ρ).
- **Thước đo:** ARL₀ (số phiên trung bình đến lần báo lạc đầu tiên); xác suất báo lạc ≥ 1 lần trên 4.487 phiên; trễ
  phát hiện (trung vị, trung bình); xác suất phát hiện trong H ∈ {250, 500, 1.000, 2.000} phiên; độ chính xác nhãn
  (ma trận nhầm lẫn giữa các loại drift).

## 4. Phần lý thuyết

### 4.1 Giới hạn trễ phát hiện

Bộ phát hiện nào có ARL₀ ≥ γ thì trễ trong trường hợp xấu nhất cũng không nhỏ hơn khoảng ln γ / KL, với KL là phân kỳ
Kullback–Leibler giữa phân phối sau và trước thay đổi, tính cho một phiên (Lorden 1971; Lai 1998). CUSUM biết trước
tham số đạt giới hạn này khi γ lớn. Với nhiễu chuẩn, γ = 2.520 phiên (báo lạc trung bình 1 lần mỗi 10 năm), ln γ = 7,83:

| Thay đổi | KL mỗi phiên | Trễ tối thiểu |
|---|---|---|
| Quan hệ xuất hiện, R² = 0,5% | 0,0025 | 3.117 phiên (12,4 năm) |
| Quan hệ xuất hiện, R² = 1% | 0,0051 | 1.551 phiên (6,2 năm) |
| Quan hệ xuất hiện, R² = 2% | 0,0102 | 768 phiên (3,0 năm) |
| Quan hệ xuất hiện, R² = 5% | 0,0263 | 298 phiên (1,2 năm) |
| Quan hệ đảo dấu, R² = 1% | 0,0202 | 388 phiên (1,5 năm) |
| Quan hệ đảo dấu, R² = 5% | 0,1053 | 74 phiên |
| Biến động × 1,2 | 0,0377 | 208 phiên |
| Biến động × 1,5 | 0,2195 | 36 phiên |
| Biến động × 2 | 0,8069 | 10 phiên |

Tăng γ lên 10 lần chỉ làm trễ tăng khoảng 30% (ln γ từ 7,83 lên 10,13). Lợi suất vàng ngày có R² ngoài mẫu gần 0, nên
thay đổi quan hệ ở mức thực tế về cơ bản không phát hiện kịp bằng bất kỳ cách nào, còn biến động lộ ra sau vài tuần.

### 4.2 Mệnh đề suy biến của bộ dựa trên độ lớn sai số

Bộ chỉ nhìn \|e_t\| (hoặc e_t²) bỏ mất dấu của sai số so với feature. Với nhiễu chuẩn và f₁(x) − f₀(x) có phân phối
chuẩn:

- **Model đã biết quan hệ cũ (ŷ = f₀):** sau thay đổi, e_t chỉ đổi phương sai từ σ² lên σ²(1 + κ). Thông tin mỗi phiên
  còn KL = ½[κ − ln(1 + κ)] ≈ κ²/4, so với κ/2 nếu dùng đủ thông tin.
- **Model chưa học gì (ŷ ≈ 0), quan hệ đảo dấu:** khi f(x) có phân phối đối xứng, phân phối của e_t trước và sau như
  nhau, nên **không bộ nào chỉ nhìn \|e_t\| phát hiện được**.

| Đảo dấu, R² | Trễ tối thiểu, đủ thông tin | Trễ tối thiểu, chỉ độ lớn | Chậm gấp |
|---|---|---|---|
| 0,5% | 779 | 78.576 | 101 lần |
| 1% | 388 | 19.706 | 51 lần |
| 2% | 192 | 4.955 | 26 lần |
| 5% | 74 | 804 | 11 lần |
| 10% | 35 | 204 | 6 lần |

Quan hệ xuất hiện khi model chưa học gì (ŷ = 0): bộ chỉ nhìn độ lớn chậm gấp 39–399 lần (R² 5% → 0,5%).

### 4.3 Đối chiếu sơ bộ với giả lập của vòng thẩm định

- R² 5%: ADWIN + Page-Hinkley hiện tại có trễ 751–879 phiên, sát giới hạn "chỉ độ lớn" 804 phiên.
- R² 10%: đo được 271–335 phiên, giới hạn 204 phiên.
- R² 2%: giới hạn 4.955 phiên, dài hơn 2.039 phiên còn lại sau điểm đổi, khớp với tỉ lệ bắt 7,5–9,5%.

Nghĩa là **bộ hiện tại gần tối ưu cho kênh nó nhìn; nút thắt nằm ở kênh, không ở tham số.** Cần làm lại có kiểm soát,
vì giả lập thẩm định dùng nhiễu t(4) và mức báo lạc khác với bảng 4.2.

### 4.4 Việc cần làm

1. Viết chứng minh cho 4.1–4.2 với nhiễu chuẩn, rồi mở rộng: nhiễu t (đuôi dày); σ_t thay đổi (KL = E[(f₁ − f₀)² /
   (2σ_t²)]); quan hệ phi tuyến.
2. Kiểm bằng giả lập: CUSUM biết trước tham số phải đạt gần bảng 4.1; bộ chỉ nhìn độ lớn tốt nhất phải bám bảng 4.2.
3. Nêu rõ giới hạn của kết quả: là tiệm cận khi γ lớn; khi không biết tham số sau thay đổi (21 feature), bộ thực tế trả
   thêm chi phí cỡ (p/2) · ln n / KL.

## 5. Bộ phát hiện đề xuất: ba kênh

Đầu vào mỗi phiên, sau khi có nhãn (trễ nhãn h = 1 như cũ): x_t (21 feature, chuẩn hoá bằng scaler đóng băng), y_t,
σ̂_t, và tuỳ chọn ŷ_t của model đang chạy. σ̂_t mặc định là σ20; EWMA và GARCH là phương án so sánh, chọn trên giả lập.

### 5.1 Kênh quan hệ (R) — hai ứng viên, chọn bằng quy tắc ở mục 6.7

- **R-score — quan hệ trong dữ liệu, không cần model.** s_t = x̃_t · u_t, với u_t = y_t / σ̂_t, x̃_t là feature đã
  chuẩn hoá (có thể chia thêm độ biến động riêng của từng feature, chọn trên giả lập). Khi quan hệ không đổi, trung
  bình của s_t (hiệp phương sai dự báo giữa từng feature và lợi suất đã chuẩn hoá) không đổi; khi hệ số đổi, trung bình
  dịch. Theo dõi bằng CUSUM nhiều chiều (Crosier 1988) trên s_t trừ trung bình đoạn tham chiếu, chuẩn hoá bằng hiệp
  phương sai dài hạn. Kênh này dùng **hướng** nên giữ được thông tin bậc một (mục 4.2). Về bản chất gần với thủ tục
  của Demetrescu, Schmidt, Taylor (2025); phải đọc kỹ để nói rõ khác biệt (nhiều feature cùng lúc, gắn vào pipeline
  online, hiệu chuẩn bằng mô phỏng, gắn nhãn loại drift).
- **R-loss — model có còn hơn mốc không.** d_t = ℓ((y_t − ŷ_t) / σ̂_t) − ℓ(y_t / σ̂_t): chênh lệch sai số đã chuẩn hoá
  giữa model và dự báo 0. CUSUM hai phía trên d_t trừ trung bình tham chiếu, chuẩn hoá bằng phương sai dài hạn. Dùng
  được với mọi model, kể cả cây; gần với ý "forecast breakdown" của Giacomini & Rossi (2009). Model chưa học được gì
  thì kênh này không có thông tin, đúng với câu hỏi nó trả lời.
- **R-oracle — chỉ dùng trong giả lập:** CUSUM biết trước f₀, f₁, σ_t, để đo khoảng cách tới giới hạn 4.1.

### 5.2 Kênh biến động (V)

CUSUM hai phía (tăng và giảm) trên log(\|y_t\| / σ_ref), với σ_ref là độ lệch chuẩn của đoạn tham chiếu hiện tại
(không dùng σ20 vì σ20 tự theo kịp biến động). Thay cho ADWIN một phía của MOA. Kênh này chỉ gắn nhãn và báo cáo,
không kích hoạt việc học lại quan hệ.

### 5.3 Kênh đầu vào (X)

KS (hoặc MMD) trên feature đã chia độ biến động riêng, Bonferroni như cũ. Chỉ cảnh báo.

### 5.4 Hiệu chuẩn ngưỡng

- Mục tiêu (cần chốt, mục 11): mỗi kênh có ARL₀ ≥ γ dưới mọi giả thuyết không ở bảng 6.3.
- Ngưỡng tìm bằng Monte Carlo trên dữ liệu bán-giả-lập có cụm biến động, **không** trên dòng iid như bộ cũ.
- Sau mỗi lần xác nhận drift: đặt lại trung bình tham chiếu; kênh tạm im trong giai đoạn khởi động (cũ: khởi động 200,
  nghỉ 50; giá trị mới chọn trên giả lập).

### 5.5 Khi gắn vào P3 (cho RQ4)

Giao diện tương tự `DriftDetectors.update(...)` hiện có (trả về danh sách loại drift), thêm đầu vào x_t và ŷ_t. Chỉ
kênh R kích hoạt phản ứng cũ (mở đoạn nhớ, đặt lại Polyak, học tăng tốc); kênh V và X chỉ ghi lại.

## 6. Thiết kế thực nghiệm

### 6.1 Kỷ luật dữ liệu (L10)

| Bước | Được dùng | Không được dùng |
|---|---|---|
| Thiết kế, hiệu chuẩn, chọn phương án | Giả lập; X, σ20 và lợi suất 2003–2008 (ước lượng GARCH, block bootstrap) | Lợi suất 2009+ |
| Kiểm độ vững của sức phát hiện | Thêm X thật 2009–2026 (chỉ X; nhãn vẫn giả lập) | Lợi suất 2009+ |
| Áp dụng lên vàng (mục 6.8) | Lợi suất thật 2009–2026, **chạy một lần sau khi chốt** | Sửa thiết kế sau khi thấy kết quả |

Dữ liệu từ snapshot `2026-11-06`, 21 feature đã chốt. Không chạy lại code cũ, không đổi kết quả đã có của 3 pipeline.

### 6.2 Dữ liệu bán-giả-lập

y_t = x_tᵀ β_t + σ_t ε_t, trong đó:

- x_t: feature thật, block bootstrap từ 2003–2008 (khối 20–100 phiên), kéo dài thành 4.487 phiên;
- σ_t: (a) GARCH(1,1)-t ước lượng trên lợi suất vàng 2003–2008; (b) đường σ20 thật, block bootstrap; (c) như (a) nhưng
  mức biến động đổi ×1,5 hoặc ×2 tại một điểm;
- ε_t: phân phối t chuẩn hoá, bậc tự do ước lượng cùng GARCH;
- β_t: hướng ngẫu nhiên trong không gian feature (phương án phụ: hướng ridge ước lượng trên 2003–2008), co giãn để đạt
  R² mục tiêu.

### 6.3 Kịch bản

| Mã | Kịch bản | Vai trò |
|---|---|---|
| N0 | Quan hệ cố định (R² 0%, 1%, 5%), σ_t kiểu (a) hoặc (b) | Giả thuyết không |
| N1 | N0 + mức biến động đổi ×1,5 / ×2 | Không: kênh R không được báo; kênh V phải báo |
| N2 | N0 + phân phối feature đổi (ghép khối X của hai giai đoạn khác nhau) | Không: chỉ kênh X được báo |
| A1 | Quan hệ đảo dấu đột ngột | Thay thế |
| A2 | Quan hệ xuất hiện (0 → β) và biến mất (β → 0) | Thay thế: "túi khả năng dự báo" |
| A3 | β xoay dần trong 250 / 500 phiên | Thay thế: drift từ từ |
| A4 | Hai chế độ quan hệ lặp lại, mỗi 500–1.000 phiên | Thay thế: drift lặp |
| A5 | A1 xảy ra cùng lúc biến động ×2 | Thay thế: kiểm nhãn khi hai loại trùng nhau |

Lưới: R² ∈ {0,5; 1; 2; 5; 10}%; điểm đổi tại phiên 2.000 (như giả lập thẩm định), thêm 1.000 và 3.000 để kiểm độ vững;
500 lần lặp mỗi ô cho bộ rẻ, 200 cho bộ đắt; seed cố định.

### 6.4 Bộ so sánh

1. Bộ P3 hiện tại, đúng cấu hình cũ.
2. Bộ của CapyMOA 0.15.1 trên \|e\| và trên \|e\| / σ̂: ADWIN, PageHinkley, CUSUM, HDDMAverage, HDDMWeighted (KSWIN
   không có trong CapyMOA).
3. Thủ tục kinh tế lượng: CUSUM trên phần dư đệ quy đã chuẩn hoá (kiểu Chu, Stinchcombe, White 1996); nếu kịp, thủ tục
   của Harvey et al. (2021).
4. Bộ đề xuất: R-score, R-loss, V, X.
5. Giới hạn: R-oracle.

### 6.5 Thước đo

- Dưới N0–N2: ARL₀; xác suất ≥ 1 lần báo lạc trên 4.487 phiên; số lần kênh R báo sai khi chỉ biến động đổi.
- Dưới A1–A5: xác suất phát hiện trong H phiên; trễ trung vị; **hiệu suất** = trễ tối thiểu lý thuyết / trễ đo được;
  ma trận nhầm lẫn nhãn.
- Thời gian chạy.

### 6.6 Kết quả dự kiến (để đối chiếu sau, không phải tiêu chí)

Bộ dựa trên \|e\| giữ hành vi cũ: báo khi biến động đổi, gần như không thấy quan hệ dưới R² 5%. R-score và R-loss giữ
được mức báo lạc dưới N1 và nhanh hơn rõ ở R² 2–10%. Ở R² ≤ 1%, mọi bộ đều chậm, vì giới hạn ở mục 4.1.

### 6.7 Quy tắc chọn thiết kế (chốt trước khi chạy)

Trong các phương án kênh R (R-score, R-loss, hoặc cả hai với ngân sách báo lạc chia đôi) giữ đúng mức báo lạc ở mọi
kịch bản N0–N2, chọn phương án có xác suất phát hiện trung bình cao nhất trong 1.000 phiên trên A1–A5 với R² ∈ {2; 5}%.
Chênh dưới 2 điểm phần trăm thì chọn phương án đơn giản hơn. Chọn σ̂ (σ20, EWMA hay GARCH) theo cùng quy tắc.

### 6.8 Áp dụng lên vàng (chạy một lần)

- Cửa sổ thiết kế A (2009–2026, 4.039 phiên được học). Kênh R-loss dùng dự báo P2 đã lưu
  (`final/results/A/<model>/seed<n>/predictions.csv`), không cần chạy lại model.
- Báo cáo các lần báo theo kênh, đối chiếu với 3–4 lần báo của bộ cũ và 5 sự kiện D9.
- Cách đọc: nếu kênh R im lặng, kết luận là "không có thay đổi quan hệ nào **phát hiện được** ở mức R² thực tế; theo
  mục 4.1 cần nhiều năm", không phải "không có concept drift".
- Tuỳ chọn (RQ4): P3' = P3 dùng bộ mới, chạy thiết kế A, 5 seed, ghi nhãn **bổ sung** trong nhật ký.
- Tuỳ chọn: thêm vài tài sản khác (cần tải thêm dữ liệu miễn phí, xem mục 11).

## 7. Triển khai

- Code mới trong `final/drift/`: `bounds.py` (bảng giới hạn), `simulate.py` (bán-giả-lập, ước lượng GARCH),
  `channels.py` (R-score, R-loss, V, X), `baselines.py` (bọc bộ của CapyMOA và bộ P3 cũ), `calibrate.py`, `study.py`
  (chạy lưới, ghi CSV), `apply.py` (vàng). Cấu hình `final/config/drift_study.yaml`; kết quả `final/results/drift/`.
- Các script mô phỏng của vòng thẩm định 11/11/2026 (ước lượng GARCH, giả lập sức phát hiện; chưa nằm trong repo) được
  viết lại vào `final/drift/` kèm test.
- Test (`final/tests/test_drift.py`):
  - không nhìn trước: σ̂_t chỉ dùng dữ liệu đến phiên t;
  - kênh R không đổi khi nhân σ_t với một hằng số;
  - bộ chỉ nhìn \|e\| không có sức phát hiện khi quan hệ đảo dấu với ŷ = 0;
  - CUSUM biết trước tham số đạt bảng 4.1 trong sai số Monte Carlo;
  - mức báo lạc đã hiệu chuẩn giữ được trên một mẫu giả lập độc lập.
- Nhật ký: thêm phần mới trong `final/experiment_log.md`, theo cùng cách ghi.

## 8. Kế hoạch

| Tuần | Việc | Sản phẩm |
|---|---|---|
| 1 | Đọc văn liệu (mục 12); chứng minh 4.1–4.2; CUSUM biết trước tham số trong giả lập | Bảng và hình giới hạn |
| 2 | `simulate.py`, `baselines.py`; tái lập kết quả thẩm định trong code có test | Hành vi bộ cũ dưới N0–N2 và A1 |
| 3 | `channels.py`, `calibrate.py`; hiệu chuẩn ngưỡng | Ngưỡng các kênh |
| 4 | Chạy lưới mục 6.3, chọn thiết kế theo 6.7; **chốt protocol** (commit) | Bảng sức phát hiện, quyết định thiết kế |
| 5 | Áp dụng lên vàng; tuỳ chọn P3' | Kết quả mục 6.8 |
| 6–7 | Viết chương luận văn | Chương "Phát hiện drift khi tín hiệu yếu" |
| 8 | Dự phòng | |

**Bản tối thiểu (3–4 tuần)** nếu thời gian gấp: mục 4, hành vi bộ cũ dưới N0–N2 và A1, chỉ kênh R-loss, áp dụng lên
vàng.

## 9. Đóng góp dự kiến và vị trí so với văn liệu

| Mảng | Đã có | Đề cương thêm gì |
|---|---|---|
| Bộ phát hiện drift của ML stream (ADWIN, Page-Hinkley, HDDM, KSWIN…) | Theo dõi độ lớn sai số; ngưỡng dựa trên giả định độc lập | Chỉ ra suy biến trên chuỗi tài chính bằng lý thuyết và giả lập; kênh có hướng, hiệu chuẩn dưới cụm biến động |
| Giám sát gãy cấu trúc trong kinh tế lượng (Chu et al. 1996; Leisch et al. 2000; Harvey et al. 2021; Demetrescu et al. 2025) | Thống kê chịu được phương sai thay đổi, khống chế báo lạc, cho từng biến dự báo hoặc hồi quy tuyến tính | Gắn vào pipeline online learning dùng chung với mọi model; gắn nhãn ba loại drift; so trực tiếp với bộ của ML |
| Bộ phát hiện riêng cho tài chính (Neri 2021, bản arXiv) | Dựa trên đổi pha thị trường | Tách quan hệ khỏi biến động |
| Lý thuyết phát hiện thay đổi (Lorden 1971; Lai 1998) | Giới hạn tổng quát | Quy giới hạn ra R² cho bài toán dự báo lợi suất; mệnh đề về kênh độ lớn |

Phần có khả năng mới nhất là mục 4 (giới hạn theo R², mệnh đề suy biến, đối chiếu với số liệu). Bản thân bộ phát hiện
không mới về thống kê; cái mới là đặt đúng chỗ trong pipeline và đánh giá chặt.

## 10. Rủi ro

| Rủi ro | Hậu quả | Phương án |
|---|---|---|
| Kênh R im lặng trên vàng | Không có "phát hiện" để kể | Đã dự kiến; đọc theo mục 6.8, cùng giới hạn 4.1 và đối chứng dương ở 6.3 |
| Bộ đề xuất không hơn thủ tục kinh tế lượng | Phần phương pháp yếu | Dời đóng góp sang lý thuyết và so sánh chéo hai mảng; vẫn đủ cho một chương |
| Ước lượng hiệp phương sai dài hạn 21 chiều không ổn định | Báo lạc lệch mục tiêu | Giảm chiều (chiếu lên hướng tham chiếu), chuẩn hoá theo đường chéo + Bonferroni, hoặc tự chuẩn hoá |
| Phản biện: "chuẩn hoá theo σ đã có từ lâu" | Đóng góp bị coi là nhỏ | Nói thẳng như mục 9; nhấn mục 4 |
| Trễ tiến độ | Không kịp viết | Bản tối thiểu ở mục 8 |

## 11. Cần KhanhDQ quyết trước khi chốt

1. **Vị trí trong luận văn:** chương mới sau chương so sánh 3 pipeline (khuyến nghị), hay đổi trọng tâm luận văn.
2. **Mức báo lạc mục tiêu γ:** ví dụ ARL₀ ≥ 2.520 phiên (1 lần mỗi 10 năm) hay ≥ 4.487 phiên (không quá 1 lần trên độ
   dài thiết kế A).
3. **Có chạy P3' (RQ4) không.**
4. **Có thêm tài sản khác không** (cần tải thêm dữ liệu miễn phí và chốt snapshot mới).
5. **Hạn nộp luận văn**, để chọn bản tối thiểu hay bản đầy đủ.

## 12. Văn liệu

Đã kiểm thông tin xuất bản ngày 12/11/2026:

- Harvey, Leybourne, Sollis, Taylor (2021). Real-time detection of regimes of predictability in the U.S. equity
  premium. *Journal of Applied Econometrics* 36(1), 45–70.
- Demetrescu, Schmidt, Taylor (2025). Real-Time Monitoring for Stock Return Predictability in Nonstationary Volatility
  Environments. TRR 391 Working Paper 8 (bản sửa 05/2026).
- Neri (2021). Domain Specific Concept Drift Detectors for Predicting Financial Time Series. arXiv:2103.14079 (chưa thấy
  bản tạp chí).

Ghi từ trí nhớ, phải kiểm trước khi trích:

- Lý thuyết phát hiện thay đổi: Page (1954), *Biometrika*; Lorden (1971), *Annals of Mathematical Statistics*;
  Moustakides (1986), *Annals of Statistics*; Lai (1998), *IEEE Transactions on Information Theory*; Crosier (1988),
  CUSUM nhiều chiều, *Technometrics*.
- Kinh tế lượng: Chu, Stinchcombe, White (1996), *Econometrica*; Leisch, Hornik, Kuan (2000), *Econometric Theory*;
  Zeileis, Leisch, Kleiber, Hornik (2005), *Journal of Applied Econometrics*; Giacomini, Rossi (2009), *Review of
  Economic Studies*; Giacomini, Rossi (2010), *Journal of Applied Econometrics*; Bollerslev (1986), GARCH, *Journal of
  Econometrics*; Inclán, Tiao (1994), đổi phương sai, *JASA*.
- Drift trong ML stream: Bifet, Gavaldà (2007), ADWIN, SIAM SDM; Frías-Blanco et al. (2015), HDDM, *IEEE TKDE*; Raab,
  Heusinger, Schleif (2020), KSWIN, *Neurocomputing*; Gama et al. (2014), *ACM Computing Surveys*; Lu et al. (2019),
  *IEEE TKDE*.

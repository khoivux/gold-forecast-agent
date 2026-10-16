# Checklist — Online + Continual Learning cho dự đoán giá vàng

> Tài liệu làm việc. Tick dần từng ô. Nguyên tắc xuyên suốt: **không nhảy bậc** — mỗi tầng model phải tốt hơn tầng dưới trên đường cong prequential mới được đi tiếp.

**Cập nhật:** 2026-10-01

---

## Mục tiêu đặt đúng trước khi làm

Không phải mọi mục tiêu đều khó như nhau. Chọn đúng mục tiêu quan trọng hơn chọn đúng model.

| Mục tiêu | Mức dự báo được | Ghi chú |
|---|---|---|
| Mức giá $P_{t+h}$ | ~0 | Persistence là nghiệm. Không có đất. **Không làm.** |
| Log-return $r_{t+h}$ | rất mỏng | Nhiệm vụ **chính**. Thắng baseline 1–3% đã là kết quả thật |
| **Biến động** (realized volatility) | **khá mạnh** | Nhiệm vụ **phụ**. Chắc chắn có kết quả dương → bảo hiểm cho đồ án |
| Hướng (3 lớp, có vùng trung tính) | mỏng | Dễ đo, dễ ghép XAI |

- [ ] Đã chốt: nhiệm vụ chính = log-return, nhiệm vụ phụ = biến động

---

## Bước 0 — Chuẩn bị dữ liệu

- [ ] Tải giá vàng XAU/USD theo ngày, từ 2000 đến nay (~6500 phiên)
- [ ] Tải **DXY** — chỉ số sức mạnh đồng đô la Mỹ so với rổ tiền tệ
- [ ] Tải **lợi suất TIPS 10 năm** — lãi suất thực (lãi suất sau khi trừ lạm phát). Biến có liên hệ kinh tế chặt nhất với vàng
- [ ] Tải **VIX** — chỉ số đo mức độ lo sợ của thị trường chứng khoán
- [ ] Căn thời gian: chỉ giữ ngày vàng có giao dịch
- [ ] Ngày thiếu dữ liệu ngoại sinh → **forward fill** (lấy giá trị gần nhất *trước* đó)

> ⚠️ **Cấm nội suy (interpolate).** Nội suy lấy trung bình giữa giá trị trước và sau → dùng số liệu ngày mai để điền hôm nay → rò rỉ tương lai → mọi kết quả sai.

---

## Bước 1 — Chốt target

- [ ] Target = **log-return**, không phải mức giá:

$$r_t = \ln\left(\frac{\text{giá hôm nay}}{\text{giá hôm qua}}\right)$$

Ví dụ: giá 2000 → 2010 cho $r = \ln(2010/2000) = 0{,}00499$, tức tăng ~0,5%.

**Vì sao không dùng mức giá:** giá vàng liên tục lập đỉnh mới. Mỗi đỉnh mới là con số model chưa từng thấy, và họ nhà cây không ngoại suy được — nó sẽ dự đoán đúng bằng mức cao nhất từng thấy. Return thì luôn quanh 0 trong dải hẹp, model luôn ở trong vùng quen.

- [ ] Làm $h = 1$ trước (vòng 1)
- [ ] Thêm $h = 5$ (vòng 3)
- [ ] Thêm $h = 20$ (vòng 3)
- [ ] Nâng cấp: chia target cho biến động gần đây — $r_{t+h} / \hat\sigma_t$ (vòng 3). Can thiệp có tỉ lệ hiệu quả/công sức cao nhất

---

## Bước 2 — Tạo feature

**Feature** = các con số đưa vào model. Chuỗi giá thô **không có** feature, phải tự tạo từ quá khứ. Mục tiêu ~15–20 cột.

### Nhóm 1 — quá khứ của chính giá vàng
- [ ] 5 return gần nhất: $r_t, r_{t-1}, r_{t-2}, r_{t-3}, r_{t-4}$
- [ ] **Momentum**: tổng return 5 ngày, tổng return 20 ngày (đo đà tăng/giảm)
- [ ] Khoảng cách giá so với trung bình trượt 20 ngày và 50 ngày, tính theo %

### Nhóm 2 — độ biến động
- [ ] **Realized volatility** 5, 20, 60 ngày = độ lệch chuẩn của return trong cửa sổ (đo thị trường đang động mạnh hay yên)
- [ ] Tỉ số vol5 / vol20 — thị trường đang nóng lên hay nguội đi

### Nhóm 3 — biến ngoại sinh
- [ ] Return 1 ngày và 5 ngày của DXY
- [ ] Thay đổi lãi suất thực 1 ngày và 5 ngày — lấy **hiệu**, không lấy tỉ lệ (lợi suất có thể âm)
- [ ] VIX hôm nay, và thay đổi VIX 5 ngày

### Nhóm 4 — tổ hợp (cây KHÔNG tự tạo được, phải đưa vào tay)
- [ ] Return vàng 5 ngày **trừ** return DXY 5 ngày
- [ ] Độ dốc trung bình trượt

> ⚠️ **Quy tắc tuyệt đối:** mọi cột chỉ được tính từ dữ liệu **đến hết ngày $t$**. Không một giá trị nào từ $t+1$ trở đi được lọt vào.

- [ ] Cột nào cũng đã tự kiểm tra lại điều kiện trên

---

## Bước 3 — Vòng lặp prequential (BƯỚC QUAN TRỌNG NHẤT)

**Prequential evaluation** = đi qua dữ liệu **một lần duy nhất theo thứ tự thời gian**, mỗi ngày **dự đoán trước, học sau**.

Với mỗi ngày $t$ từ đầu đến cuối:

1. Cập nhật các bộ tính feature bằng dữ liệu ngày $t$
2. Tạo vector feature $x_t$
3. Model dự đoán $\hat y_t$ (dự báo cho ngày $t+h$) → **lưu dự đoán lại**
4. Nếu đã đến ngày biết nhãn của mẫu phát ngày $t-h$:
   - lấy dự đoán đã lưu, tính sai số
   - cập nhật các con số đánh giá
   - **BÂY GIỜ MỚI** cho model học mẫu $t-h$
5. Sang ngày tiếp theo

### Ba điều cấm

| Cấm | Vì sao |
|---|---|
| Trộn dữ liệu / k-fold cross-validation | Fold train chứa ngày *sau* fold test → model xem tương lai |
| Tính mean/std toàn chuỗi để chuẩn hoá | Tương lai lọt vào qua bộ chuẩn hoá. Phải tính dần, cập nhật mỗi ngày |
| Cho model học mẫu $t$ ngay tại ngày $t$ | Nhãn của nó là giá $t+h$, chưa tồn tại |

- [ ] Vòng lặp chạy đúng thứ tự dự đoán → học
- [ ] Hàng đợi trễ $h$ bước đã hoạt động
- [ ] Mọi bộ chuẩn hoá đều là **running** (cập nhật trong vòng lặp)
- [ ] Feature được tạo **trong** vòng lặp từ bộ trạng thái (deque + biến tích luỹ), không tạo sẵn cả bảng

> **Vì sao tạo feature trong vòng lặp:** khi tương lai không có trong bộ nhớ thì rò rỉ **bất khả thi** kể cả khi muốn. Nếu tạo sẵn cả bảng thì phải tự kiểm tra từng dòng biến đổi bằng mắt.

---

## Bước 4 — Ba con số đánh giá

Tính cả ba, vẽ cả ba thành đường cong theo thời gian trên cùng một trục.

- [ ] **(a) Sai số trung bình tích lũy** — cộng hết sai số rồi chia số ngày.
      *Dùng để:* xem tổng thể. *Nhược:* sau 3000 ngày, một tháng model hỏng cũng không làm nó nhích → không thấy model xấu đi.

- [ ] **(b) Sai số phai dần** — ngày cũ càng xa càng nhẹ. Mỗi ngày:

  $$S \leftarrow \text{sai số hôm nay} + \alpha \times S, \qquad N \leftarrow 1 + \alpha \times N, \qquad \text{kết quả} = S/N$$

  Chọn $\alpha = 0{,}995$ (nhớ ~200 ngày) hoặc $\alpha = 0{,}998$ (~500 ngày).
  *Dùng để:* thấy ngay khi model hỏng. **Đây là đường dùng nhiều nhất.**
  Chỉ cần giữ 2 biến, không cần lưu mảng.

- [ ] **(c) MASE** = sai số model **chia** sai số baseline.

  **Baseline** = dự báo "return = 0", tức "giá mai bằng giá nay".

  | MASE | Nghĩa |
  |---|---|
  | < 1 | Model thắng baseline |
  | ≈ 1 | Không hơn gì đoán bừa "không đổi" |
  | > 1 | Tệ hơn không làm gì |

> **MASE là con số duy nhất có ý nghĩa.** Sai số tính bằng USD vô nghĩa vì nó phụ thuộc giá vàng đang ở 1200 hay 3000.

- [ ] Vẽ đường cong, đánh dấu các mốc sự kiện thật (03/2020, 2022) lên cùng trục

---

## Bước 5 — Chạy model theo thứ tự

**Nguyên tắc:** mỗi model phải có MASE tốt hơn model trước mới đi tiếp. Không tốt hơn → dừng, tìm hiểu tại sao.

### 5.1 Baseline
- [ ] Dự báo luôn bằng 0. Ghi lại sai số → đây là mẫu số của MASE

### 5.2 Model tuyến tính online
- [ ] Chạy **SGD** — model tuyến tính, mỗi mẫu đi một bước nhỏ theo hướng giảm sai số
- [ ] Chạy **Passive-Aggressive** — cũng tuyến tính, nhưng **im lặng khi sai số nhỏ hơn ngưỡng $\varepsilon$**, chỉ sửa khi vượt ngưỡng
- [ ] So MASE với baseline

> **Rất có thể đây là model tốt nhất của bạn.** Khi tín hiệu rất mỏng, model đơn giản thắng — model phức tạp có đủ sức để học nhầm mẫu hình của nhiễu. Tính "im lặng" của Passive-Aggressive là ưu điểm thật với dữ liệu nhiễu nặng.

### 5.3 ARF-Reg (Adaptive Random Forest Regressor)
Rừng cây, trong đó: mỗi cây học dần từng mẫu một; mỗi cây có **bộ phát hiện drift riêng** (kém thì âm thầm nuôi cây dự bị ở nền rồi thay); mỗi lần chẻ chỉ xét tập con cột ngẫu nhiên nên bền với cột rác.

- [ ] **Giảm $\delta$** (độ tin cậy chẻ) — cây chỉ chẻ khi chắc chắn hơn
- [ ] **Tăng grace period** (số mẫu tối thiểu trước khi xét chẻ lần nữa)
- [ ] So MASE với 5.2

> **Vì sao phải siết:** cây dùng chặn Hoeffding để quyết định chẻ, mà chặn này **giả định mẫu độc lập**. Feature của bạn dùng cửa sổ lag chồng lấn — hai ngày liền nhau chia nhau phần lớn thông tin, không độc lập. Cây tưởng có nhiều bằng chứng hơn thực tế → chẻ sớm hơn mức đáng → học nhiễu.

> **Nếu cây gần như không chẻ, chỉ dự đoán hằng số — đó KHÔNG phải lỗi.** Đó là cây nói nó không tìm thấy bằng chứng đủ mạnh, và với giá vàng đó rất thường là câu trả lời đúng.

---

## Bước 6 — Ensemble có trọng số theo prequential

Giữ cả 3 model chạy **song song**. Mỗi ngày mỗi model đưa dự đoán riêng. Dự đoán cuối = **trung bình có trọng số**, model đang dự báo tốt thì trọng số cao.

$$w^{(j)} \propto \exp\left(-\eta \times \text{sai số phai dần của model } j\right)$$

rồi chia cho tổng để các trọng số cộng lại bằng 1.

- [ ] Cài pool 3 chuyên gia: {return = 0, Passive-Aggressive, ARF-Reg}
- [ ] Thử $\eta$ trong khoảng 1 → 10
- [ ] Vẽ **đồ thị trọng số theo thời gian**
- [ ] So MASE với model đơn lẻ tốt nhất

**Hai lợi ích:**

1. **Bền** — về dài hạn không tệ hơn model tốt nhất trong nhóm quá nhiều. Không cần đoán đúng model nào sẽ tốt, cứ giữ cả nhóm và để dữ liệu chọn.
2. **Cho sẵn nguyên liệu XAI** — đồ thị trọng số theo thời gian *chính là* câu chuyện về chế độ thị trường. Ví dụ: "tháng 3/2020 trọng số dồn hết về baseline → không model nào dự báo nổi giai đoạn đó". Agent viết lời giải thích từ đúng đồ thị này.

> Hướng này được chính Gama et al. (2013) gợi ý ở phần kết luận: *tracking the best expert* và *dynamic weighted majority* là ứng dụng trực tiếp của ước lượng phai dần.

---

## Bước 7 — Phát hiện drift, hai tầng

**Drift** = quan hệ giữa feature và giá thay đổi theo thời gian. Ví dụ: trước đây USD yếu thì vàng tăng; đến giai đoạn ngân hàng trung ương mua vàng ồ ạt, quan hệ đó vỡ.

Hai tầng vì **độ trễ khác nhau**:

### Tầng 1 — Cảnh báo sớm (KHÔNG cần nhãn → biết ngay hôm nay)
- [ ] **KSWIN** trên các cột feature

  So phân phối feature trong cửa sổ gần đây với phân phối dữ liệu cũ, bằng kiểm định Kolmogorov–Smirnov (phép so hai phân phối, không giả định dạng phân phối). Bắt được cả thay đổi **độ phân tán**, không chỉ trung bình — rất hợp dữ liệu tài chính nơi biến động đổi trước.

### Tầng 2 — Xác nhận (cần nhãn → trễ $h$ ngày)
- [ ] **ADWIN** trên chuỗi sai số của model

  Giữ cửa sổ sai số gần đây, thử **mọi** cách cắt thành hai nửa cũ/mới. Nếu có cách cắt nào mà trung bình hai nửa lệch quá ngưỡng → kết luận có thay đổi và **bỏ nửa cũ**. Cửa sổ tự co giãn: ổn định thì dài, vừa đổi thì ngắn.

- [ ] (tuỳ chọn) **Page-Hinkley** trên **tỉ số hai ước lượng phai dần** $R(i) = M_{\alpha_2}(i)/M_{\alpha_1}(i)$ với $\alpha_2 < \alpha_1$

  Page-Hinkley cộng dồn độ lệch so với trung bình đang chạy, giữ giá trị nhỏ nhất từng thấy của tổng dồn, báo động khi *tổng hiện tại − tổng nhỏ nhất* > $\lambda$. Tham số trong bài 2013: $\alpha_1 = 0{,}9994$, $\alpha_2 = 0{,}9970$. Nhanh hơn khoảng 10× nhưng **chính tác giả cảnh báo dễ báo động giả** → dùng làm tầng cảnh báo, không làm tầng quyết định.

### Xử lý khi có drift
- [ ] **Chỉ reset model đang yếu nhất, giữ các model còn lại**

> Reset cả hệ là ném đi đúng thứ vừa bỏ công xây. Nếu chế độ cũ quay lại thì phải học lại từ đầu — mà chế độ thị trường **có** quay lại.

- [ ] Đánh dấu thời điểm drift lên đồ thị sai số, đối chiếu với sự kiện thật

---

## Bước 8 — Nhiệm vụ phụ: dự đoán biến động

- [ ] Đổi target thành độ biến động 5 ngày tới (độ lệch chuẩn của return 5 ngày tới)
- [ ] Dùng **y nguyên** pipeline bước 2–7
- [ ] Báo cáo MASE

**Vì sao làm:** biến động có tính dự báo được **thật** — thị trường động mạnh hôm nay thì mai cũng có xu hướng động mạnh (*volatility clustering*). MASE 0,70–0,85 là mức bình thường đạt được. Nghĩa là bạn **chắc chắn** có một chương kết quả dương, không phụ thuộc hết vào nhiệm vụ chính.

---

## Bước 9 — Tự kiểm tra (dùng như stress test)

Nếu kết quả vượt mức "đáng nghi" → **đi tìm bug, đừng ăn mừng**.

| Nhiệm vụ | Kết quả thật | Đáng nghi có rò rỉ |
|---|---|---|
| Dự đoán mức giá | MASE ≈ 1,00 | MASE < 0,90 |
| Log-return, $h = 1$ | MASE 0,97 – 1,00 | MASE < 0,90 |
| Dự đoán hướng, $h = 1$ | đúng 51 – 53% | > 57% |
| Dự đoán biến động | MASE 0,70 – 0,85 | — |

**Chín trên mười lần rò rỉ nằm ở một trong hai chỗ:**
- [ ] Bộ chuẩn hoá được fit trên toàn chuỗi → đã kiểm tra
- [ ] Model được học mẫu $t$ trước khi nhãn $t+h$ tồn tại → đã kiểm tra

> Nếu ai báo cáo $R^2 = 0{,}99$ cho dự đoán giá vàng — họ đang học trên **mức giá**, model chỉ học thuộc "giá mai gần bằng giá nay".

---

## Thứ tự ưu tiên nếu ít thời gian

**Vòng 1 — phải có:**
Bước 0 → 1 (chỉ $h=1$) → 2 (gọn 8 cột) → 3 → 4 → 5.1 → 5.2 → 8

Hết vòng 1 là đã có hệ thống chạy được, đánh giá đúng, và một kết quả dương từ nhiệm vụ biến động.

**Vòng 2:** 5.3 (ARF-Reg) → 6 (ensemble) → 7 (drift)

**Vòng 3:** thêm $h = 5$, $h = 20$; thêm dữ liệu theo giờ; chuẩn hoá target theo biến động; đổi hàm mất mát sang Huber (giá vàng có đuôi dày, MSE bị vài ngày sốc chi phối)

---

## Lưu ý cho phần viết báo cáo

Hội đồng không cho điểm vì bạn đánh bại thị trường. Họ cho điểm vì **phương pháp luận đúng, đánh giá trung thực, hệ thống chạy được, và ba mục tiêu của đề tài khớp vào nhau**.

Một báo cáo nói *"model cải thiện 2,3% MASE so với persistence, phát hiện đúng 4/5 lần đổi chế độ với độ trễ trung bình 12 ngày, và XAI giải thích được vì sao trọng số chuyển khỏi ARF trong tháng 3/2020"* mạnh hơn hẳn một báo cáo nói $R^2 = 0{,}99$ — vì cái thứ hai sụp trong năm phút hỏi đáp.

Con số đáng nhớ từ Phụ lục A bài Gama 2013: để sai số prequential hội tụ về trung bình với sai số 1% ở mức tin cậy 95%, cần **ít nhất 18.444 quan sát**. Ở tần số ngày (~250 phiên/năm) con số đó là ~73 năm → ở tần số ngày bạn **không bao giờ** đạt mức tin cậy đó. Đây là lập luận để chuyển sang dữ liệu giờ, hoặc để nói thẳng giới hạn này trong báo cáo.

---

## Bảng tra thuật ngữ

| Thuật ngữ | Nghĩa |
|---|---|
| Log-return | Mức thay đổi giá tính bằng logarit tỉ số hai giá liền nhau |
| Feature | Các con số đưa vào model; với chuỗi thời gian phải tự tạo từ quá khứ |
| Target / nhãn | Thứ cần dự đoán |
| Horizon ($h$) | Dự báo trước bao nhiêu bước |
| Prequential evaluation | Đi một lần theo thời gian, mỗi mẫu dự đoán trước rồi học sau |
| Baseline / persistence | Model tầm thường để so sánh; ở đây là "giá mai bằng giá nay" |
| MASE | Sai số model chia sai số baseline; < 1 là thắng |
| Fading factor ($\alpha$) | Hệ số phai dần; ngày cũ càng xa trọng số càng nhẹ theo hàm mũ |
| Realized volatility | Độ lệch chuẩn của return trong một cửa sổ; đo mức dao động |
| Momentum | Tổng return trong một cửa sổ; đo đà tăng/giảm |
| Volatility clustering | Hiện tượng ngày động mạnh đi liền nhau thành cụm |
| Drift | Quan hệ feature → giá thay đổi theo thời gian |
| Covariate shift | Phân phối **feature** đổi, nhưng quan hệ feature → giá vẫn đúng |
| Concept drift | Quan hệ feature → giá **đổi thật** |
| Grace period | Số mẫu tối thiểu cây phải xem trước khi xét chẻ lần nữa |
| Ensemble | Chạy nhiều model song song rồi trộn dự đoán |
| Rò rỉ (leakage) | Thông tin tương lai lọt vào quá trình huấn luyện |
| Forward fill | Điền ô trống bằng giá trị gần nhất **trước** đó (an toàn) |

---

## Tài liệu tham khảo chính

1. **Gama, Sebastião, Rodrigues (2013)** — *On evaluating stream learning algorithms*, Machine Learning 90(3):317–346. → bản PDF đã có trong `Tài liệu tham khảo/`. Nguồn cho: prequential, cửa sổ trượt, fading factor, thống kê $Q$, drift detector dựa trên tỉ số hai ước lượng.
2. **Dawid (1984)** — *Statistical theory: the prequential approach*, JRSS A 147(2):278. → nguồn gốc khái niệm prequential.
3. **Hyndman & Koehler (2006)** — *Another look at measures of forecast accuracy*, IJF 22(4). → nguồn gốc MASE. PDF tại robjhyndman.com/papers/mase.pdf
4. **Žliobaitė, Bifet, Read, Pfahringer, Holmes (2015)** — *Evaluation methods and decision theory for classification of streaming data with temporal dependence*, Machine Learning 98. → lý do **bắt buộc** phải so với no-change baseline khi dữ liệu có tự tương quan.
5. **Grzenda, Gomes, Bifet (2020)** — *Delayed labelling evaluation for data streams*, DMKD 34. → phương pháp đánh giá khi nhãn đến trễ.
6. **Ikonomovska, Gama, Džeroski (2011)** — *Learning model trees from evolving data streams*, DMKD 23(1). → FIMT-DD, base learner của ARF-Reg.
7. **Gomes, Barddal, Ferreira, Bifet (2018)** — *Adaptive random forests for data stream regression*, ESANN 2018. → ARF-Reg. PDF mở trên trang proceedings ESANN.
8. **Gama et al. (2014)** — *A survey on concept drift adaptation*, ACM CSUR 46(4). → taxonomy các loại drift, phần delayed labels. PDF mở trên ACM.
9. **CapyMOA** — arXiv:2502.07432, tài liệu tại capymoa.org. Có sẵn vòng lặp prequential, các evaluator theo cửa sổ, ARF-Reg, các drift detector, và `ocl_train_eval_loop` cho phần continual learning.

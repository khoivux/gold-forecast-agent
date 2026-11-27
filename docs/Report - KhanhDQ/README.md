# Dự đoán giá vàng — Online + Continual Learning

Tài liệu chuẩn cho phần Online Learning của đồ án. Mọi quyết định trong file này đã được **chốt**; nếu đổi thì sửa ở đây trước, rồi mới sửa code.

**Cập nhật:** 2026-10-16

---

## 0. Mục tiêu đề tài

| # | Mục tiêu | Thành phần phụ trách |
|---|---|---|
| 1 | Online learning + Continual learning | CapyMOA: learner online, drift detector, pool model |
| 2 | Giải thích được kết quả (XAI) | Feature importance của cây · đường đi quyết định · đồ thị trọng số pool |
| 3 | AI Agent thu thập/chuẩn hoá dữ liệu + viết lời giải thích | Agent đọc đầu ra XAI + mốc drift → sinh văn bản |

---

## 1. Dữ liệu

### 1.1 Nguồn

| Chuỗi | Vai trò | Ghi chú |
|---|---|---|
| **XAU/USD** giá đóng cửa ngày | Chuỗi chính | Từ 2003 |
| **DXY** | Ngoại sinh | Chỉ số sức mạnh USD |
| **Lợi suất TIPS 10 năm** | Ngoại sinh | Lãi suất thực — biến có liên hệ kinh tế chặt nhất với vàng |
| **VIX** | Ngoại sinh | Chỉ số lo sợ thị trường |

### 1.2 Căn thời gian

- Chỉ giữ ngày vàng có giao dịch
- Ngày thiếu dữ liệu ngoại sinh → **forward fill** (lấy giá trị gần nhất *trước* đó)

> ⚠️ **Cấm nội suy (interpolate).** Nội suy lấy trung bình giữa trước và sau → dùng số liệu ngày mai để điền hôm nay → rò rỉ tương lai.

### 1.3 Mốc chia — CHỐT

| Đoạn | Từ | Đến | Số phiên | Dùng để |
|---|---|---|---|---|
| **Pretrain / burn-in** | 2003-01-01 | 2008-12-31 | ~1.512 | Pretrain (B2, M2) · burn-in (M1a) |
| **Đánh giá** | 2009-01-01 | nay | ~4.481 | Tính **mọi** chỉ số, cho cả 5 cấu hình |
| Tổng | | | ~5.993 | |

**Vì sao cắt ở 2008:**
- Đoạn pretrain chứa **hai chế độ** (2003–07 tăng đều + khủng hoảng 2008) → model offline không thiên lệch một chế độ
- Khủng hoảng 2008 nằm trong pretrain, **COVID 03/2020 nằm trong đánh giá** → test trên một cuộc khủng hoảng model **chưa từng thấy**
- Pretrain 1.512 mẫu / 19 tham số = **80 mẫu mỗi tham số**, thừa đủ
- Cắt muộn hơn sẽ ăn mất đợt tăng 2009–2011 — một chế độ giá trị cho đoạn đánh giá

### 1.4 Tám chế độ thị trường — CHỐT TRƯỚC, KHÔNG SỬA SAU KHI XEM KẾT QUẢ

| # | Từ | Đến | Chế độ |
|---|---|---|---|
| 1 | 2009-01-01 | 2011-08-31 | Hồi phục sau khủng hoảng, tăng lên đỉnh 1.920 |
| 2 | 2011-09-01 | 2015-12-31 | Giảm dài (bear market) |
| 3 | 2016-01-01 | 2018-12-31 | Đi ngang, biến động thấp |
| 4 | 2019-01-01 | 2020-02-29 | Tăng, lãi suất thực giảm |
| 5 | 2020-03-01 | 2020-04-30 | Sốc COVID (~45 phiên — chú ý sai số lớn) |
| 6 | 2020-05-01 | 2021-12-31 | Hậu COVID, nới lỏng tiền tệ |
| 7 | 2022-01-01 | 2023-12-31 | Fed siết, lãi suất thực tăng |
| 8 | 2024-01-01 | nay | Đỉnh liên tiếp, ngân hàng trung ương mua |

**Bảy mốc chuyển tiếp** = ranh giới giữa các chế độ liền kề. Dùng cho metric phản hồi drift.

Cặp đáng chú ý: **chế độ 2 (giảm 4 năm) ↔ chế độ 8 (đỉnh liên tiếp)** — hai chế độ ngược nhau hoàn toàn, lý tưởng để chứng minh catastrophic forgetting và hiệu quả của pool model.

---

## 2. Biến mục tiêu

### 2.1 Chốt: dự đoán log-return, KHÔNG dự đoán mức giá

$$y_t = r_{t+1} = \ln\frac{P_{t+1}}{P_t}, \qquad h = 1$$

- Model **học** trên $y_t / \hat\sigma_{20,t}$ (chuẩn hoá theo biến động 20 ngày)
- **Mọi metric tính trên $y_t$ gốc** — nhân $\hat\sigma$ lại trước khi đo

### 2.2 Bốn căn cứ định lượng cho lựa chọn này

Thí nghiệm kiểm chứng trên **bước đi ngẫu nhiên thuần** (2.710 phiên, σ = 0,9%/ngày) — nơi theo định nghĩa không tồn tại tín hiệu dự báo nào:

| Metric | Target = mức giá | Target = log-return |
|---|---|---|
| $R^2$ model | **0,9785** | −0,0076 |
| $R^2$ baseline "không làm gì" | **0,9784** | −0,0001 |
| **Chênh lệch $R^2$** | **0,00003** | — |
| MAPE | **0,732 %** | — |
| RelMAE | 0,9983 | 1,0018 |
| Đúng hướng | — | 50,18 % |

**(1) Metrics trên mức giá không phân biệt được model với việc không làm gì.** $R^2$ chênh $3\times10^{-5}$. Nguyên nhân: $R^2$ lấy **trung bình** làm mốc, RelMAE lấy **giá trị liền trước** làm mốc. Với chuỗi phi dừng, trung bình là mốc vô nghĩa.

**(2) 99,83% đã được cho sẵn.** $R^2$ của riêng "giá hôm nay = giá hôm qua" là 0,9983 → chỉ còn **0,17%** cho model. Đặt target là mức giá buộc model đốt dung lượng vào việc tái tạo $P_{t-1}$.

**(3) Mức giá liên tục ra khỏi miền đã học.** 2003→nay giá tăng nhiều lần; họ nhà cây (FIMT-DD, ARF-Reg) **không ngoại suy** → phẳng ra ở mọi đợt tăng.

**(4) Sai số USD làm drift detector báo giả.** Sai số USD ≈ (mức giá) × (sai số tương đối) → chuỗi sai số tăng dần chỉ vì vàng đắt hơn → ADWIN/Page-Hinkley báo drift cho một thứ không phải drift. Log-return cho chuỗi sai số gần dừng.

### 2.3 Nhiệm vụ phụ

Dự báo **biến động 5 ngày tới** (độ lệch chuẩn của return 5 ngày tới). Dùng y nguyên pipeline, chỉ đổi target. RelMAE kỳ vọng 0,70–0,85.

---

## 3. Đặc trưng (feature)

Chuỗi giá thô **không có** feature — phải tự tạo từ quá khứ. Mục tiêu **15–18 cột**.

### 3.1 Danh sách

**Nhóm 1 — quá khứ của chính giá vàng**
- 5 return gần nhất: $r_t, r_{t-1}, \dots, r_{t-4}$
- Momentum: tổng return 5 ngày, tổng return 20 ngày
- Khoảng cách giá so với MA20 và MA50, tính theo %

**Nhóm 2 — biến động**
- Realized volatility 5, 20, 60 ngày (độ lệch chuẩn return trong cửa sổ)
- Tỉ số vol5 / vol20

**Nhóm 3 — ngoại sinh**
- Return DXY 1 ngày và 5 ngày
- Thay đổi lãi suất thực 1 ngày và 5 ngày — lấy **hiệu**, không lấy tỉ lệ (lợi suất có thể âm)
- VIX hôm nay, thay đổi VIX 5 ngày

**Nhóm 4 — tổ hợp** (cây KHÔNG tự tạo được, phải đưa vào tay)
- Return vàng 5 ngày **trừ** return DXY 5 ngày
- Độ dốc MA20

### 3.2 Quy tắc tuyệt đối

> Mọi cột chỉ được tính từ dữ liệu **đến hết ngày $t$**. Không một giá trị nào từ $t+1$ trở đi được lọt vào.

**Phép thử tin tức** — áp cho từng cột: *"nếu hôm nay là ngày phát dự báo, tôi có thực sự biết con số này chưa?"* Không trả lời chắc chắn được → bỏ cột đó.

### 3.3 Cách tạo — chọn cách B

| | Cách | Rủi ro rò rỉ |
|---|---|---|
| A | Tạo sẵn cả bảng feature rồi mới chạy | Phải tự kiểm tra từng dòng biến đổi bằng mắt |
| **B** | **Tạo feature trong vòng lặp** từ bộ trạng thái (hàng đợi 60 return gần nhất + biến tích luỹ) | **Rò rỉ bất khả thi về cấu trúc** — tương lai không có trong bộ nhớ |

Dùng `capymoa.stream.preprocessing` cho cách B.

---

## 4. Vòng lặp prequential

**Prequential evaluation** = đi qua dữ liệu **một lượt duy nhất theo thứ tự thời gian**, mỗi ngày **dự đoán trước, học sau**.

### 4.1 Quy trình (mỗi ngày $t$)

1. Cập nhật các bộ tính feature bằng dữ liệu ngày $t$
2. Tạo vector feature $x_t$
3. Model dự đoán $\hat y_t$ (dự báo cho ngày $t+h$) → **đẩy $(x_t, \hat y_t, t)$ vào hàng đợi trễ**
4. Nếu hàng đợi có mẫu phát ngày $t-h$ (nhãn của nó bây giờ đã biết):
   - lấy ra, tính sai số từ dự đoán đã lưu
   - cập nhật các con số đánh giá
   - **BÂY GIỜ MỚI** cho model học mẫu đó
5. Sang ngày tiếp theo

### 4.2 Ba điều cấm

| Cấm | Vì sao |
|---|---|
| Trộn dữ liệu / k-fold cross-validation | Fold train chứa ngày **sau** fold test → model xem tương lai |
| Tính mean/std toàn chuỗi để chuẩn hoá | Tương lai lọt vào qua bộ chuẩn hoá. Phải **running**, cập nhật mỗi ngày |
| Cho model học mẫu $t$ ngay tại ngày $t$ | Nhãn của nó là giá $t+h$, chưa tồn tại |

### 4.3 Cơ sở lý thuyết

Gama, Sebastião & Rodrigues (2013) chứng minh: với dữ liệu **dừng** và thuật toán học **nhất quán**:

| Ước lượng | Giới hạn |
|---|---|
| Holdout | $= B$ (sai số Bayes) |
| Prequential tích lũy | $= B$ |
| Prequential cửa sổ trượt | $= B$ |
| Prequential phai dần | $\approx B$ (**xấp xỉ**, không phải bằng) |

Ý nghĩa: prequential **không kém holdout** về tính đúng đắn, nên được phép bỏ holdout. Và cơ chế quên (cửa sổ, phai dần) **không làm ước lượng bị chệch**.

Khi trích: ba cái đầu là **đẳng thức**, cái phai dần là **xấp xỉ**. Giữ đúng chữ đó.

Bài này cũng cho phép rõ tình huống nhãn trễ: *"in the prequential framework, we do not need to know the true value $y_i$ for all points in the stream. The framework can be used in situations of limited feedback by computing the loss function and $S_i$ for points where $y_i$ is known."*

### 4.4 Con số cần nêu trong báo cáo

Phụ lục A của bài 2013: để sai số prequential hội tụ về trung bình với sai số 1% ở độ tin cậy 95%, cần **ít nhất 18.444 quan sát**. Hiện có 5.993 = **32%**.

Câu nên viết:

> *"Với 4.481 phiên đánh giá, sai số ước lượng của các chỉ số tuyệt đối là khoảng ±1,5%. Các kết luận trong chương này dựa trên **so sánh theo cặp** giữa các cấu hình chạy trên cùng một dòng dữ liệu, nơi tương quan sai số giữa các cấu hình làm phương sai của chênh lệch nhỏ hơn đáng kể, và được kiểm định bằng Diebold–Mariano."*

---

## 5. Năm cấu hình

| | Cấu hình | Thuộc OL? | Mô tả |
|---|---|---|---|
| **B1** | `NoChange` | ❌ baseline | Dự báo $\hat y = 0$ (giá mai = giá nay) |
| **B2** | Offline + retrain định kỳ | ❌ baseline | Retrain **từ đầu** mỗi **63 phiên** trên cửa sổ **504 phiên** |
| **M1a** | Online hoàn toàn (có burn-in) | ✔ | Khởi tạo trắng **2003**, đo từ 2009 |
| **M1b** | Online hoàn toàn (trắng) | ✔ | Khởi tạo trắng **2009**, đo từ 2009 |
| **M2** | Pretrain + online | ✔ | Pretrain 2003–2008, online từ 2009 |

> **Vì sao tách M1a / M1b:** M2 vs M1b trả lời "pretrain có hơn khởi động trắng" — câu trả lời hiển nhiên. M2 vs M1a trả lời "pretrain có hơn việc chỉ bỏ 1.512 phiên đầu khỏi phần đo (burn-in)" — **câu hỏi thật**, vì burn-in rẻ hơn và không mất dữ liệu. Nếu chỉ chạy M1b, bạn chứng minh một điều ai cũng biết.

### 5.1 Model bên trong các cấu hình OL

| Model | Tham số | Mẫu/tham số | Dùng? |
|---|---|---|---|
| Tuyến tính 18 feature (`PassiveAggressiveRegressor`) | 19 | 236 | ✔ **chính** |
| `FIMTDD` | tự điều chỉnh | — | ✔ (không chẻ lần nào thì nó **chính là** model tuyến tính → an toàn) |
| `AdaptiveRandomForestRegressor` | tự điều chỉnh | — | ✔ (siết $\delta$ nhỏ, grace period lớn) |
| MLP 8 nơ-ron ẩn | 97 | 46 | ⚠ đưa vào pool làm một chuyên gia |
| MLP 32+ nơ-ron | 385+ | ≤12 | ❌ |
| LSTM 64 | 19.300 | 0,2 | ❌ **loại** |

### 5.2 Núm kỹ thuật — cố định giống nhau giữa các cấu hình để so công bằng

| Núm | Giá trị |
|---|---|
| Loss **học** | **Huber, $\delta = 1{,}5$** (target đã chuẩn hoá nên $\delta$ không đơn vị) |
| Loss **đo** | **MAE** trên return gốc |
| Trung bình hoá trọng số (Polyak) | $\bar w \leftarrow 0{,}95\,\bar w + 0{,}05\,w$, **dự đoán bằng $\bar w$** |
| Winsorize feature | về $[-3\sigma, +3\sigma]$ |
| Mini-batch | **1** (không dùng batch lớn — cần phản ứng hơn cần bước mượt) |
| Drift detector ăn | $\lvert e\rvert$, **không** bình phương |

---

## 6. BỘ METRICS — BẢN CHỐT

### 6.1 Tám quy ước nền

| # | Quy ước | Giá trị |
|---|---|---|
| 1 | Đoạn đánh giá | 2009-01-01 → nay, 4.481 phiên. **Không chỉ số nào tính ngoài đoạn này** |
| 2 | Target | $y_t = r_{t+1}$, $h = 1$ |
| 3 | Model học trên | $y_t/\hat\sigma_{20,t}$ |
| 4 | **Mọi metric tính trên** | $y_t$ **gốc** |
| 5 | **Hàm loss để đo** | **MAE** — dù model học bằng loss gì |
| 6 | Baseline chuẩn | **B1 = `NoChange`** |
| 7 | Hệ số phai dần | $\alpha = 0{,}995$ cho **mọi** đại lượng phai dần |
| 8 | Chạy | **Một lượt duy nhất**, 5 cấu hình song song |

Quy ước 5 là cái làm bộ metrics thành "dùng chung": model học bằng Huber, MSE hay $\varepsilon$-insensitive đều được, nhưng **đo thì cùng một thước**.

### 6.2 Metric chính — một cái duy nhất

Ký hiệu: $e_t^{(c)} = y_t - \hat y_t^{(c)}$ · $T$ = đoạn đánh giá · $m = 4481$

$$\boxed{\ \text{RelMAE}^{(c)} = \frac{\frac{1}{m}\sum_{t\in T}\lvert e_t^{(c)}\rvert}{\frac{1}{m}\sum_{t\in T}\lvert e_t^{(B1)}\rvert}\ }$$

Tử và mẫu tính trên **cùng $T$, cùng thứ tự mẫu**. Vì B1 dự báo 0 nên mẫu số $= \frac{1}{m}\sum\lvert y_t\rvert$.

| RelMAE | Nghĩa |
|---|---|
| < 1 | Thắng baseline |
| = 1 | Bằng baseline |
| > 1 | Tệ hơn không làm gì |

**Khoảng tin cậy 95%:** moving block bootstrap, khối $L = 20$ phiên, $B = 2000$ lần. **Lấy mẫu cặp** $(e_t^{(c)}, e_t^{(B1)})$ trong cùng khối — không lấy độc lập, nếu không sẽ phá mất tương quan và KTC rộng giả.

> **Quy tắc xếp hạng: xếp 5 cấu hình bằng RelMAE, và chỉ bằng RelMAE.** Mười một metric còn lại giải thích *vì sao*, không dùng để xếp hạng.

#### Vì sao RelMAE, không phải MASE gốc

MASE của Hyndman & Koehler (2006) có mẫu số là MAE của naive **in-sample** (trên tập huấn luyện), một hằng số. Ba vấn đề:

**(1) Mẫu số in-sample không đại diện cho đoạn đánh giá.** Thử nghiệm với một model **dự báo y hệt baseline** (nên metric đúng phải cho 1,00):

| | Kết quả |
|---|---|
| MAE model = MAE baseline trên đoạn đánh giá | 0,6387% |
| Mẫu số MASE gốc (naive trên 2003–2008) | 0,9588% |
| **RelMAE** | **1,0000** ✔ |
| **MASE gốc** | **0,6661** ❌ báo "giỏi hơn 33%" |

Toàn bộ "cải thiện" đó đến từ việc 2003–2008 chứa khủng hoảng 2008, biến động cao hơn đoạn đánh giá.

**(2) Mẫu số cố định làm các chế độ không so được với nhau.** Cùng model "bằng baseline": MASE gốc ra 1,132 / 0,492 / 1,726 ở ba giai đoạn có biến động khác nhau → phá hỏng bảng theo chế độ.

**(3) Tính mẫu số trên toàn chuỗi là rò rỉ.**

**Lý do gốc:** MASE sinh ra để so sánh sai số **giữa nhiều chuỗi khác đơn vị** (M-competition). Bài này là **một chuỗi, nhiều model** → công cụ khác.

**Quan hệ gọn:** $Q_i = \log\dfrac{S_i^A}{S_i^B} = \log(\text{RelMAE tại } i)$ — nên RelMAE (một con số) và $Q_t^\alpha$ (đường cong) là **cùng một đại lượng ở hai độ phân giải**.

**Câu phải viết trong báo cáo:**

> *"Trong báo cáo này, chỉ số tương đối được định nghĩa là $\text{RelMAE} = \text{MAE}(\text{model}) / \text{MAE}(\text{persistence})$, trong đó cả tử số và mẫu số được tính trên cùng đoạn đánh giá và cùng thứ tự mẫu. Định nghĩa này khác với MASE của Hyndman & Koehler (2006), nơi mẫu số là sai số naive tính trên tập huấn luyện. Lựa chọn mẫu số out-of-sample là cần thiết vì (i) tránh dùng thông tin ngoài đoạn đánh giá, và (ii) giữ cho chỉ số so sánh được giữa các chế độ thị trường có độ biến động khác nhau."*

### 6.3 Metric hỗ trợ dùng chung (11 cái)

#### Nhóm A — Độ chính xác

| # | Metric | Công thức |
|---|---|---|
| A1 | **MAE (%)** | $\frac{100}{m}\sum_{t\in T}\lvert e_t\rvert$ |
| A2 | **MAE (USD)** | $\frac{1}{m}\sum_{t\in T}\lvert P_t e^{\hat y_t} - P_{t+1}\rvert$ — **luôn in kèm MAE USD của B1** |
| A3 | **Đúng hướng (%)** | $\frac{100}{m'}\sum \mathbb{1}[\operatorname{sign}\hat y_t = \operatorname{sign} y_t]$, loại phiên $y_t = 0$ khỏi $m'$ |
| A4 | **Theil's U2** | $\text{RMSE}^{(c)} / \text{RMSE}^{(B1)}$ |

> **A3 là ngoại lệ duy nhất của nguyên tắc "dùng chung cho cả 5":** B1 không có hướng (luôn xuất 0) → ô của nó ghi "—", mốc so sánh là **50%** (tung đồng xu), không phải B1. Phải nói rõ trong caption.
>
> A3 cũng là **máy phát hiện rò rỉ**: > 57% ⇒ dừng lại tìm bug trước khi mừng.

#### Nhóm B — Theo thời gian (dạng đồ thị)

| # | Metric | Công thức |
|---|---|---|
| B1′ | **Sai số phai dần** $\tilde L_t$ | $S_t = \lvert e_t\rvert + \alpha S_{t-1}$ · $N_t = 1 + \alpha N_{t-1}$ · $\tilde L_t = S_t/N_t$ |
| B2′ | **$Q_t^\alpha$ so với B1** | $\log\dfrac{\lvert e_t^{(c)}\rvert + \alpha S_{t-1}^{(c)}}{\lvert e_t^{(B1)}\rvert + \alpha S_{t-1}^{(B1)}}$ — **âm = đang thắng B1** |
| B3′ | **RelMAE theo chế độ** | Với mỗi chế độ $g$: $\dfrac{\frac{1}{\lvert g\rvert}\sum_{t\in g}\lvert e_t^{(c)}\rvert}{\frac{1}{\lvert g\rvert}\sum_{t\in g}\lvert e_t^{(B1)}\rvert}$ — **mẫu số tính riêng trong chế độ đó** |

Mẫu số riêng từng chế độ ở B3′ là **bắt buộc** — nếu dùng mẫu số chung, các cột phản ánh độ biến động của giai đoạn chứ không phản ánh model.

#### Nhóm C — Phản hồi drift

Với mỗi mốc chuyển tiếp $t_0$ (7 mốc):

| # | Metric | Định nghĩa |
|---|---|---|
| C1 | **Thời gian phục hồi** | Mức nền $\tilde L_{\text{base}}$ = TB $\tilde L_t$ trên 60 phiên **trước** $t_0$. Thời gian phục hồi = $k$ nhỏ nhất sao cho $\tilde L_{t_0+k} \le 1{,}1\,\tilde L_{\text{base}}$ **và giữ được 10 phiên liên tiếp**. Không phục hồi trong 250 phiên → ghi "không phục hồi" |
| C2 | **Độ sụt tối đa** | $\dfrac{\max_{k \le 120}\tilde L_{t_0+k}}{\tilde L_{\text{base}}}$ |

Điều kiện "giữ được 10 phiên" là bắt buộc — không có nó, một phiên may mắn bị tính là đã phục hồi.

#### Nhóm D — Chi phí tính toán

| # | Metric | Định nghĩa |
|---|---|---|
| D1 | **Số lần chạm mẫu** | Số lần một mẫu được truyền vào hàm cập nhật của learner, cộng dồn cả chạy. B2 = (số lần retrain) × (cửa sổ) × (số epoch). **Độc lập máy** |
| D2 | **Thời gian cập nhật: TB và tối đa** (ms/phiên) | Đo quanh **chỉ lời gọi cập nhật learner**, không tính thời gian tính feature |
| D3 | **Số mẫu learner phải lưu** | Không tính bộ tính feature. B1 = 0 · B2 = 504 · M1a/M1b/M2 = 0 |

D2 phải có **cả hai** con số: B2 nhanh ở phiên thường nhưng "đứng" khi retrain — chỉ con số tối đa mới lộ ra.

**Số lần chạm mẫu — tính trước:**

| Cấu hình | Số lần retrain | Lần chạm mẫu | So với M1 |
|---|---|---|---|
| B2 retrain hàng tháng (21) | 213 | 107.352 | **24,0×** |
| **B2 retrain hàng quý (63)** | **71** | **35.784** | **8,0×** |
| B2 retrain nửa năm (126) | 35 | 17.640 | 3,9× |
| B2 retrain hàng năm (252) | 17 | 8.568 | 1,9× |
| **M1 online hoàn toàn** | — | **4.481** | **1,0×** |
| M2 pretrain + online | 1 | 5.993 | 1,3× |

Nếu model là mạng neural 50 epoch mỗi lần retrain: B2 hàng quý = 781.200 lần chạm = **400×** so với M1.

#### Nhóm E — Kiểm định

| # | Metric | Định nghĩa |
|---|---|---|
| E1 | **Diebold–Mariano** | Trên chuỗi $d_t = \lvert e_t^{(A)}\rvert - \lvert e_t^{(B)}\rvert$. $\text{DM} = \bar d / \sqrt{\widehat{\mathrm{Var}}_{\text{HAC}}(\bar d)}$, Newey–West **độ trễ 5**, $p$-value hai phía |

Ghi chú biện luận: với $h = 1$ lý thuyết cho phép độ trễ 0, nhưng chuỗi chênh lệch sai số thực tế có tự tương quan nên độ trễ dương là lựa chọn thận trọng.

**Năm cặp bắt buộc:**

| Cặp | Trả lời |
|---|---|
| M1a – B1 | Online có dùng được không |
| M2 – B1 | Pretrain+online có dùng được không |
| **M1a – B2** | **Online vs retrain định kỳ** ← câu hỏi chính |
| M2 – M1a | Pretrain có hơn burn-in không |
| M2 – M1b | Pretrain có hơn khởi động trắng không |

### 6.4 Chẩn đoán riêng — KHÔNG vào bảng chung

| Metric | Chỉ áp cho | Vì sao tách ra |
|---|---|---|
| **Đồ thị lão hoá model** — MAE theo tuổi model (0→62 phiên kể từ lần retrain), nhóm 7 phiên | **Chỉ B2** | M1/M2 không có khái niệm "tuổi". 71 chu kỳ × ~497 quan sát mỗi nhóm → phép đo vững. **Bằng chứng trực tiếp nhất cho câu hỏi chính** |
| **Thời gian đạt năng lực** — số phiên để RelMAE chạy lần đầu < 1,0 | M1a, M1b, M2 | B1, B2 không học nên vô nghĩa |
| **RelMAE hai cửa sổ** — 250 phiên đầu vs 4.231 phiên còn lại | M1a, M1b, M2 | Tách lợi ích khởi động khỏi lợi ích dài hạn |

Đặt vào mục riêng, ghi rõ *"chẩn đoán riêng, không dùng để xếp hạng"*.

**Cách đọc đồ thị lão hoá:**

| Hình dạng đường B2 | Nghĩa |
|---|---|
| **Dốc lên** | Model B2 cũ dần giữa hai lần retrain → online learning có giá trị thật |
| **Phẳng** | Retrain định kỳ đã đủ → online không cần thiết. **Cũng là kết quả báo cáo được** |
| B2 ở tuổi 0–6 vẫn không hơn M1a | Online thắng toàn diện |

Một con số rút ra: $\text{Tốc độ lão hoá} = \dfrac{\text{MAE(nửa sau chu kỳ)} - \text{MAE(nửa đầu)}}{\text{MAE(nửa đầu)}} \times 100\%$

### 6.5 Đã bỏ, và lý do — giữ làm câu trả lời phản biện

| Bỏ | Lý do |
|---|---|
| **$R^2$** | Trên mức giá: không phân biệt được model với baseline ($\Delta = 3\times10^{-5}$). Trên return: chỉ là biến đổi đơn điệu của Theil's U → trùng lặp |
| **MAPE** | Trên return thì vỡ về toán (chia cho số gần 0). Trên giá thì nói dối |
| **MASE gốc** | Mẫu số in-sample → sai lệch và làm các chế độ không so được. Thay bằng RelMAE |
| **RMSE đứng một mình** | Bị đuôi chi phối. Giữ chỉ dưới dạng Theil's U |
| **Bộ nhớ đỉnh (MB)** | Phụ thuộc cài đặt. Thay bằng D3 |
| **Sharpe, max drawdown** | Cần giả định phí giao dịch và trượt giá → **phụ lục**, không vào bảng chính |
| **MTFA / MTD / MTR** | Chỉ 7 mốc chuyển tiếp → không đủ để ước lượng tỉ lệ. Báo cáo mô tả thay thế |
| **Forward/backward transfer** | Thuộc chương continual learning, không trộn vào bảng so 5 cấu hình |

---

## 7. Năm bảng + ba đồ thị

### Bảng 1 — Chính

| Cấu hình | **RelMAE [KTC 95%]** | MAE (%) | MAE (USD) | Đúng hướng (%) | Theil's U | DM $p$ vs B1 |
|---|---|---|---|---|---|---|
| B1 | 1,000 | | | — | 1,000 | — |
| B2 | | | | | | |
| M1a | | | | | | |
| M1b | | | | | | |
| M2 | | | | | | |

### Bảng 2 — Chi phí

| Cấu hình | Lần chạm mẫu | ms/phiên TB | ms tối đa | Mẫu learner phải lưu |
|---|---|---|---|---|

### Bảng 3 — Phản hồi drift

Trung bình + chi tiết 7 mốc chuyển tiếp × (thời gian phục hồi, độ sụt tối đa)

### Bảng 4 — Theo chế độ

| Cấu hình | Số phiên → | CĐ1 | CĐ2 | CĐ3 | CĐ4 | CĐ5 | CĐ6 | CĐ7 | CĐ8 |
|---|---|---|---|---|---|---|---|---|---|
| B1 | | 1,000 | 1,000 | 1,000 | 1,000 | 1,000 | 1,000 | 1,000 | 1,000 |
| B2 | | | | | | | | | |
| M1a | | | | | | | | | |
| M1b | | | | | | | | | |
| M2 | | | | | | | | | |

**Thêm hàng "số phiên"** — chế độ 5 (COVID) chỉ ~45 phiên nên RelMAE ở đó có sai số lớn, phải cho người đọc thấy.

### Bảng 5 — Kiểm định cặp

| Cặp | $\Delta$RelMAE | DM stat | $p$ | Kết luận |
|---|---|---|---|---|

### Đồ thị

| | Nội dung |
|---|---|
| **G1** | Sai số phai dần $\tilde L_t$, 5 đường + 7 mốc chuyển tiếp — **hình quan trọng nhất của báo cáo** |
| **G2** | $Q_t^\alpha$ so với B1, 4 đường (B2, M1a, M1b, M2); đường 0 = ngang baseline |
| **G3** | **Đường biên chi phí–độ chính xác**: X = lần chạm mẫu (log), Y = RelMAE. B2 ở 4 tần suất retrain thành đường; M1a, M1b, M2 là điểm rời. **Nếu M1a nằm dưới–trái đường B2 → online learning chi phối** |

---

## 8. Ngưỡng kết luận — CHỐT TRƯỚC KHI CHẠY

| | Giả thuyết | Chấp nhận khi | Nếu không đạt, kết luận viết là |
|---|---|---|---|
| **H1** | Model dùng được | RelMAE(M1a hoặc M2) < 1,00 **và** DM $p$ < 0,05 vs B1 | "Không có bằng chứng model vượt persistence trên bộ dữ liệu này" |
| **H2** | Online chính xác hơn retrain định kỳ | RelMAE(M1a) < RelMAE(B2) **và** DM $p$ < 0,05 | "Hai phương pháp tương đương về độ chính xác" |
| **H3** | Online rẻ hơn | D1(M1a) < D1(B2) | — (chắc chắn đạt: 1,0× vs 8,0×) |
| **H4** | Pretrain bỏ được giai đoạn non | RelMAE(M2) < RelMAE(M1b) trên 250 phiên đầu | "Pretrain không rút ngắn khởi động đáng kể" |
| **H5** | Pretrain có lợi dài hạn | RelMAE(M2) < RelMAE(M1a) trên phần còn lại, $p$ < 0,05 | "Pretrain chỉ có giá trị ở giai đoạn khởi động" |

**H2 có thể không đạt, và đó vẫn là kết quả tốt.** Khi đó kết luận bằng H3:

> *"Online learning cho độ chính xác tương đương retrain định kỳ, với chi phí tính toán thấp hơn 8 lần và không cần lưu trữ dữ liệu lịch sử."*

Đó là một kết luận hoàn chỉnh về online learning, và đúng với bản chất của nó hơn là việc cố chứng minh nó chính xác hơn.

### Bảng tự kiểm tra rò rỉ

| Nhiệm vụ | Kết quả thật | Đáng nghi có rò rỉ |
|---|---|---|
| Log-return, $h = 1$ | RelMAE 0,97 – 1,00 | RelMAE < 0,90 |
| Dự đoán hướng, $h = 1$ | 51 – 53% | **> 57%** |
| Dự đoán biến động | RelMAE 0,70 – 0,85 | — |

Chín trên mười lần rò rỉ nằm ở **một trong hai chỗ**:
- [ ] Bộ chuẩn hoá được fit trên toàn chuỗi
- [ ] Model được học mẫu $t$ trước khi nhãn $t+h$ tồn tại

---

## 9. Lộ trình thực thi

### Vòng 1 — phải có

- [ ] Tải và ghép dữ liệu 2003 → nay, forward fill
- [ ] Tạo 8 feature cốt (2 lag, momentum 5, vol20, tỉ số vol, DXY 5 ngày, lãi suất thực 5 ngày, khoảng cách MA20)
- [ ] Dựng vòng lặp prequential + hàng đợi trễ $h$
- [ ] Cài 3 con số đo: $P_e$ tích lũy, $\tilde L_t$ phai dần ($\alpha = 0{,}995$), RelMAE
- [ ] Chạy B1 (`NoChange`) — lấy mẫu số RelMAE
- [ ] Chạy M1a với `PassiveAggressiveRegressor`
- [ ] Vẽ G1
- [ ] Nhiệm vụ biến động (đổi target, cùng pipeline)

### Vòng 2

- [ ] Viết vòng lặp B2 (retrain quý, cửa sổ 504)
- [ ] Chạy M1b và M2 (`restart_stream=False`)
- [ ] Mở rộng lên 18 feature
- [ ] Thêm `FIMTDD` và `AdaptiveRandomForestRegressor`
- [ ] Cài Diebold–Mariano + block bootstrap
- [ ] Bảng 1, 2, 5 · đồ thị G2, G3
- [ ] Đồ thị lão hoá B2

### Vòng 3

- [ ] Drift detector hai tầng: KSWIN trên feature + ADWIN/Page-Hinkley trên $\lvert e\rvert$
- [ ] Bảng 3 (phản hồi drift), bảng 4 (theo chế độ)
- [ ] Pool model theo chế độ + ma trận chế độ 8×8 + forgetting measure
- [ ] Thêm $h = 5$, $h = 20$
- [ ] MLP 8 nơ-ron vào pool

### Tham số drift detector

| | Giá trị |
|---|---|
| Đường sai số chính | $\alpha = 0{,}995$ (cửa sổ hiệu dụng 200 phiên) |
| Drift detector theo tỉ số | $\alpha_1 = 0{,}997$ (333 phiên), $\alpha_2 = 0{,}98$ (50 phiên) |
| ADWIN | tăng $\delta$ (nhạy hơn) |

> ⚠️ **Không copy $\alpha = 0{,}9994$ từ bài Gama 2013** — bài đó thí nghiệm trên dòng hàng trăm nghìn mẫu. Với 4.481 phiên, chân trời nhớ của $\alpha = 0{,}999$ là 4.603 phiên = **103% đoạn đánh giá** → vô dụng.

---

## 10. CapyMOA — có sẵn gì, tự viết gì

### Có sẵn

| Module | Dùng gì |
|---|---|
| `capymoa.regressor` | **`NoChange`** (= B1) · `PassiveAggressiveRegressor` · `SGDRegressor` · `FIMTDD` · `AdaptiveRandomForestRegressor` · `TargetMean` · `FadingTargetMean` · `SOKNL` · `KNNRegressor` |
| `capymoa.evaluation` | **`prequential_evaluation_multiple_learners`** (5 cấu hình, một lượt) · `prequential_evaluation` (có `restart_stream=False` cho M2) · `RegressionEvaluator` · `RegressionWindowedEvaluator` |
| `capymoa.stream` | `NumpyStream` (tiện nhất nếu dùng pandas) · `CSVStream` · `ARFFStream` · `Schema` · **`preprocessing`** (transformer online) |
| `capymoa.ocl` | `ocl_train_eval_loop` + ma trận hiệu năng |
| `capymoa.base` | `SKRegressor` (bọc model sklearn có `partial_fit`) |

> `capymoa.datasets` chỉ là dữ liệu mẫu benchmark — **không ràng buộc** dữ liệu của bạn.

### Tự viết

RelMAE · KTC block bootstrap · $\tilde L_t$ phai dần · $Q_t^\alpha$ · Diebold–Mariano · RelMAE theo chế độ · thời gian phục hồi · độ sụt tối đa · đếm lần chạm mẫu · tuổi model · **toàn bộ vòng lặp B2** · **hàng đợi trễ $h$** (vòng lặp mặc định giả định nhãn có ngay)

---

## 11. Tài liệu tham khảo

1. **Gama, Sebastião, Rodrigues (2013)** — *On evaluating stream learning algorithms*, Machine Learning 90(3):317–346. → PDF có trong `Tài liệu tham khảo/`. Nguồn cho: prequential, cửa sổ trượt, fading factor, thống kê $Q$, drift detector dựa trên tỉ số hai ước lượng
2. **Dawid (1984)** — *Statistical theory: the prequential approach*, JRSS A 147(2):278 → nguồn gốc khái niệm prequential
3. **Hyndman & Koehler (2006)** — *Another look at measures of forecast accuracy*, IJF 22(4) → nguồn gốc MASE (và lý do ta dùng RelMAE thay thế)
4. **Žliobaitė, Bifet, Read, Pfahringer, Holmes (2015)** — *Evaluation methods and decision theory for classification of streaming data with temporal dependence*, Machine Learning 98 → lý do **bắt buộc** so với no-change baseline khi dữ liệu có tự tương quan
5. **Grzenda, Gomes, Bifet (2020)** — *Delayed labelling evaluation for data streams*, DMKD 34 → phương pháp đánh giá khi nhãn đến trễ
6. **Ikonomovska, Gama, Džeroski (2011)** — *Learning model trees from evolving data streams*, DMKD 23(1) → FIMT-DD
7. **Gomes, Barddal, Ferreira, Bifet (2018)** — *Adaptive random forests for data stream regression*, ESANN 2018 → ARF-Reg
8. **Gama và cộng sự (2014)** — *A survey on concept drift adaptation*, ACM CSUR 46(4) → taxonomy drift, delayed labels
9. **Bifet và cộng sự (2017)** — *Classifier Concept Drift Detection and the Illusion of Progress* → cảnh báo khi báo cáo số liệu drift detector
10. **CapyMOA** — arXiv:2502.07432 · tài liệu tại capymoa.org

---

## 12. Bảng tra thuật ngữ

| Thuật ngữ | Nghĩa |
|---|---|
| Log-return | Mức thay đổi giá tính bằng logarit tỉ số hai giá liền nhau |
| Feature | Các con số đưa vào model; với chuỗi thời gian phải tự tạo từ quá khứ |
| Target / nhãn | Thứ cần dự đoán |
| Horizon ($h$) | Dự báo trước bao nhiêu bước |
| Prequential evaluation | Đi một lượt theo thời gian, mỗi mẫu dự đoán trước rồi học sau |
| Single pass | Mỗi mẫu chỉ được **đọc từ dòng** một lần (không cấm dùng lại thứ đã lưu trong replay buffer) |
| Baseline / persistence | Model tầm thường để so sánh; ở đây là "giá mai = giá nay" |
| **RelMAE** | MAE model ÷ MAE baseline, cả hai trên cùng đoạn đánh giá; < 1 là thắng |
| Fading factor ($\alpha$) | Hệ số phai dần; cửa sổ hiệu dụng $= 1/(1-\alpha)$, chân trời nhớ $= \ln\varepsilon / \ln\alpha$ |
| Realized volatility | Độ lệch chuẩn của return trong một cửa sổ |
| Momentum | Tổng return trong một cửa sổ |
| Volatility clustering | Ngày động mạnh đi liền nhau thành cụm |
| Drift | Quan hệ feature → target thay đổi theo thời gian |
| Covariate shift | Phân phối **feature** đổi, quan hệ feature → target vẫn đúng |
| Concept drift | Quan hệ feature → target **đổi thật** |
| Grace period | Số mẫu tối thiểu cây phải xem trước khi xét chẻ lần nữa |
| Replay buffer | Bộ nhớ có giới hạn giữ lại một số mẫu đã qua để học lại; dùng **reservoir sampling**, không dùng FIFO nếu muốn chống quên |
| Regret | Tổng loss của mình − tổng loss của bộ tham số tĩnh tốt nhất; thang đo lý thuyết chuẩn của online learning |
| Rò rỉ (leakage) | Thông tin tương lai lọt vào quá trình huấn luyện |
| Forward fill | Điền ô trống bằng giá trị gần nhất **trước** đó (an toàn) |

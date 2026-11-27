# Lý thuyết nền tảng — module-3: offline, online và online + continual learning cho lợi suất vàng ngày

> Tài liệu gom toàn bộ lý thuyết đứng sau thử nghiệm của module-3 (`final/`): bài toán, dữ liệu, model, học online và
> trí nhớ mờ dần, concept drift, bộ phát hiện drift, continual learning, thước đo, kiểm định và thiết kế thí nghiệm.
> Mỗi mục có phần **Trong dự án** nói rõ đã cài đặt thế nào, tham số bao nhiêu.
>
> Tài liệu liên quan: yêu cầu thử nghiệm `experiment_protocol.md`; nhật ký `experiment_log.md`; kết quả
> `results/metrics_all_pipelines.md`. Đường dẫn tính từ `module-3/final/`.
>
> **Ký hiệu.** Phiên = một ngày giao dịch của vàng; $t$ = chỉ số phiên; $x_t$ = vector 21 feature; $y_t$ = lợi suất cần
> dự báo; $\hat y_t$ = dự báo; $e_t = y_t - \hat y_t$ = sai số; $T$ = số phiên được chấm điểm.

## Mục lục

1. [Bài toán](#1-bài-toán)
2. [Dữ liệu và feature](#2-dữ-liệu-và-feature)
3. [Ba cách học: offline, online, online + continual](#3-ba-cách-học-offline-online-online--continual)
4. [Đánh giá tuần tự và chống rò rỉ](#4-đánh-giá-tuần-tự-và-chống-rò-rỉ)
5. [Bốn model](#5-bốn-model)
6. [Học online và trí nhớ mờ dần](#6-học-online-và-trí-nhớ-mờ-dần)
7. [Concept drift](#7-concept-drift)
8. [Bộ phát hiện drift](#8-bộ-phát-hiện-drift)
9. [Giới hạn phát hiện drift khi tín hiệu yếu](#9-giới-hạn-phát-hiện-drift-khi-tín-hiệu-yếu)
10. [Continual learning](#10-continual-learning)
11. [Thước đo](#11-thước-đo)
12. [Kiểm định thống kê](#12-kiểm-định-thống-kê)
13. [Thiết kế thí nghiệm](#13-thiết-kế-thí-nghiệm)
14. [Kết quả chính](#14-kết-quả-chính)
15. [Thuật ngữ](#15-thuật-ngữ)
16. [Tài liệu tham khảo](#16-tài-liệu-tham-khảo)

---

## 1. Bài toán

### 1.1 Cần dự báo gì

- $y_t = \ln(P_{t+1} / P_t)$: lợi suất log của giá vàng (hợp đồng tương lai GC=F) từ phiên $t$ sang phiên $t+1$, cột
  `target_return`. Kỳ hạn $h = 1$ phiên (quyết định D10).
- Cuối phiên $t$, model dùng thông tin đến $t$ để dự báo $y_t$. Nhãn $y_t$ chỉ biết ở cuối phiên $t+1$, tức **trễ nhãn
  1 phiên**.

### 1.2 Vì sao dự báo lợi suất mà không dự báo giá

- **Giá không dừng** (non-stationary): mức giá trôi theo xu hướng, nên quy luật học ở mức giá cũ không dùng lại được ở
  mức giá mới. Lợi suất dao động quanh 0 với phân phối ổn định hơn nhiều.
- **Dự báo giá dễ tạo ảo giác.** "Giá ngày mai ≈ giá hôm nay" đã cho R² trên 0,99. Trong dự án, quy dự báo lợi suất về
  giá thì mọi model, kể cả dự báo ngây thơ, đều đạt MAPE ≈ 0,78% và R² ≈ 0,999: con số đẹp nhưng không nói gì về khả
  năng dự báo.

### 1.3 Tín hiệu yếu

- Theo **giả thuyết thị trường hiệu quả** (Fama 1970), thông tin công khai đã nằm sẵn trong giá, nên lợi suất ngày gần
  như không dự báo được. Thực nghiệm cho thấy R² ngoài mẫu của lợi suất thường không quá vài phần trăm, và trung bình
  lịch sử rất khó thắng (Welch & Goyal 2008; Campbell & Thompson 2008).
- Lợi suất vàng ngày có trung bình khoảng 0,04%/phiên, độ lệch chuẩn khoảng 1,16%: tín hiệu nhỏ hơn nhiễu khoảng 30 lần.
- Hệ quả cho thiết kế:
  1. luôn phải so với **mốc ngây thơ** (dự báo 0 và trung bình lịch sử);
  2. khác biệt giữa các cách học sẽ rất nhỏ, cần kiểm định cẩn thận;
  3. model phức tạp dễ học nhiễu.

### 1.4 Chuẩn hoá nhãn theo độ biến động

- Độ biến động của vàng thay đổi theo thời gian và đi theo **cụm** (volatility clustering): ngày biến động mạnh thường
  nối tiếp nhau (Engle 1982; Bollerslev 1986).
- Model học nhãn đã chia $\tilde y_t = y_t / \sigma^{20}_t$, với $\sigma^{20}_t$ là độ lệch chuẩn của 20 lợi suất ngày
  gần nhất tính đến phiên $t$ (feature `vol_20`, chỉ dùng quá khứ). Dự báo đổi về thang gốc:
  $\hat y_t = \hat{\tilde y}_t \cdot \sigma^{20}_t$.
- Lợi ích: nhãn có thang ổn định qua các thời kỳ, và vài ngày bão không chiếm hết các bước học.

---

## 2. Dữ liệu và feature

### 2.1 Nguồn và căn lịch

- 14 chuỗi miễn phí: vàng GC=F, bạc SI=F, DXY, lãi suất thực DFII10, lãi suất 2 năm DGS2, lãi suất qua đêm EFFR,
  lạm phát kỳ vọng T10YIE, dầu CL=F, S&P 500, chỉ số rủi ro địa chính trị GPR ngày (tổng, đe doạ, hành động; Caldara &
  Iacoviello 2022), lượng vàng quỹ GLD, vị thế đầu cơ CFTC.
- Mọi chuỗi căn theo lịch phiên vàng. Mỗi chuỗi có **độ trễ công bố** riêng: chuỗi nào chốt hoặc công bố sau giờ đóng
  cửa vàng thì ở phiên $t$ chỉ dùng giá trị của ngày $t-1$. Không nội suy.

### 2.2 21 feature, 10 concept

Feature đều ở dạng lợi suất hoặc chênh lệch (dừng). Mỗi feature thuộc một **concept** (nhóm ý nghĩa kinh tế) định nghĩa
trong `config/concepts.yaml`, dùng cho phần giải thích (XAI):

| Concept | Feature |
|---|---|
| Market Momentum (đà của chính giá vàng) | `ret_1`, `mom_2`, `mom_5`, `vol_20` |
| Precious Metals (kim loại quý) | `silver_ret_5`, `gold_silver_ratio_chg_5` |
| Real Yield Pressure (lãi suất thực) | `real_yield_diff_1`, `real_yield_diff_5` |
| Monetary Policy (kỳ vọng chính sách Fed) | `y2_diff_5`, `fed_expect_spread`, `fed_expect_spread_diff_5` |
| USD Strength (sức mạnh USD) | `dxy_ret_1`, `dxy_ret_5` |
| Inflation Pressure (lạm phát kỳ vọng) | `breakeven_diff_5`, `oil_ret_5` |
| Risk Sentiment (khẩu vị rủi ro) | `sp500_ret_5` |
| Geopolitical Risk (địa chính trị) | `gpr_ratio_30`, `gpr_threat_minus_act` |
| Investment Demand (cầu đầu tư) | `gld_flow_5` |
| Speculative Positioning (vị thế đầu cơ) | `cftc_net`, `cftc_net_chg_4w` |

Các quan hệ kinh tế đứng sau những concept này đã được bàn nhiều trong văn liệu về vàng: xem tổng quan của O'Connor et
al. (2015); vàng là nơi trú ẩn khi thị trường cổ phiếu giảm mạnh (Baur & Lucey 2010); vàng, lạm phát và lãi suất thực
(Erb & Harvey 2013).

### 2.3 Chuẩn hoá feature đóng băng

- z-score: $z = (x - \bar x)/s$, với $\bar x, s$ tính **chỉ trên đoạn trước test**, rồi kẹp trong $[-3, 3]$ (D4).
- Bộ chuẩn hoá không cập nhật trong đoạn test, vì hai lý do: không để thông tin tương lai lọt vào, và giữ cùng một đầu
  vào cho cả ba pipeline.

**Trong dự án:** snapshot dữ liệu chốt đến phiên 06/11/2026 (có kiểm tra SHA-256), dữ liệu từ 18/02/2003; bộ 21 feature
đã chốt (quy tắc L10).

---

## 3. Ba cách học: offline, online, online + continual

| | P1 — Offline | P2 — Online | P3 — Online + continual |
|---|---|---|---|
| Cách học | Học một lần trên đoạn pretrain, rồi đóng băng | Từ cùng điểm xuất phát, học thêm mỗi phiên | Như P2, thêm replay và phản ứng khi drift |
| Điểm mạnh | Ổn định, không bị nhiễu mới kéo lệch | Theo kịp thay đổi của thị trường | Kỳ vọng: theo kịp cái mới mà không quên cái cũ |
| Điểm yếu | Lỗi thời khi quan hệ thay đổi | Quên cái cũ; học cả nhiễu | Phức tạp; ôn cái cũ có thể kéo model về quá khứ |

Ba yêu cầu để so sánh công bằng:

1. **Cùng model**: mỗi model dùng một thuật toán duy nhất từ pretrain đến online (không pretrain bằng thuật toán theo
   lô rồi online bằng thuật toán khác).
2. **Cùng siêu tham số** cho cả ba pipeline.
3. **Cùng tập test**: ba pipeline dự báo đúng các phiên như nhau.

Ở thiết kế chính A, cả ba pipeline xuất phát từ **cùng một ảnh chụp** model sau pretrain 2003–2008.

**Biến thể đối chiếu** (làm sau khi đã có kết quả, `experiment/variants.py`):

- **P3 không replay** (k = 0): giữ bộ phát hiện drift và phản ứng khi drift, bỏ ôn mẫu cũ.
- **P3-D8**: drift được báo đúng 7 lần đổi chế độ D8 (biết trước), thay cho bộ phát hiện.

**Offline train lại định kỳ** (D12, phân tích phụ): P1 được train lại từ đầu mỗi 63 phiên trên cửa sổ mở rộng, để kiểm
tra rằng P1 không thua chỉ vì là bản offline yếu nhất.

---

## 4. Đánh giá tuần tự và chống rò rỉ

### 4.1 Đánh giá prequential (test-then-train)

Mỗi phiên $t$ của đoạn online, theo đúng thứ tự:

1. nhãn của phiên $t-1$ vừa biết → P2 và P3 học phiên $t-1$;
2. cả ba pipeline dự báo phiên $t$;
3. sai số được ghi khi nhãn đến.

Dự báo luôn đi trước, học đi sau (Dawid 1984; Gama et al. 2013). Mỗi dự báo vì vậy là dự báo ngoài mẫu thật. Nhãn đến
trễ 1 phiên, nên đây là đánh giá với nhãn trễ (delayed labelling; Grzenda et al. 2020).

### 4.2 Vì sao không dùng k-fold ngẫu nhiên

Chuỗi thời gian có phụ thuộc theo thời gian, trái với giả định của cross-validation thông thường. Vì vậy cách đánh giá
chuẩn trong dự báo là giữ phần cuối chuỗi làm đoạn test (Tashman 2000). Văn liệu có hai ngoại lệ: với chuỗi dừng,
Bergmeir & Benítez (2012) không thấy hậu quả thực tế rõ rệt và đề xuất chia fold theo khối liền nhau; với model tự hồi
quy thuần có sai số không tự tương quan, k-fold thường vẫn hợp lệ (Bergmeir et al. 2018). Bài toán ở đây không thuộc
hai trường hợp đó: quan hệ có thể đổi theo thời gian (mục 7) và học online phải đi đúng thứ tự thời gian, nên xáo trộn
rồi chia fold nghĩa là dùng tương lai để dự báo quá khứ, tức rò rỉ. Mọi phép tách trong dự án đều theo thời gian (kiểu
`TimeSeriesSplit`): tune học 2003–2006, thi thử 2007–2008.

### 4.3 Các chốt chặn rò rỉ

| Chốt chặn | Ngăn điều gì |
|---|---|
| Chuẩn hoá đóng băng trên đoạn trước test | Thống kê của tương lai lọt vào đầu vào |
| Độ trễ công bố từng chuỗi | Dùng số liệu chưa công bố ở thời điểm dự báo |
| Trễ nhãn 1 phiên | Học nhãn chưa biết |
| Phiên đề thi D5 không ai học | Đề thi đo quên bị lẫn vào dữ liệu học (kể cả bộ nhớ replay, bộ phát hiện drift) |
| Chấm lại sau khi bỏ phiên roll GC=F | Nhãn bị nhiễm khi hợp đồng tương lai chuyển kỳ hạn (~3 phiên đầu các tháng 2, 4, 6, 8, 10, 12) |
| Test tự động | Đổi nhãn tương lai không đổi dự báo quá khứ; đổi nhãn phiên đề thi không đổi dự báo nào |

---

## 5. Bốn model

### 5.1 M-SGD: hồi quy tuyến tính, loss Huber, học bằng SGD

- **Model:** $\hat{\tilde y} = w^\top z + b$, với $z$ là 21 feature đã chuẩn hoá. Tổng cộng 22 tham số (21 hệ số và
  1 hệ số chặn).
- **Loss Huber** với ngưỡng $\delta$ (Huber 1964):

  $$\ell_\delta(r) = \begin{cases} \tfrac12 r^2 & |r| \le \delta \\ \delta\,(|r| - \tfrac12\delta) & |r| > \delta \end{cases}$$

  Sai số nhỏ được phạt như MSE, sai số lớn chỉ phạt tuyến tính như MAE. Nhờ vậy vài ngày cực đoan không kéo lệch model,
  điều quan trọng với lợi suất có đuôi dày.
- **Một bước SGD** (gốc từ phương pháp xấp xỉ ngẫu nhiên của Robbins & Monro 1951) với bước học hằng $\eta$ và phạt
  L2 hệ số $\alpha$:

  $$w \leftarrow w + \eta\,\big(\psi(r)\,z - \alpha w\big), \qquad \psi(r) = \operatorname{clip}(r, -\delta, \delta)$$

- **Polyak averaging** (mục 6.3): dự báo dùng trọng số trung bình $\bar w$ thay vì $w$.

**Trong dự án:** $\delta = 1{,}35$; $\alpha = 10^{-4}$; $\eta = 10^{-4}$; pretrain 5 vòng qua 2003–2008 đúng thứ tự thời
gian (không xáo trộn); online 1 bước mỗi phiên; Polyak 0,95. Cài bằng `sklearn.linear_model.SGDRegressor` của
scikit-learn (Pedregosa et al. 2011).

### 5.2 M-PA: Passive-Aggressive (PA-I)

- **Loss ε-insensitive:** $\ell_\varepsilon(r) = \max(0, |r| - \varepsilon)$. Sai số trong vùng $\pm\varepsilon$ coi như
  bằng 0.
- **Cập nhật** (Crammer et al. 2006):
  - sai số nằm trong vùng $\pm\varepsilon$ → **bị động** (passive), không đổi gì;
  - nếu không → **chủ động** (aggressive): bước vừa đủ để sửa sai, nhưng không vượt trần $C$:

  $$\tau = \min\!\Big(C,\ \frac{\ell_\varepsilon(r)}{\|z\|^2}\Big), \qquad w \leftarrow w + \tau\,\operatorname{sign}(r)\,z$$

**Trong dự án:** $\varepsilon = 1{,}0$; $C = 0{,}001$; pretrain 5 vòng; Polyak 0,95. Cài bằng `SGDRegressor` với
`loss="epsilon_insensitive"`, `learning_rate="pa1"`, `penalty=None`; tham số `eta0` chính là trần $C$ (đã kiểm: bước
cập nhật của sklearn trùng công thức trên với $C$ = `eta0`).

### 5.3 Cây Hoeffding: nền của hai model cây

- Cây quyết định thường cần toàn bộ dữ liệu để chọn chỗ tách. Cây Hoeffding (VFDT; Domingos & Hulten 2000) học **từng
  mẫu một**: mỗi lá gom thống kê, đủ mẫu thì mới quyết định tách.
- **Cận Hoeffding** (Hoeffding 1963): với $n$ quan sát độc lập của một biến có miền giá trị rộng $R$, xác suất ít nhất
  $1-\delta$ trung bình thật nằm trong khoảng $\pm\epsilon$ quanh trung bình mẫu, với

  $$\epsilon = \sqrt{\frac{R^2 \ln(1/\delta)}{2n}}$$

  Lá được tách khi điểm tách tốt nhất hơn điểm tốt nhì một khoảng lớn hơn $\epsilon$: lúc đó, với xác suất cao, lựa
  chọn trên mẫu cũng là lựa chọn đúng trên toàn bộ dữ liệu.
- **FIMT-DD** (Ikonomovska et al. 2011): cây Hoeffding cho hồi quy, chọn chỗ tách theo mức giảm phương sai của nhãn.
- **Grace period:** chỉ xét tách sau mỗi $n_{\min}$ mẫu mới ở lá, cho đỡ tốn tính toán.

**Trong dự án:** hai model cây cài bằng CapyMOA (Gomes et al. 2025), thư viện Python dùng lại MOA viết bằng Java (Bifet
et al. 2010). Grace period 200 mẫu, độ tin cậy tách $\delta = 0{,}01$. Cơ chế phát hiện drift có sẵn trong cây
(Page-Hinkley của FIMT-DD) bị **tắt** (ngưỡng $10^9$), để mọi phản ứng với drift chỉ đến từ lớp P3 dùng chung cho cả 4
model. Lá dự báo bằng trung bình nhãn của các mẫu rơi vào lá.

### 5.4 M-ARF: Adaptive Random Forest cho hồi quy

- Rừng gồm nhiều cây Hoeffding, mỗi cây khác nhau nhờ hai nguồn ngẫu nhiên:
  - **Online bagging** (Oza & Russell 2001): mỗi mẫu được học $k \sim \text{Poisson}(\lambda)$ lần ở mỗi cây, mô phỏng
    việc lấy mẫu có hoàn lại của bagging thường;
  - **Không gian con ngẫu nhiên:** mỗi lần tách chỉ xét một phần feature.
- Dự báo là trung bình dự báo của các cây (Gomes et al. 2017, 2018). ARF gốc còn có ADWIN cho từng cây và cây nền thay
  thế khi drift.

**Trong dự án:** 30 cây, $\lambda = 6$, mỗi lần tách xét 60% feature. ADWIN từng cây và cây nền bị **tắt**.

### 5.5 M-SGBR: Streaming Gradient Boosted Regression

- **Boosting:** ghép tuần tự nhiều learner yếu; learner thứ $k$ học **phần sai còn lại** (gradient âm của loss, với loss
  bình phương chính là phần dư) của tổng các learner trước. Dự báo = tổng các learner nhân với tốc độ học.
- Bản streaming (Gunasekara et al. 2024) cập nhật mọi learner theo từng mẫu.

**Trong dự án:** 10 vòng boosting, tốc độ học 1,0; mỗi learner là OzaBag gồm 10 cây FIMT-DD và dùng ngẫu nhiên 75%
feature.

### 5.6 Vì sao chọn 4 model này

- Hai model tuyến tính (đơn giản, ít tham số) và hai model cây (phi tuyến, nhiều tham số): phủ hai đầu của độ phức tạp.
- Cả 4 đều học được **từng mẫu** bằng cùng một thuật toán từ pretrain đến online, điều kiện bắt buộc của yêu cầu 3.1.
- Model nào cũng có thể chụp lại (clone) giữa chừng, nên ba pipeline xuất phát từ cùng một ảnh chụp được.

---

## 6. Học online và trí nhớ mờ dần

### 6.1 SGD bước hằng quên theo hàm mũ

Xét loss gần bình phương, quanh nghiệm $w^\ast$, ma trận độ cong $H$ (với feature z-score, $H \approx$ ma trận tương
quan của feature). Một bước SGD cho:

$$w_t - w^\ast \approx (I - \eta H)\,(w_{t-1} - w^\ast) + \text{nhiễu}$$

Vậy ảnh hưởng của mẫu học ở phiên $s$ lên trọng số ở phiên $t$ co lại theo $(I - \eta H)^{t-s}$: **trí nhớ mờ dần theo
hàm mũ**. Theo một hướng có độ cong $\lambda$, "thời gian nhớ" cỡ

$$\tau \approx \frac{1}{\eta\,\lambda} \ \text{phiên}$$

- $\eta$ lớn → nhớ ngắn, theo kịp thay đổi nhanh, nhưng trọng số rung theo nhiễu.
- $\eta$ nhỏ → nhớ dài, ổn định, nhưng chậm thích nghi.

**Trong dự án:** M-SGD có $\eta = 10^{-4}$ và feature z-score ($\lambda$ cỡ 1), nên thời gian nhớ cỡ hàng nghìn đến hàng
chục nghìn phiên, dài hơn cả đoạn test (4.487 phiên). Hệ quả: P2 của M-SGD gần như giữ nguyên trọng số pretrain, nên
P1 ≈ P2. M-PA bước to hơn nhiều (trần $C = 0{,}001$ nhân $\|z\|^2 \approx 21$), nên thích nghi nhanh hơn rõ.

### 6.2 Đánh đổi khi bám theo một quan hệ thay đổi

Lý thuyết lọc thích nghi (LMS; Widrow & Hoff 1960; Benveniste et al. 1990) tách sai số khi bám theo một quan hệ đang
trôi thành hai phần:

$$\text{sai số thêm} \approx \underbrace{c_1\,\eta\,\sigma^2}_{\text{rung theo nhiễu}} \;+\; \underbrace{c_2\,\frac{v^2}{\eta}}_{\text{chậm theo kịp}}$$

với $\sigma^2$ là phương sai nhiễu, $v$ là tốc độ quan hệ thay đổi. Bước học tốt nhất cân hai phần, và **nhỏ đi khi nhiễu
lớn so với tốc độ thay đổi**. Lợi suất ngày có nhiễu rất lớn so với tín hiệu (mục 1.3), nên bước học tối ưu rất nhỏ, và
online chỉ hơn offline một chút, đúng như kết quả: tune chọn $\eta$ nhỏ nhất trong lưới.

### 6.3 Polyak averaging

- Polyak–Ruppert averaging gốc (Ruppert 1988; Polyak & Juditsky 1992): dự báo bằng **trung bình các trọng số** đã đi qua
  thay vì trọng số cuối, nhờ đó giảm nhiễu của SGD.
- Bản dùng trong dự án là **trung bình trượt hàm mũ**, cập nhật một lần mỗi phiên:

  $$\bar w \leftarrow d\,\bar w + (1-d)\,w, \qquad d = 0{,}95$$

  Thời gian bán huỷ $\ln 0{,}5 / \ln 0{,}95 \approx 13{,}5$ phiên: trọng số dự báo là "trung bình 2–3 tuần gần nhất" của
  trọng số học, vẫn theo kịp thay đổi nhưng bớt rung.
- Khi P3 xác nhận drift, $\bar w$ được **đặt lại** bằng $w$ (bỏ quá khứ của trung bình).

### 6.4 Các dạng "mờ dần" khác

| Cơ chế | Mờ dần thế nào | Ở đâu |
|---|---|---|
| SGD bước hằng | Ảnh hưởng mẫu cũ co theo $(1-\eta\lambda)^{\text{tuổi}}$ | M-SGD, M-PA |
| Trung bình hàm mũ (Polyak) | Trọng số cũ co theo $0{,}95^{\text{tuổi}}$ | Trọng số dự báo của M-SGD, M-PA |
| Hệ số quên của RLS / EWMA | Quan sát cũ co theo $\lambda^{\text{tuổi}}$, cửa sổ hiệu dụng $\approx 1/(1-\lambda)$ | Lý thuyết tham khảo (mốc kinh tế lượng) |
| Lấy mẫu replay theo tuổi | Xác suất được ôn $\propto \max(0{,}05;\ e^{-0{,}0005\cdot\text{tuổi}})$ | P3 (mục 10.3) |
| Cây Hoeffding | **Không tự quên**: cây chỉ lớn thêm; muốn quên phải có bộ phát hiện drift cắt nhánh (đã tắt) | M-ARF, M-SGBR |

---

## 7. Concept drift

### 7.1 Định nghĩa

Concept drift là khi phân phối đồng thời $P_t(x, y)$ thay đổi theo thời gian (Widmer & Kubat 1996; Gama et al. 2014;
Lu et al. 2019).
Viết $P(x, y) = P(x)\,P(y \mid x)$ thì có ba nguồn:

| Loại | Cái gì đổi | Ví dụ với vàng | Ảnh hưởng tới dự báo |
|---|---|---|---|
| **Drift thật** (real drift) | $P(y \mid x)$: quan hệ feature → lợi suất | Tác động của lãi suất thực lên vàng yếu đi sau 2022 | Model cũ dự báo sai hướng |
| **Drift ảo** (virtual drift) | $P(x)$: phân phối đầu vào | Feature lệch phân phối, quan hệ giữ nguyên | Có thể không ảnh hưởng |
| **Drift của nhãn** | $P(y)$: trung bình hoặc độ biến động của lợi suất | Biến động tăng gấp đôi khi khủng hoảng | Sai số lớn hơn dù quan hệ không đổi |

### 7.2 Dạng thay đổi theo thời gian

- **Đột ngột** (abrupt): đổi hẳn tại một thời điểm.
- **Từ từ** (gradual/incremental): chuyển dần qua nhiều phiên.
- **Lặp lại** (recurring): chế độ cũ quay lại, đây là lúc "nhớ" có ích.

### 7.3 Đặc thù của chuỗi tài chính

- **Cụm biến động** làm phân phối của $|e_t|$ đổi liên tục ngay cả khi quan hệ không đổi. Bộ phát hiện nhìn độ lớn sai
  số vì vậy dễ nhầm biến động với drift thật (mục 8–9).
- **Chế độ thị trường:** dự án dùng 8 chế độ D8 đặt theo lịch sử, chỉ để đánh giá (chụp model, đề thi đo quên, báo cáo
  theo giai đoạn):

| Chế độ | Giai đoạn | Mô tả |
|---|---|---|
| 1 | 01/2009 – 08/2011 | Hồi phục sau khủng hoảng, tăng lên đỉnh 1.920 |
| 2 | 09/2011 – 12/2015 | Giảm dài |
| 3 | 01/2016 – 12/2018 | Đi ngang, biến động thấp |
| 4 | 01/2019 – 02/2020 | Tăng, lãi suất thực giảm |
| 5 | 03/2020 – 04/2020 | Sốc COVID |
| 6 | 05/2020 – 12/2021 | Hậu COVID, nới lỏng tiền tệ |
| 7 | 01/2022 – 12/2023 | Fed siết, lãi suất thực tăng |
| 8 | 01/2024 – nay | Đỉnh liên tiếp, ngân hàng trung ương mua |

- **Sự kiện D9** (để so với mốc drift P3 tự phát hiện): 06/09/2011 (đỉnh vàng), 12/04/2013 (vàng sập), 09/03/2020
  (COVID), 16/03/2022 (Fed bắt đầu tăng lãi suất), 01/03/2024 (vàng phá đỉnh). Trúng nếu phát hiện trong 60 phiên sau
  sự kiện.

---

## 8. Bộ phát hiện drift

### 8.1 Đánh đổi cơ bản

Mọi bộ phát hiện đều đổi giữa hai thứ:

- **báo động lạc** (false alarm): báo khi không có gì thay đổi; đo bằng $\text{ARL}_0$ = số phiên trung bình đến lần báo
  lạc đầu tiên;
- **trễ phát hiện** (detection delay): số phiên từ lúc thay đổi đến lúc báo.

Ngưỡng càng cao thì càng ít báo lạc nhưng càng trễ.

### 8.2 ADWIN

ADWIN (ADaptive WINdowing; Bifet & Gavaldà 2007) giữ một cửa sổ $W$ gồm các giá trị gần nhất. Với mỗi cách cắt
$W = W_0 W_1$ (phần cũ, phần mới), nếu trung bình hai phần chênh nhau quá ngưỡng

$$|\hat\mu_{W_0} - \hat\mu_{W_1}| \ge \epsilon_{\text{cut}}, \qquad \epsilon_{\text{cut}} \approx \sqrt{\frac{1}{2m}\ln\frac{4}{\delta'}}$$

($m$ là trung bình điều hoà của $|W_0|$ và $|W_1|$, $\delta' = \delta/|W|$), ADWIN bỏ phần cũ và báo thay đổi. Cửa sổ
tự dài ra khi dữ liệu ổn định và co lại khi có thay đổi. Cần dữ liệu bị chặn trong $[0, 1]$.

**Đặc điểm bản MOA dùng trong dự án** (vòng thẩm định 11/11/2026 đã kiểm): chỉ báo khi trung bình của dòng **tăng**, và
chỉ xét mỗi 32 phần tử, nên ngày báo bị làm tròn theo lưới 32 phiên.

### 8.3 Page-Hinkley

Page-Hinkley (Page 1954; Hinkley 1971) thuộc họ CUSUM: cộng dồn độ lệch so với trung bình, trừ một khoảng dung sai
$\delta$, và báo khi tổng cộng dồn vượt quá ngưỡng $\lambda$ so với mức thấp nhất từng đạt:

$$m_T = \sum_{t=1}^{T}\big(x_t - \bar x_t - \delta\big), \qquad \text{báo nếu } m_T - \min_{t \le T} m_t > \lambda$$

Đây là kiểm định **một phía** (phát hiện tăng). Muốn phát hiện cả giảm thì chạy thêm một bộ trên $-x_t$. Bản của MOA
không trừ mức thấp nhất mà dùng trung bình chạy làm mốc, nên lực phát hiện thấp hơn bản gốc.

### 8.4 Kiểm định Kolmogorov–Smirnov cho đầu vào

KS hai mẫu (Kolmogorov 1933; Smirnov 1948) so hai phân phối bằng khoảng cách lớn nhất giữa hai hàm phân phối tích luỹ:
$D = \sup_x |F_1(x) - F_2(x)|$. Áp cho từng feature giữa cửa sổ tham chiếu và cửa sổ gần nhất; vì kiểm 21 feature cùng
lúc nên dùng ngưỡng Bonferroni $\alpha/21$ (Dunn 1961).

### 8.5 Trong dự án: bộ phát hiện của P3

| Nhãn | Dòng theo dõi | Bộ phát hiện | Tham số |
|---|---|---|---|
| `relation` (quan hệ) | $\min(\lvert e_t\rvert / s,\ 1)$, $s$ = 3 × độ lệch chuẩn lợi suất đoạn pretrain | ADWIN **hoặc** Page-Hinkley | ADWIN $\delta = 0{,}05$; PH $\delta = 0{,}005$, $\lambda = 25$ |
| `mean` (trung bình lợi suất) | $y_t/\sigma^{20}_t$, kẹp ±5 | 2 Page-Hinkley (tăng, giảm) | $\delta = 0{,}05$, $\lambda = 40$ |
| `volatility` (biến động) | $\min(\lvert y_t\rvert / s,\ 1)$ | ADWIN | $\delta = 0{,}05$ |
| (không nhãn) | 21 feature | KS, cửa sổ 200 phiên, xét mỗi 20 phiên, cần ≥ 30% feature lệch | **chỉ cảnh báo** |

- Xác nhận drift khi bất kỳ loại nào báo, trừ 200 phiên khởi động và 50 phiên nghỉ sau lần drift trước.
- **Hiệu chuẩn ngưỡng** trên dữ liệu giả lập Student-t(4) (100 dòng, 4.487 phiên, đổi tại phiên 2.000): chọn $\lambda$
  nhỏ nhất của bộ `mean` có báo lạc ≤ 5% → $\lambda = 40$.
- **Thực tế đã thấy:** mỗi lượt báo 3–4 lần, đều là đợt biến động tăng (2011, 2020, 2025). Dòng `relation` tương quan
  0,90–0,99 với dòng `volatility`. Lý do được giải thích ở mục 9.

---

## 9. Giới hạn phát hiện drift khi tín hiệu yếu

### 9.1 Giới hạn trễ phát hiện (Lorden)

Với mọi bộ phát hiện có $\text{ARL}_0 \ge \gamma$, trễ phát hiện trong trường hợp xấu nhất không thể nhỏ hơn khoảng

$$\text{trễ} \gtrsim \frac{\ln \gamma}{\mathrm{KL}}$$

trong đó KL là phân kỳ Kullback–Leibler giữa phân phối sau và trước thay đổi, tính cho một phiên (Lorden 1971; Lai
1998). CUSUM biết trước tham số đạt giới hạn này khi $\gamma$ lớn, và là bộ tối ưu đúng theo tiêu chí của Lorden
(Moustakides 1986). KL đo **lượng thông tin mỗi phiên mang về thay đổi**.

### 9.2 Quy ra R² cho bài toán lợi suất

Với nhiễu chuẩn, gọi $\kappa = E\big[(f_1(x) - f_0(x))^2\big] / \sigma^2$ là độ lớn thay đổi của quan hệ ($f_0, f_1$ là
quan hệ trước và sau). Với quan hệ tuyến tính có $R^2 = \rho$: đảo dấu cho $\kappa = 4\rho/(1-\rho)$, xuất hiện từ 0 cho
$\kappa = \rho/(1-\rho)$, và $\mathrm{KL} = \kappa/2$. Với biến động nhân $k$ lần:
$\mathrm{KL} = \tfrac12\big(k^2 - 1 - \ln k^2\big)$.

Trễ tối thiểu, với $\gamma = 2.520$ phiên (báo lạc trung bình 1 lần mỗi 10 năm, $\ln\gamma = 7{,}83$):

| Thay đổi | KL mỗi phiên | Trễ tối thiểu |
|---|---|---|
| Quan hệ xuất hiện, R² = 0,5% | 0,0025 | 3.117 phiên (12,4 năm) |
| Quan hệ xuất hiện, R² = 1% | 0,0051 | 1.551 phiên (6,2 năm) |
| Quan hệ xuất hiện, R² = 5% | 0,0263 | 298 phiên (1,2 năm) |
| Quan hệ đảo dấu, R² = 1% | 0,0202 | 388 phiên (1,5 năm) |
| Quan hệ đảo dấu, R² = 5% | 0,1053 | 74 phiên |
| Biến động × 1,5 | 0,2195 | 36 phiên |
| Biến động × 2 | 0,8069 | 10 phiên |

Với lợi suất ngày, thay đổi quan hệ ở mức thực tế cần **hàng năm** mới phát hiện được bằng bất kỳ cách nào, còn biến động
lộ ra sau vài tuần. Tăng $\gamma$ lên 10 lần chỉ làm trễ tăng khoảng 30%.

### 9.3 Vì sao bộ nhìn độ lớn sai số suy biến thành bộ đo biến động

Bộ chỉ nhìn $|e_t|$ bỏ mất **dấu** của sai số so với feature:

- **Model đã biết quan hệ cũ** ($\hat y = f_0$): sau thay đổi, $e_t$ chỉ đổi phương sai từ $\sigma^2$ lên
  $\sigma^2(1+\kappa)$. Thông tin còn lại mỗi phiên là $\tfrac12[\kappa - \ln(1+\kappa)] \approx \kappa^2/4$, so với
  $\kappa/2$ nếu dùng đủ thông tin.
- **Model chưa học được gì** ($\hat y \approx 0$) và quan hệ đảo dấu: phân phối của $e_t$ trước và sau như nhau (khi
  $f(x)$ đối xứng), nên **không bộ nào chỉ nhìn $|e_t|$ phát hiện được**.

| Đảo dấu, R² | Trễ tối thiểu, đủ thông tin | Trễ tối thiểu, chỉ độ lớn | Chậm gấp |
|---|---|---|---|
| 1% | 388 | 19.706 | 51 lần |
| 2% | 192 | 4.955 | 26 lần |
| 5% | 74 | 804 | 11 lần |
| 10% | 35 | 204 | 6 lần |

Đối chiếu: trong giả lập của vòng thẩm định, ADWIN + Page-Hinkley của P3 có trễ 751–879 phiên ở R² = 5%, sát giới hạn
"chỉ độ lớn" 804 phiên. Nút thắt nằm ở chỗ bộ phát hiện chỉ nhìn độ lớn sai số, không ở tham số. Muốn thấy drift thật
phải dùng cả hướng, ví dụ theo dõi tích sai số đã chuẩn hoá × feature, hoặc chênh lệch sai số giữa model và mốc ngây
thơ (Giacomini & Rossi 2009; Harvey et al. 2021).

---

## 10. Continual learning

### 10.1 Thế lưỡng nan ổn định – linh hoạt

- Model học tuần tự luôn bị kẹp giữa **linh hoạt** (plasticity: học được cái mới) và **ổn định** (stability: không quên
  cái cũ).
- **Quên thảm hoạ** (catastrophic forgetting; McCloskey & Cohen 1989; French 1999): học tiếp trên dữ liệu mới làm mất
  kiến thức cũ. Nếu chế độ cũ quay lại, model phải học lại từ đầu.
- Ba họ cách chống quên (Parisi et al. 2019):
  1. **Replay / rehearsal:** giữ một ít mẫu cũ và ôn lại (Robins 1995; Rolnick et al. 2019; Chaudhry et al. 2019);
  2. **Ràng buộc trọng số:** phạt việc đổi các trọng số quan trọng với nhiệm vụ cũ (EWC; Kirkpatrick et al. 2017);
  3. **Mở rộng kiến trúc:** thêm phần model mới cho nhiệm vụ mới.

  Dự án dùng **replay**, vì nó chỉ cần thêm lời gọi `train`, áp được nguyên vẹn cho cả model tuyến tính lẫn cây.

### 10.2 Thiết kế P3

P3 = P2 + hai cơ chế:

1. **Replay luôn bật:** mỗi phiên, học mẫu mới rồi học thêm **k mẫu cũ** lấy từ bộ nhớ.
2. **Phản ứng khi drift:** khi bộ phát hiện xác nhận drift thì
   - mở một **đoạn nhớ** mới (đoạn cũ đóng lại);
   - đặt lại trung bình Polyak ($\bar w \leftarrow w$);
   - **tăng tốc học**: trong $N$ phiên tiếp theo, học mẫu mới $m$ lần thay vì 1 lần.

Thứ tự trong một phiên: kiểm tra đầu vào (KS) → cập nhật bộ phát hiện → (nếu drift: phản ứng) → học mẫu mới (1 hoặc
$m$ lần) → ôn $k$ mẫu cũ → cất mẫu mới vào đoạn nhớ hiện tại.

**Trong dự án:** $k = 2$, $m = 2$, $N = 50$ (tune trên 2003–2008, một giá trị chung cho 4 model). Mỗi phiên P3 có
khoảng 3 lần cập nhật so với 1 lần của P2 (khoảng 12.300 so với 4.039 lời gọi `train` ở thiết kế A).

### 10.3 Bộ nhớ replay

- **Chia đoạn theo drift:** đoạn 0 là dữ liệu pretrain 2003–2008; từ 2009 mở đoạn mới; mỗi lần drift lại mở thêm đoạn.
  Chỉ lấy mẫu ôn từ các **đoạn đã đóng**.
- **Reservoir sampling** (Vitter 1985, thuật toán R): mỗi đoạn giữ tối đa $Q$ mẫu. Mẫu thứ $n$ của đoạn: nếu
  $n \le Q$ thì cất luôn; nếu không, rút $j$ ngẫu nhiên trong $\{0, \dots, n-1\}$, và nếu $j < Q$ thì thay ô $j$. Nhờ vậy
  mọi mẫu đã đi qua đều có cùng xác suất $Q/n$ nằm trong bộ nhớ, với bộ nhớ cố định.
- **Lấy mẫu ôn theo tuổi:** xác suất chọn một mẫu $\propto \max\big(f,\ e^{-\text{decay}\cdot\text{tuổi}}\big)$: ưu tiên
  mẫu gần đây, nhưng mẫu cũ không bao giờ biến mất.
- Phiên đề thi D5 không bao giờ được cất vào bộ nhớ.

**Trong dự án:** $Q = 500$, decay $= 0{,}0005$ (thời gian bán huỷ $\ln 2/0{,}0005 \approx 1.386$ phiên, khoảng 5,5 năm),
sàn $f = 0{,}05$. Thực tế (thiết kế A, seed 1): 38% số mẫu được ôn là dữ liệu 2003–2008, tuổi trung vị khoảng 6,5 năm.

### 10.4 Đo quên

- Cuối mỗi chế độ $i$ (trong 8 chế độ D8), chụp model của từng pipeline.
- Ma trận $R$: $R_{i,j}$ = MAE của ảnh chụp cuối chế độ $i$ trên các **phiên đề thi** của chế độ $j$ (đề thi = mỗi phiên
  thứ 10 trong đoạn test, không pipeline nào học).
- **Quên của chế độ $j$** = $R_{\text{cuối}, j} - R_{j,j}$: model cuối cùng làm bài của chế độ $j$ kém đi bao nhiêu so với
  lúc vừa học xong chế độ đó. Dương là có quên. Trung bình các giá trị này giống chỉ số BWT (backward transfer;
  Lopez-Paz & Ranzato 2017), đổi dấu vì MAE càng thấp càng tốt.
- P1 không học thêm nên 8 ảnh chụp giống hệt nhau, quên = 0.

**Lưu ý:** vòng thẩm định cho thấy phép đo này kém nhạy (mức nhỏ nhất phân biệt được 0,5–18% MAE tuỳ model).

### 10.5 Vì sao ở đây replay làm kém đi

Replay chỉ có ích khi có **cái đáng nhớ**: một quan hệ thật từng học được và có thể quay lại. Với lợi suất ngày gần như
không dự báo được, "cái đã học" phần lớn là nhiễu của giai đoạn cũ. Ôn lại nghĩa là học lại nhiễu cũ, kéo model về quan
hệ đã lỗi thời. Thêm vào đó, cập nhật gấp 3 lần làm trọng số dao động nhiều hơn mà không thêm thông tin mới. Kết quả:
bỏ replay thì P3 về ngang P2 (mục 14).

---

## 11. Thước đo

### 11.1 Bốn thước đo

| Thước đo | Công thức | Ý nghĩa |
|---|---|---|
| **DA** (đúng chiều) | $\frac{1}{n}\sum \mathbb 1[\operatorname{sign}\hat y_t = \operatorname{sign} y_t]$ | Tỉ lệ đoán đúng tăng/giảm. Bỏ phiên $y_t = 0$; dự báo $\hat y_t = 0$ tính là sai |
| **MSE** | $\frac1T\sum e_t^2$ | Phạt nặng sai số lớn |
| **MAE** (thước đo chính, D1) | $\frac1T\sum \lvert e_t\rvert$ | Sai số trung bình, ít bị vài ngày cực đoan chi phối |
| **RMSE** | $\sqrt{\text{MSE}}$ | Cùng đơn vị với lợi suất; xếp hạng giống MSE |

Đơn vị trong bảng kết quả: DA %, MSE %², MAE %, RMSE %.

**Vì sao MAE là thước đo chính:** lợi suất có đuôi dày, nên MSE bị vài ngày cực đoan (ví dụ tháng 3/2020) chi phối;
MAE phản ánh sai số "ngày thường" tốt hơn và hợp với loss Huber, ε-insensitive của hai model tuyến tính.

### 11.2 Mốc ngây thơ

Khi dữ liệu phụ thuộc theo thời gian, mốc ngây thơ có thể rất khó thắng, nên phải so với nó mới biết model có học được
gì (Žliobaitė et al. 2015, cho bài toán phân loại trên dòng dữ liệu).

- **Dự báo 0:** $\hat y_t = 0$, tương đương bước ngẫu nhiên (random walk) cho log giá.
- **Trung bình lịch sử:** $\hat y_t$ = trung bình mọi lợi suất đã biết trước phiên dự báo (từ 18/02/2003). Đây là mốc
  chuẩn trong văn liệu dự báo lợi suất (Welch & Goyal 2008), khó thắng hơn dự báo 0 khi tài sản có xu hướng tăng.

### 11.3 Thước đo tương đối

- **R² ngoài mẫu** (Campbell & Thompson 2008): $R^2_{OOS} = 1 - \text{MSE}_{\text{model}} / \text{MSE}_{\text{mốc}}$.
  Dương nghĩa là hơn mốc.
- **Chênh lệch tương đối:** $\Delta\text{MAE}\% = 100\,(\text{MAE}_A/\text{MAE}_B - 1)$; âm nghĩa là A tốt hơn. Dùng để
  so giữa các thiết kế, vì MAE tuyệt đối của mỗi thiết kế phụ thuộc độ biến động của đoạn test.

---

## 12. Kiểm định thống kê

Mọi kiểm định đều trả lời: **chênh lệch thấy được có lớn hơn mức may rủi không?** Với lợi suất ngày, chênh lệch giữa
các cách dự báo thường chỉ vài phần nghìn, nên không thể kết luận bằng mắt.

### 12.1 Diebold–Mariano với phương sai Newey–West

- **Câu hỏi:** hai cách dự báo A và B có sai số trung bình khác nhau thật không (Diebold & Mariano 1995)?
- **Cách làm:** với mỗi phiên, tính chênh lệch loss $d_t = L(e_{A,t}) - L(e_{B,t})$ (L là $|e|$ cho MAE, $e^2$ cho MSE).
  Kiểm định $H_0: E[d_t] = 0$ bằng

  $$\text{DM} = \frac{\bar d}{\sqrt{\widehat{\operatorname{Var}}(\bar d)}} \;\sim\; N(0, 1)$$

- **Newey–West** (Newey & West 1987): sai số các ngày liền nhau đi theo cụm, không độc lập. Bỏ qua điều đó sẽ đánh giá
  thấp độ nhiễu và tự tin quá mức. Newey–West cộng thêm các tự hiệp phương sai với trọng số giảm dần:

  $$\widehat{\operatorname{Var}}(\bar d) = \frac1T\Big[\hat\gamma_0 + 2\sum_{l=1}^{L}\Big(1 - \frac{l}{L+1}\Big)\hat\gamma_l\Big], \qquad L = \Big\lfloor 4\,(T/100)^{2/9}\Big\rfloor$$

  Với $T = 4.487$ (thiết kế A), $L = 9$.
- **Đọc kết quả:** DM âm nghĩa là A tốt hơn; p hai phía.
- **Vì sao cùng chênh lệch mà p khác nhau:** sai số chuẩn của $\bar d$ tỉ lệ với $1/\sqrt{T}$. Ví dụ so SGD + P2 với trung
  bình lịch sử: B chênh −0,32% với $T = 716$, S2020 chênh −0,38% với $T = 1.469$. Sai số chuẩn ở B lớn hơn
  $\sqrt{1.469/716} \approx 1{,}43$ lần, nên cùng cỡ chênh lệch mà B có p = 0,11 còn S2020 có p = 0,01. **Đoạn test
  ngắn thì cần chênh lệch lớn hơn mới có ý nghĩa.**
- **Giới hạn:** khi hai model **lồng nhau** (ví dụ model có feature so với mốc chỉ có hằng số), DM thiên về phía model
  nhỏ; dùng Clark–West (mục 12.5).

### 12.2 Hiệu chỉnh Holm cho nhiều phép thử

- **Vấn đề:** làm 12 phép thử ở mức 5% thì dù không có khác biệt thật nào, xác suất ít nhất một phép "có ý nghĩa" là
  $1 - 0{,}95^{12} \approx 46\%$.
- **Holm** (Holm 1979) giữ xác suất có ít nhất một kết luận sai (FWER) ≤ 5%:
  1. sắp p-value tăng dần $p_{(1)} \le \dots \le p_{(m)}$;
  2. p hiệu chỉnh $\tilde p_{(i)} = \max_{j \le i} \min\big(1, (m - j + 1)\,p_{(j)}\big)$.

  Holm luôn mạnh hơn (ít bảo thủ hơn) Bonferroni ($m \cdot p$).
- **Trong dự án:** 12 so sánh mỗi thiết kế và mỗi thước đo (4 model × 3 cặp pipeline). Ví dụ SGD P3 so với P2 ở thiết kế
  A: p thô 0,019 → sau Holm 0,232, tức không còn ý nghĩa.

### 12.3 McNemar cho tỉ lệ đúng chiều

- **Câu hỏi:** hai cách dự báo có DA khác nhau thật không (McNemar 1947)?
- Chỉ những phiên **hai bên khác kết quả** mới mang thông tin: $n_{10}$ = A đúng, B sai; $n_{01}$ = A sai, B đúng. Dưới
  $H_0$, $n_{10} \sim \text{Binomial}(n_{10} + n_{01},\ 0{,}5)$; dự án dùng bản chính xác (binomial), p hai phía.

### 12.4 Pesaran–Timmermann: đoán chiều có hơn đoán bừa không

- **Vấn đề:** vàng tăng ở khoảng 52–53% số phiên, nên model "luôn đoán tăng" đã có DA khoảng 53% mà không có kỹ năng gì.
- **Pesaran–Timmermann** (1992) so tỉ lệ đúng thật $\hat p$ với tỉ lệ đúng kỳ vọng nếu dự báo **độc lập** với thực tế:
  $p^\ast = p_y p_f + (1-p_y)(1-p_f)$ ($p_y$, $p_f$ là tỉ lệ phiên tăng của thực tế và của dự báo):

  $$\text{PT} = \frac{\hat p - p^\ast}{\sqrt{\widehat{\operatorname{Var}}(\hat p) - \widehat{\operatorname{Var}}(p^\ast)}} \;\sim\; N(0,1)$$

  p một phía (chỉ quan tâm "hơn đoán bừa").
- **Trong dự án:** ví dụ SGD + P1 ở thiết kế A có DA 52,4% nhưng p ≈ 0,36: chưa hơn đoán bừa.

### 12.5 Clark–West cho model lồng nhau

- **Vấn đề:** so model có feature với mốc đơn giản lồng bên trong nó (dự báo 0, trung bình lịch sử). Kể cả khi feature có
  ích thật, model lớn phải ước lượng thêm tham số nên dự báo bị nhiễu thêm, làm DM thiên về mốc.
- **Clark–West** (2007) cộng bù phần nhiễu đó:

  $$f_t = e_{0,t}^2 - \big[e_{1,t}^2 - (\hat y_{0,t} - \hat y_{1,t})^2\big]$$

  rồi kiểm định một phía $E[f_t] > 0$ (với phương sai Newey–West). Mốc là model 0, model lớn là model 1.
- **Trong dự án:** vòng thẩm định chạy Clark–West cho 12 dãy dự báo của thiết kế A so với dự báo 0: p một phía nhỏ nhất
  0,075, tức không dãy nào có khả năng dự báo có ý nghĩa.

### 12.6 SPA của Hansen: chọn cái tốt nhất trong nhiều cái

- **Vấn đề (data snooping):** chọn ra tổ hợp tốt nhất trong 20 tổ hợp rồi mới so với mốc thì kết quả bị **thiên lệch
  lạc quan**. Dù không tổ hợp nào giỏi hơn mốc, cái tốt nhất trong 20 vẫn thường trông hơn mốc nhờ may mắn.
- **Reality Check** (White 2000) và **SPA** (Superior Predictive Ability; Hansen 2005) kiểm định
  $H_0$: không có model nào trong cả nhóm hơn mốc. Với $d_{k,t} = L(\text{mốc}) - L(\text{model } k)$:

  $$T^{\text{SPA}} = \max_{k}\ \frac{\sqrt{T}\,\bar d_k}{\hat\omega_k}$$

  p-value lấy bằng **bootstrap dừng** (stationary bootstrap; Politis & Romano 1994) trên toàn bộ ma trận $d_{k,t}$, tức là
  tính đến việc đã tìm kiếm trong cả nhóm. SPA cải tiến Reality Check bằng cách chuẩn hoá từng model và bỏ ảnh hưởng của
  các model quá kém.
- **Trong dự án:** **chưa làm.** Đây là kiểm định cần có trước khi nói "SGD + P2 hơn trung bình lịch sử" trong bài báo.

### 12.7 Các kiểm định mở rộng (chưa dùng)

| Kiểm định | Trả lời |
|---|---|
| Giacomini–White (2006) | Khả năng dự báo có điều kiện: model có hơn trong những hoàn cảnh nhất định không (kể cả khi tính cả sai số ước lượng) |
| Fluctuation test (Giacomini & Rossi 2010) | Ưu thế của model có ổn định theo thời gian không, hay chỉ ở vài giai đoạn |
| Model Confidence Set (Hansen et al. 2011) | Tập các model không phân biệt được với model tốt nhất |
| Harvey–Leybourne–Newbold (1997) | Hiệu chỉnh DM cho mẫu nhỏ |

---

## 13. Thiết kế thí nghiệm

### 13.1 Năm thiết kế đánh giá

| Thiết kế | Đoạn test | Số phiên | P1 học trên | P2, P3 | Vai trò |
|---|---|---|---|---|---|
| **A** | 02/01/2009 → 05/11/2026 | 4.487 | 2003–2008 | Học online từ 2009, chấm từ đầu | **Chính**: qua 8 chế độ, có đo quên |
| B | 02/01/2024 → 05/11/2026 | 716 | 2003–2023 | Học online từ 2009, không chấm đến hết 2023 | Kịch bản "triển khai cuối 2023" |
| S2012 | 02/01/2013 → 05/11/2026 | 3.481 | 2003–2012 | Như B, mốc chia 2012 | Độ vững |
| S2016 | 03/01/2017 → 05/11/2026 | 2.475 | 2003–2016 | Như B, mốc chia 2016 | Độ vững |
| S2020 | 04/01/2021 → 05/11/2026 | 1.469 | 2003–2020 | Như B, mốc chia 2020 | Độ vững |

- Ở các mốc chia và B, lúc bắt đầu test cả ba pipeline đều đã "biết" dữ liệu đến cùng một thời điểm; chỉ khác cách học
  (một lần hay dần dần). Thiết kế A thì P1 chỉ biết đến 2008. Hai kiểu thiết kế bổ sung cho nhau.
- MAE giữa các thiết kế **không so trực tiếp được** vì mỗi đoạn test có độ biến động khác nhau.

### 13.2 Tune siêu tham số (D3)

- Chỉ dùng 2003–2008: học 2003–2006, thi thử 2007–2008. Không bao giờ đọc dữ liệu sau 2008.
- Từng bước: bước "hình dạng" (ví dụ số vòng, độ phạt) chọn theo MAE của P1; bước "tốc độ" (bước học, Polyak) chọn theo
  MAE của P2; bước continual ($k, m, N$) chọn theo MAE của P3.
- **Tham số dùng chung:** tham số nhiều model cùng có phải lấy cùng một giá trị; chọn theo điểm nhóm = trung bình qua
  model của (MAE / MAE tốt nhất của model đó).
- **Quy tắc hoà:** chênh dưới 0,1% thì lấy giá trị đơn giản hơn (đứng trước trong lưới).

### 13.3 Seed, chạy một lần, quy tắc L10

- 5 seed (1–5) cho thiết kế A; kết quả chính dùng seed 1. SGD và PA không xáo trộn nên P1, P2 không phụ thuộc seed.
- **Đăng ký trước:** protocol chốt mọi quyết định (D1–D14) trước khi chạy đoạn test; đoạn test chỉ chạy một lần.
- **Quy tắc L10:** không quyết định thiết kế dựa trên kết quả 2009+. Mọi phân tích làm sau khi đã có kết quả đều ghi rõ là
  **bổ sung, chỉ để đối chiếu**.

---

## 14. Kết quả chính

Chi tiết: `results/metrics_all_pipelines.md` (4 thước đo × 4 model × 5 pipeline × 5 thiết kế, bảng xếp hạng gộp).

- **Mô hình tốt nhất: M-SGD.** MAE thấp nhất ở cả 5 thiết kế, chiếm 5 hạng đầu bảng xếp hạng gộp; M-SGBR chiếm 5 hạng
  cuối. Chọn model quan trọng hơn chọn pipeline nhiều.
- **Tổ hợp tốt nhất: M-SGD + P2 (online thuần)**, tốt nhất trong ba pipeline chốt trước theo trung bình 4 thước đo.
- **Online ≈ offline:** khác biệt rất nhỏ, đúng với lý thuyết ở mục 6.2 khi tín hiệu yếu.
- **Continual (replay) làm kém đi;** bỏ replay thì P3 về ngang P2; biết trước mốc chế độ (P3-D8) cũng không giúp.
- **Bộ phát hiện drift thực chất đo biến động** (mục 9).
- **Không tổ hợp nào hơn rõ rệt các mốc ngây thơ;** ở thiết kế A, trung bình lịch sử còn thấp hơn mọi tổ hợp.
- **Demo dùng M-SGD + P3**, vì đề tài là online + continual learning nên cần trình diễn đủ lớp continual; đây không phải
  tổ hợp tốt nhất.

---

## 15. Thuật ngữ

| Tiếng Việt | Tiếng Anh | Giải thích ngắn |
|---|---|---|
| Lợi suất log | log return | $\ln(P_{t+1}/P_t)$ |
| Học theo lô / offline | batch / offline learning | Học một lần trên toàn bộ dữ liệu huấn luyện |
| Học online | online learning | Cập nhật model theo từng mẫu mới |
| Học liên tục | continual learning | Học nối tiếp mà không quên cái cũ |
| Quên thảm hoạ | catastrophic forgetting | Học cái mới làm mất cái cũ |
| Ôn tập | replay / rehearsal | Học lại mẫu cũ lưu trong bộ nhớ |
| Trôi khái niệm | concept drift | Phân phối dữ liệu đổi theo thời gian |
| Cụm biến động | volatility clustering | Ngày biến động mạnh đi theo cụm |
| Đánh giá tuần tự | prequential evaluation | Dự báo trước, học sau, từng mẫu |
| Rò rỉ dữ liệu | data leakage | Thông tin tương lai lọt vào lúc dự báo |
| Báo động lạc | false alarm | Báo drift khi không có thay đổi |
| Trễ phát hiện | detection delay | Số phiên từ lúc đổi đến lúc báo |
| Dự báo ngây thơ | naive forecast | Dự báo 0, trung bình lịch sử |
| Chọn lọc dữ liệu | data snooping | Thử nhiều rồi chọn cái đẹp, làm kết quả lạc quan quá mức |
| Đăng ký trước | pre-registration | Chốt cách làm và cách đánh giá trước khi xem kết quả |

---

## 16. Tài liệu tham khảo

> Định dạng APA 7. Đã đối chiếu ngày 17/11/2026 với Crossref (DOI), OpenAlex, arXiv và trang chính thức (JMLR,
> PMLR, NeurIPS, ESANN, Cornell eCommons). Bản BibTeX cùng nội dung, mỗi mục ghi nguồn đã kiểm:
> `final/references.bib`. Còn theo trích dẫn chuẩn, chưa đối chiếu được với nguồn gốc: số trang WESCON của Widrow &
> Hoff (1960); trang cuối của Engle (1982), Dawid (1984), Newey & West (1987); tập, số, trang bản in của Lu et al.
> (2019), lấy theo arXiv; tập 24, người biên tập và nhà xuất bản của McCloskey & Cohen (1989); số 2 của Holm (1979);
> tên tạp chí của Kolmogorov (1933). Bài ESANN của Gomes et al. (2018) không ghi số trang.
>
> Bổ sung ngày 17/11/2026 cho các đoạn trước đó chưa có nguồn (17 tài liệu): Fama (1970); Caldara & Iacoviello
> (2022); O'Connor et al. (2015); Baur & Lucey (2010); Erb & Harvey (2013); Pedregosa et al. (2011); Bifet et al.
> (2010); Gomes et al. (2025); Moustakides (1986); Kolmogorov (1933); Smirnov (1948); Dunn (1961); Žliobaitė et
> al. (2015); Grzenda et al. (2020); Tashman (2000); Bergmeir & Benítez (2012); Bergmeir et al. (2018).

**Bài toán, mốc dự báo, độ biến động**
- Fama, E. F. (1970). Efficient capital markets: A review of theory and empirical work. *The Journal of Finance*,
  *25*(2), 383–417. https://doi.org/10.1111/j.1540-6261.1970.tb00518.x
- Welch, I., & Goyal, A. (2008). A comprehensive look at the empirical performance of equity premium prediction. *Review
  of Financial Studies*, *21*(4), 1455–1508. https://doi.org/10.1093/rfs/hhm014
- Campbell, J. Y., & Thompson, S. B. (2008). Predicting excess stock returns out of sample: Can anything beat the
  historical average? *Review of Financial Studies*, *21*(4), 1509–1531. https://doi.org/10.1093/rfs/hhm055
- Engle, R. F. (1982). Autoregressive conditional heteroscedasticity with estimates of the variance of United Kingdom
  inflation. *Econometrica*, *50*(4), 987–1007. https://doi.org/10.2307/1912773
- Bollerslev, T. (1986). Generalized autoregressive conditional heteroskedasticity. *Journal of Econometrics*, *31*(3),
  307–327. https://doi.org/10.1016/0304-4076(86)90063-1

**Dữ liệu và concept**
- Caldara, D., & Iacoviello, M. (2022). Measuring geopolitical risk. *American Economic Review*, *112*(4), 1194–1225.
  https://doi.org/10.1257/aer.20191823
- O'Connor, F. A., Lucey, B. M., Batten, J. A., & Baur, D. G. (2015). The financial economics of gold — A survey.
  *International Review of Financial Analysis*, *41*, 186–205. https://doi.org/10.1016/j.irfa.2015.07.005
- Baur, D. G., & Lucey, B. M. (2010). Is gold a hedge or a safe haven? An analysis of stocks, bonds and gold. *Financial
  Review*, *45*(2), 217–229. https://doi.org/10.1111/j.1540-6288.2010.00244.x
- Erb, C. B., & Harvey, C. R. (2013). The golden dilemma. *Financial Analysts Journal*, *69*(4), 10–42.
  https://doi.org/10.2469/faj.v69.n4.1

**Model và học online**
- Huber, P. J. (1964). Robust estimation of a location parameter. *The Annals of Mathematical Statistics*, *35*(1),
  73–101. https://doi.org/10.1214/aoms/1177703732
- Robbins, H., & Monro, S. (1951). A stochastic approximation method. *The Annals of Mathematical Statistics*, *22*(3),
  400–407. https://doi.org/10.1214/aoms/1177729586
- Widrow, B., & Hoff, M. E. (1960). Adaptive switching circuits. In *IRE WESCON Convention Record, Part 4* (pp. 96–104).
- Ruppert, D. (1988). *Efficient estimations from a slowly convergent Robbins-Monro process* (Technical Report No. 781).
  School of Operations Research and Industrial Engineering, Cornell University. https://hdl.handle.net/1813/8664
- Polyak, B. T., & Juditsky, A. B. (1992). Acceleration of stochastic approximation by averaging. *SIAM Journal on
  Control and Optimization*, *30*(4), 838–855. https://doi.org/10.1137/0330046
- Benveniste, A., Métivier, M., & Priouret, P. (1990). *Adaptive algorithms and stochastic approximations*. Springer.
  https://doi.org/10.1007/978-3-642-75894-2
- Crammer, K., Dekel, O., Keshet, J., Shalev-Shwartz, S., & Singer, Y. (2006). Online passive-aggressive algorithms.
  *Journal of Machine Learning Research*, *7*(19), 551–585. https://www.jmlr.org/papers/v7/crammer06a.html
- Hoeffding, W. (1963). Probability inequalities for sums of bounded random variables. *Journal of the American
  Statistical Association*, *58*(301), 13–30. https://doi.org/10.1080/01621459.1963.10500830
- Domingos, P., & Hulten, G. (2000). Mining high-speed data streams. In *Proceedings of the Sixth ACM SIGKDD
  International Conference on Knowledge Discovery and Data Mining* (pp. 71–80). ACM.
  https://doi.org/10.1145/347090.347107
- Ikonomovska, E., Gama, J., & Džeroski, S. (2011). Learning model trees from evolving data streams. *Data Mining and
  Knowledge Discovery*, *23*(1), 128–168. https://doi.org/10.1007/s10618-010-0201-y
- Oza, N. C., & Russell, S. J. (2001). Online bagging and boosting. In *Proceedings of the Eighth International Workshop
  on Artificial Intelligence and Statistics* (Proceedings of Machine Learning Research, Vol. R3, pp. 229–236). PMLR.
  https://proceedings.mlr.press/r3/oza01a.html
- Gomes, H. M., Bifet, A., Read, J., Barddal, J. P., Enembreck, F., Pfahringer, B., Holmes, G., & Abdessalem, T. (2017).
  Adaptive random forests for evolving data stream classification. *Machine Learning*, *106*(9–10), 1469–1495.
  https://doi.org/10.1007/s10994-017-5642-8
- Gomes, H. M., Barddal, J. P., Ferreira, L. E. B., & Bifet, A. (2018). Adaptive random forests for data stream
  regression. In *Proceedings of the European Symposium on Artificial Neural Networks, Computational Intelligence and
  Machine Learning (ESANN 2018)*. https://www.esann.org/sites/default/files/proceedings/legacy/es2018-183.pdf
- Gunasekara, N., Pfahringer, B., Gomes, H., & Bifet, A. (2024). Gradient boosted trees for evolving data streams.
  *Machine Learning*, *113*(5), 3325–3352. https://doi.org/10.1007/s10994-024-06517-y

**Phần mềm**
- Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B., Grisel, O., Blondel, M., Prettenhofer, P., Weiss,
  R., Dubourg, V., Vanderplas, J., Passos, A., Cournapeau, D., Brucher, M., Perrot, M., & Duchesnay, É. (2011).
  Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research*, *12*(85), 2825–2830.
  https://www.jmlr.org/papers/v12/pedregosa11a.html
- Bifet, A., Holmes, G., Kirkby, R., & Pfahringer, B. (2010). MOA: Massive online analysis. *Journal of Machine Learning
  Research*, *11*(52), 1601–1604. https://www.jmlr.org/papers/v11/bifet10a.html
- Gomes, H. M., Lee, A., Gunasekara, N., Sun, Y., Cassales, G. W., Liu, J., Heyden, M., Cerqueira, V., Bahri, M., Koh,
  Y. S., Pfahringer, B., & Bifet, A. (2025). *CapyMOA: Efficient machine learning for data streams and online continual
  learning in Python* (arXiv:2502.07432). arXiv. https://arxiv.org/abs/2502.07432

**Concept drift và phát hiện thay đổi**
- Page, E. S. (1954). Continuous inspection schemes. *Biometrika*, *41*(1/2), 100–115.
  https://doi.org/10.1093/biomet/41.1-2.100
- Hinkley, D. V. (1971). Inference about the change-point from cumulative sum tests. *Biometrika*, *58*(3), 509–523.
  https://doi.org/10.1093/biomet/58.3.509
- Lorden, G. (1971). Procedures for reacting to a change in distribution. *The Annals of Mathematical Statistics*,
  *42*(6), 1897–1908. https://doi.org/10.1214/aoms/1177693055
- Moustakides, G. V. (1986). Optimal stopping times for detecting changes in distributions. *The Annals of Statistics*,
  *14*(4), 1379–1387. https://doi.org/10.1214/aos/1176350164
- Lai, T. L. (1998). Information bounds and quick detection of parameter changes in stochastic systems. *IEEE
  Transactions on Information Theory*, *44*(7), 2917–2929. https://doi.org/10.1109/18.737522
- Widmer, G., & Kubat, M. (1996). Learning in the presence of concept drift and hidden contexts. *Machine Learning*,
  *23*(1), 69–101. https://doi.org/10.1007/BF00116900
- Bifet, A., & Gavaldà, R. (2007). Learning from time-changing data with adaptive windowing. In *Proceedings of the 2007
  SIAM International Conference on Data Mining* (pp. 443–448). Society for Industrial and Applied Mathematics.
  https://doi.org/10.1137/1.9781611972771.42
- Gama, J., Žliobaitė, I., Bifet, A., Pechenizkiy, M., & Bouchachia, A. (2014). A survey on concept drift adaptation.
  *ACM Computing Surveys*, *46*(4), 1–37. https://doi.org/10.1145/2523813
- Lu, J., Liu, A., Dong, F., Gu, F., Gama, J., & Zhang, G. (2019). Learning under concept drift: A review. *IEEE
  Transactions on Knowledge and Data Engineering*, *31*(12), 2346–2363. https://doi.org/10.1109/TKDE.2018.2876857
- Giacomini, R., & Rossi, B. (2009). Detecting and predicting forecast breakdowns. *Review of Economic Studies*,
  *76*(2), 669–705. https://doi.org/10.1111/j.1467-937X.2009.00545.x
- Harvey, D. I., Leybourne, S. J., Sollis, R., & Taylor, A. M. R. (2021). Real-time detection of regimes of
  predictability in the US equity premium. *Journal of Applied Econometrics*, *36*(1), 45–70.
  https://doi.org/10.1002/jae.2794
- Kolmogorov, A. N. (1933). Sulla determinazione empirica di una legge di distribuzione. *Giornale dell'Istituto
  Italiano degli Attuari*, *4*, 83–91.
- Smirnov, N. (1948). Table for estimating the goodness of fit of empirical distributions. *The Annals of Mathematical
  Statistics*, *19*(2), 279–281. https://doi.org/10.1214/aoms/1177730256
- Dunn, O. J. (1961). Multiple comparisons among means. *Journal of the American Statistical Association*, *56*(293),
  52–64. https://doi.org/10.1080/01621459.1961.10482090

**Continual learning**
- McCloskey, M., & Cohen, N. J. (1989). Catastrophic interference in connectionist networks: The sequential learning
  problem. In G. H. Bower (Ed.), *Psychology of learning and motivation* (Vol. 24, pp. 109–165). Academic Press.
  https://doi.org/10.1016/S0079-7421(08)60536-8
- French, R. M. (1999). Catastrophic forgetting in connectionist networks. *Trends in Cognitive Sciences*, *3*(4),
  128–135. https://doi.org/10.1016/S1364-6613(99)01294-2
- Robins, A. (1995). Catastrophic forgetting, rehearsal and pseudorehearsal. *Connection Science*, *7*(2), 123–146.
  https://doi.org/10.1080/09540099550039318
- Vitter, J. S. (1985). Random sampling with a reservoir. *ACM Transactions on Mathematical Software*, *11*(1), 37–57.
  https://doi.org/10.1145/3147.3165
- Kirkpatrick, J., Pascanu, R., Rabinowitz, N., Veness, J., Desjardins, G., Rusu, A. A., Milan, K., Quan, J., Ramalho,
  T., Grabska-Barwinska, A., Hassabis, D., Clopath, C., Kumaran, D., & Hadsell, R. (2017). Overcoming catastrophic
  forgetting in neural networks. *Proceedings of the National Academy of Sciences*, *114*(13), 3521–3526.
  https://doi.org/10.1073/pnas.1611835114
- Lopez-Paz, D., & Ranzato, M. (2017). Gradient episodic memory for continual learning. *Advances in Neural Information
  Processing Systems*, *30*.
  https://proceedings.neurips.cc/paper_files/paper/2017/file/f87522788a2be2d171666752f97ddebb-Paper.pdf
- Rolnick, D., Ahuja, A., Schwarz, J., Lillicrap, T., & Wayne, G. (2019). Experience replay for continual learning.
  *Advances in Neural Information Processing Systems*, *32*.
  https://proceedings.neurips.cc/paper_files/paper/2019/file/fa7cdfad1a5aaf8370ebeda47a1ff1c3-Paper.pdf
- Chaudhry, A., Rohrbach, M., Elhoseiny, M., Ajanthan, T., Dokania, P. K., Torr, P. H. S., & Ranzato, M. (2019). *On
  tiny episodic memories in continual learning* (arXiv:1902.10486). arXiv. https://arxiv.org/abs/1902.10486
- Parisi, G. I., Kemker, R., Part, J. L., Kanan, C., & Wermter, S. (2019). Continual lifelong learning with neural
  networks: A review. *Neural Networks*, *113*, 54–71. https://doi.org/10.1016/j.neunet.2019.01.012

**Đánh giá và kiểm định dự báo**
- Dawid, A. P. (1984). Present position and potential developments: Some personal views: Statistical theory: The
  prequential approach. *Journal of the Royal Statistical Society. Series A (General)*, *147*(2), 278–292.
  https://doi.org/10.2307/2981683
- Gama, J., Sebastião, R., & Rodrigues, P. P. (2013). On evaluating stream learning algorithms. *Machine Learning*,
  *90*(3), 317–346. https://doi.org/10.1007/s10994-012-5320-9
- Žliobaitė, I., Bifet, A., Read, J., Pfahringer, B., & Holmes, G. (2015). Evaluation methods and decision theory for
  classification of streaming data with temporal dependence. *Machine Learning*, *98*(3), 455–482.
  https://doi.org/10.1007/s10994-014-5441-4
- Grzenda, M., Gomes, H. M., & Bifet, A. (2020). Delayed labelling evaluation for data streams. *Data Mining and
  Knowledge Discovery*, *34*(5), 1237–1266. https://doi.org/10.1007/s10618-019-00654-y
- Tashman, L. J. (2000). Out-of-sample tests of forecasting accuracy: An analysis and review. *International Journal of
  Forecasting*, *16*(4), 437–450. https://doi.org/10.1016/S0169-2070(00)00065-0
- Bergmeir, C., & Benítez, J. M. (2012). On the use of cross-validation for time series predictor evaluation.
  *Information Sciences*, *191*, 192–213. https://doi.org/10.1016/j.ins.2011.12.028
- Bergmeir, C., Hyndman, R. J., & Koo, B. (2018). A note on the validity of cross-validation for evaluating
  autoregressive time series prediction. *Computational Statistics & Data Analysis*, *120*, 70–83.
  https://doi.org/10.1016/j.csda.2017.11.003
- Diebold, F. X., & Mariano, R. S. (1995). Comparing predictive accuracy. *Journal of Business & Economic Statistics*,
  *13*(3), 253–263. https://doi.org/10.1080/07350015.1995.10524599
- Newey, W. K., & West, K. D. (1987). A simple, positive semi-definite, heteroskedasticity and autocorrelation
  consistent covariance matrix. *Econometrica*, *55*(3), 703–708. https://doi.org/10.2307/1913610
- Harvey, D., Leybourne, S., & Newbold, P. (1997). Testing the equality of prediction mean squared errors.
  *International Journal of Forecasting*, *13*(2), 281–291. https://doi.org/10.1016/S0169-2070(96)00719-4
- Holm, S. (1979). A simple sequentially rejective multiple test procedure. *Scandinavian Journal of Statistics*,
  *6*(2), 65–70. https://www.jstor.org/stable/4615733
- McNemar, Q. (1947). Note on the sampling error of the difference between correlated proportions or percentages.
  *Psychometrika*, *12*(2), 153–157. https://doi.org/10.1007/BF02295996
- Pesaran, M. H., & Timmermann, A. (1992). A simple nonparametric test of predictive performance. *Journal of Business &
  Economic Statistics*, *10*(4), 461–465. https://doi.org/10.1080/07350015.1992.10509922
- Clark, T. E., & West, K. D. (2007). Approximately normal tests for equal predictive accuracy in nested models.
  *Journal of Econometrics*, *138*(1), 291–311. https://doi.org/10.1016/j.jeconom.2006.05.023
- Giacomini, R., & Rossi, B. (2010). Forecast comparisons in unstable environments. *Journal of Applied Econometrics*,
  *25*(4), 595–620. https://doi.org/10.1002/jae.1177
- White, H. (2000). A reality check for data snooping. *Econometrica*, *68*(5), 1097–1126.
  https://doi.org/10.1111/1468-0262.00152
- Hansen, P. R. (2005). A test for superior predictive ability. *Journal of Business & Economic Statistics*, *23*(4),
  365–380. https://doi.org/10.1198/073500105000000063
- Politis, D. N., & Romano, J. P. (1994). The stationary bootstrap. *Journal of the American Statistical Association*,
  *89*(428), 1303–1313. https://doi.org/10.1080/01621459.1994.10476870
- Giacomini, R., & White, H. (2006). Tests of conditional predictive ability. *Econometrica*, *74*(6), 1545–1578.
  https://doi.org/10.1111/j.1468-0262.2006.00718.x
- Hansen, P. R., Lunde, A., & Nason, J. M. (2011). The model confidence set. *Econometrica*, *79*(2), 453–497.
  https://doi.org/10.3982/ECTA5771

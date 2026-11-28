# Chương 11. Thước đo

**Tóm lược.** Chương này trình bày các thước đo dùng để chấm ba pipeline P1, P2, P3 trên lợi suất log ngày của vàng.
Mọi thước đo đều dựng từ sai số dự báo (mục 11.1). **Thước đo chính là MAE** (mục 11.2), chốt trước khi chạy đoạn test
theo quyết định D1 của protocol; kết luận "pipeline nào tốt hơn" dựa trên MAE. **Ba thước đo phụ** là MSE, RMSE và tỉ lệ
đúng chiều DA (mục 11.3–11.5); chúng được báo cáo đầy đủ để thấy kết luận có bền khi đổi cách chấm hay không. Mỗi thước
đo được trình bày theo thứ tự: vấn đề, định nghĩa và công thức, các bước tính, ví dụ tính tay trên các phiên thật của
thiết kế A, tính chất, rồi đến cách dùng trong nghiên cứu này. Chương kết thúc bằng bảng bốn thước đo của thiết kế A
(mục 11.6).

## 11.1 Sai số dự báo

### 11.1.1 Vấn đề cần giải quyết

Mỗi phiên, mỗi pipeline đưa ra một con số dự báo cho lợi suất của phiên đó sang phiên sau. Để so các pipeline, trước hết
cần một đại lượng cho biết dự báo lệch thực tế bao nhiêu và lệch về phía nào ở từng phiên. Mọi thước đo ở chương này đều
được dựng từ đại lượng đó, gọi là sai số dự báo (Hyndman & Koehler, 2006).

### 11.1.2 Định nghĩa và công thức

Sai số dự báo là hiệu giữa giá trị thật và giá trị dự báo (Hyndman & Koehler, 2006):

$$e_t = y_t - \hat y_t, \qquad \hat y_t = \hat{\tilde y}_t \cdot \sigma^{20}_t. \tag{11.1}$$

Trong đó:

- $t$ là chỉ số phiên trong đoạn test;
- $y_t = \ln(P_{t+1}/P_t)$ là lợi suất log thật từ phiên $t$ sang phiên $t+1$, cột `target_return` của snapshot
  `2026-11-06`, với $P_t$ là giá đóng cửa vàng (cột `gold_price`);
- $\hat y_t$ là dự báo trên thang gốc, đưa ra trước khi biết $y_t$;
- $\hat{\tilde y}_t$ là đầu ra của model, vốn học nhãn đã chia độ biến động $y_t/\sigma^{20}_t$;
- $\sigma^{20}_t$ là độ lệch chuẩn của 20 lợi suất gần nhất, feature `vol_20` (khoá `data.sigma_column` của
  `final/config/experiment.yaml`);
- $e_t > 0$ nghĩa là dự báo thấp hơn thực tế, $e_t < 0$ nghĩa là dự báo cao hơn thực tế.

### 11.1.3 Các bước tính

Các bước theo định nghĩa (11.1) (Hyndman & Koehler, 2006):

1. Lấy đầu ra của model $\hat{\tilde y}_t$ cho phiên $t$.
2. Nhân với $\sigma^{20}_t$ để đưa về thang gốc: $\hat y_t = \hat{\tilde y}_t \sigma^{20}_t$.
3. Khi nhãn $y_t$ có (cuối phiên $t+1$), tính $e_t = y_t - \hat y_t$.

### 11.1.4 Ví dụ tính tay

Tám phiên đầu của đoạn test thiết kế A, dãy M-SGD P2, lấy từ `final/results/A/sgd/seed1/predictions.csv` (cột `y`, `p2`),
đổi sang % (nhân 100):

**Bảng 11.1.** Sai số của M-SGD P2 ở tám phiên đầu thiết kế A (đơn vị: %).

| Phiên | $y_t$ | $\hat y_t$ (P2) | $e_t = y_t - \hat y_t$ | $\lvert e_t\rvert$ | $e_t^2$ (%²) |
|---|---|---|---|---|---|
| 02/01/2009 | −2,4886 | +0,0889 | −2,5775 | 2,5775 | 6,6434 |
| 05/01/2009 | +0,9521 | +0,1225 | +0,8295 | 0,8295 | 0,6881 |
| 06/01/2009 | −2,8481 | +0,0293 | −2,8774 | 2,8774 | 8,2796 |
| 07/01/2009 | +1,5104 | −0,1413 | +1,6517 | 1,6517 | 2,7280 |
| 08/01/2009 | +0,0468 | −0,0003 | +0,0471 | 0,0471 | 0,0022 |
| 09/01/2009 | −4,0612 | −0,0314 | −4,0298 | 4,0298 | 16,2392 |
| 12/01/2009 | −0,0244 | +0,0221 | −0,0464 | 0,0464 | 0,0022 |
| 13/01/2009 | −1,4617 | −0,0530 | −1,4087 | 1,4087 | 1,9844 |

Ví dụ phiên 02/01/2009: $e = -2{,}4886 - 0{,}0889 = -2{,}5775\%$; dự báo tăng nhẹ nhưng vàng giảm mạnh. Dự báo có độ lớn
cỡ 0,03–0,14%, nhỏ hơn lợi suất thật hàng chục lần, nên $e_t$ gần như bằng $y_t$.

### 11.1.5 Tính chất và giả định

- Sai số có dấu: cộng các $e_t$ thì sai số dương và âm triệt tiêu nhau, nên cần bỏ dấu (trị tuyệt đối hoặc bình phương)
  trước khi gộp (Hyndman & Koehler, 2006).
- Sai số phụ thuộc thang của $y_t$; thước đo dựng trực tiếp từ $e_t$ là thước đo phụ thuộc thang (scale-dependent), chỉ
  so được giữa các dãy dự báo cùng một chuỗi và cùng một đoạn (Hyndman & Koehler, 2006).
- Định nghĩa giả định $\hat y_t$ chỉ dùng thông tin đến phiên $t$. Đánh giá prequential bảo đảm điều đó: dự báo được chấm
  trước khi nhãn được dùng để học (Gama et al., 2013).

### 11.1.6 Trong nghiên cứu này

- Phép nhân lại $\sigma^{20}_t$ nằm ở `final/experiment/runner.py:run`
  (`forecasts[key][t] = model.predict(X[t]) * sigma[t]`). Mọi thước đo tính trên $\hat y_t$ này, không trên nhãn đã chia;
  protocol mục 3.4 gọi đây là "cùng nhãn và cùng thang chấm".
- Tập chấm của thiết kế A gồm mọi phiên từ 02/01/2009 đến 05/11/2026 có nhãn, $N = 4.487$ phiên, giống nhau cho ba
  pipeline. Tập chấm gồm cả 448 phiên **đề thi** D5 (cột `exam`: dự báo và chấm nhưng không ai học) và 321 phiên **roll**
  GC=F (cột `roll`: ba phiên đầu các tháng 2, 4, 6, 8, 10, 12 theo khoá `roll` của `experiment.yaml`). Bản chấm lại sau
  khi bỏ phiên roll nằm ở [Chương 14](../14-ket-qua-va-thao-luan/README.md), mục 14.4.4.

### 11.1.7 Đơn vị

Lợi suất ngày là số rất nhỏ (cỡ 0,01), nên bảng kết quả đổi sang phần trăm. Với $x$ là một lợi suất, một sai số hay
MAE trên thang gốc:

$$x_{\%} = 100\,x, \qquad \text{MSE}_{\%^2} = 10^4\,\text{MSE}, \qquad \text{RMSE}_{\%} = \sqrt{\text{MSE}_{\%^2}}. \tag{11.2}$$

MAE và RMSE có đơn vị % (cùng đơn vị với lợi suất), MSE có đơn vị %², DA là tỉ lệ phần trăm số phiên. Đổi đơn vị là
nhân với hằng số dương nên không đổi thứ hạng giữa các dãy dự báo. Khi so hai giá trị, "điểm %" là hiệu tuyệt đối, còn
"%" là hiệu tương đối (Hyndman & Koehler, 2006).

## 11.2 Thước đo chính: MAE

### 11.2.1 Vấn đề cần giải quyết

Mỗi dãy dự báo có 4.487 sai số; cần gộp chúng thành **một** con số để kết luận dãy nào tốt hơn. Nếu được phép chọn thước
đo sau khi xem kết quả, luôn có thể tìm được một thước đo ủng hộ kết luận mong muốn. Vì vậy cần chốt trước một thước đo
chính, và thước đo đó phải phù hợp với dữ liệu lợi suất vốn có vài phiên biến động cực lớn.

### 11.2.2 Định nghĩa và công thức

Sai số tuyệt đối trung bình (mean absolute error) là trung bình độ lớn của sai số (Hyndman & Koehler, 2006):

$$\text{MAE} = \frac{1}{N}\sum_{t=1}^{N} \lvert e_t \rvert. \tag{11.3}$$

Trong đó:

- $N$ là số phiên chấm của thiết kế (4.487 ở thiết kế A);
- $e_t$ là sai số theo (11.1); $\lvert e_t\rvert$ là độ lớn sai số, bỏ đi chiều lệch.

### 11.2.3 Các bước tính

Các bước theo (11.3) (Hyndman & Koehler, 2006):

1. Tính $e_t$ cho mọi phiên theo (11.1).
2. Lấy trị tuyệt đối $\lvert e_t\rvert$.
3. Cộng lại và chia cho $N$.

### 11.2.4 Ví dụ tính tay

Năm phiên đầu của Bảng 11.1 (M-SGD P2, thiết kế A), đơn vị %:

$$\sum_{t=1}^{5} \lvert e_t\rvert = 2{,}5775 + 0{,}8295 + 2{,}8774 + 1{,}6517 + 0{,}0471 = 7{,}9832, \qquad \text{MAE} = \frac{7{,}9832}{5} = 1{,}5966\%.$$

Nghĩa là trên năm phiên này, trung bình mỗi phiên dự báo lệch thực tế 1,60 điểm % lợi suất. Trên cả 4.487 phiên, MAE của
M-SGD P2 là 0,7761% (Bảng 11.5).

### 11.2.5 Tính chất và giả định

- **Đại lượng mà MAE "thưởng".** Dự báo làm cực tiểu kỳ vọng của $\lvert e_t\rvert$ là **trung vị** có điều kiện của
  $y_t$ (Gneiting, 2011; Hastie et al., 2009). MAE vì vậy chấm xem dự báo có nhắm đúng trung vị của lợi suất hay không.
- **Tuyến tính theo độ lớn sai số.** Sai số lớn gấp đôi bị tính nặng gấp đôi, nên MAE ít bị vài phiên cực đoan chi phối
  hơn các thước đo bình phương (Hyndman & Koehler, 2006; Armstrong & Collopy, 1992); xem ví dụ ở mục 11.3.4.
- **Cùng đơn vị với lợi suất,** nên đọc trực tiếp được: MAE 0,78% nghĩa là trung bình lệch 0,78 điểm % mỗi phiên.
- **Phụ thuộc thang.** MAE của hai đoạn có độ biến động khác nhau không so trực tiếp được (Hyndman & Koehler, 2006); mục
  11.6.3 cho số thật.

### 11.2.6 Vì sao MAE là thước đo chính

Quyết định D1 (protocol mục 4b, chốt 10/11/2026) chọn MAE làm thước đo chính vì ba lý do:

1. **Chốt trước để tránh chọn thước đo có lợi.** Bốn thước đo × ba cặp pipeline cho 12 cách đọc mỗi model. Sự linh hoạt
   không khai báo trong cách phân tích làm tăng mạnh tỉ lệ kết quả dương tính giả, và đăng ký trước là cách chặn nó
   (Simmons et al., 2011; Nosek et al., 2018). Protocol mục 4.1 thêm: khi MAE và MSE mâu thuẫn thì báo cáo cả hai và chỉ
   ra phiên nào gây khác biệt.
2. **Lợi suất có đuôi dày.** Đuôi dày là đặc điểm thực nghiệm phổ biến của lợi suất tài sản (Cont, 2001). Trên đoạn test
   của thiết kế A, lợi suất có trung bình 0,034%/phiên, độ lệch chuẩn 1,109%, độ lệch −0,61 và độ nhọn vượt chuẩn 7,06
   (tính lại từ cột `y` của `predictions.csv`). Với phân phối như vậy, thước đo bình phương chủ yếu đo xem dãy nào sai ít
   hơn trong vài ngày bão (mục 11.3.4).
3. **Gần với hàm mất mát của hai model tuyến tính.** M-SGD học bằng loss Huber với $\delta = 1{,}35$, tăng tuyến tính khi
   sai số vượt $\delta$ (Huber, 1964). M-PA dùng loss $\varepsilon$-insensitive, cũng tăng tuyến tính ngoài vùng bỏ qua
   (Crammer et al., 2006). Hai loss tính trên nhãn đã chia $\sigma^{20}_t$, nên đây chỉ là tương đồng về dạng. Trong cùng
   một model, ba pipeline dùng cùng loss nên không pipeline nào được lợi vì "tối ưu đúng thước đo".

**Bảng 11.2.** Vì sao chọn MAE mà không chọn thước đo khác làm thước đo chính.

| Thước đo | Ưu | Nhược trong bài toán này | Vai trò |
|---|---|---|---|
| **MAE** | Ít nhạy với ngoại lai, cùng đơn vị lợi suất, dễ đọc (Hyndman & Koehler, 2006) | Không phản ánh rủi ro của ngày bão; nhắm tới trung vị, không tới kỳ vọng (Gneiting, 2011) | **Chính (D1)** |
| MSE, RMSE | Nhắm tới kỳ vọng; là thước đo tự nhiên của nhiều kiểm định trên sai số bình phương | Bị vài phiên cực đoan chi phối (mục 11.3.4) | Phụ |
| DA | Gần với quyết định mua / bán | Không đo độ lớn; bị thiên lệch dấu chi phối (mục 11.5.5) | Phụ |

### 11.2.7 Trong nghiên cứu này

- MAE được tính bằng `final/experiment/metrics.py:point_metrics(y, forecast)`: `error = y - forecast`, rồi
  `MAE = mean(|error|)`; không có trọng số theo phiên, không cắt ngoại lai, không chuẩn hoá theo độ biến động.
- Kết luận so sánh ba pipeline trong Chương 14 dựa trên MAE và kiểm định Diebold–Mariano trên $\lvert e_t\rvert$
  ([Chương 12](../12-kiem-dinh-thong-ke/README.md)).
- Lưu ý: bảng xếp hạng gộp trong `final/results/metrics_all_pipelines.md` (bổ sung sau kết quả) lấy hạng trung bình của
  cả bốn thước đo. Theo hạng gộp đó, M-SGD + P2 đứng trên M-SGD + P1 (2,9 so với 3,2); nhưng theo riêng MAE thì M-SGD + P1
  nhỉnh hơn (2,6 so với 3,0). Theo D1, MAE là tiêu chí quyết định.

## 11.3 Thước đo phụ: MSE

### 11.3.1 Vấn đề cần giải quyết

MAE coi mọi đơn vị sai số như nhau. Với người chịu rủi ro, một ngày sai 4 điểm % có thể tệ hơn nhiều so với bốn ngày sai
1 điểm %. Cần một thước đo phạt nặng các sai số lớn để kiểm tra kết luận theo MAE có còn đúng khi ngày bão được coi trọng
hơn hay không.

### 11.3.2 Định nghĩa và công thức

Sai số bình phương trung bình (mean squared error) là trung bình bình phương của sai số (Hyndman & Koehler, 2006):

$$\text{MSE} = \frac{1}{N}\sum_{t=1}^{N} e_t^2. \tag{11.4}$$

Trong đó $N$ và $e_t$ như ở (11.3); đơn vị là %² theo (11.2).

### 11.3.3 Các bước tính

1. Tính $e_t$ cho mọi phiên theo (11.1).
2. Bình phương: $e_t^2$.
3. Cộng lại và chia cho $N$.

### 11.3.4 Ví dụ tính tay: một phiên cực đoan

Năm phiên đầu của Bảng 11.1: $\sum e_t^2 = 6{,}6434 + 0{,}6881 + 8{,}2796 + 2{,}7280 + 0{,}0022 = 18{,}3413$, nên
MSE $= 18{,}3413/5 = 3{,}6683\ \%^2$.

Thêm phiên có $\lvert e_t\rvert$ lớn nhất của cả đoạn test, 29/01/2026: $y = -11{,}4060\%$, $\hat y = +0{,}1075\%$,
$e = -11{,}5135\%$, $e^2 = 132{,}5608\ \%^2$.

**Bảng 11.3.** Ảnh hưởng của một phiên cực đoan lên MAE và MSE (số thật, M-SGD P2).

| Thước đo | 5 phiên đầu | 5 phiên đầu + 29/01/2026 | Phần của phiên 29/01/2026 trong tổng |
|---|---|---|---|
| MAE (%) | 1,5966 | $19{,}4967/6 = 3{,}2494$ | $11{,}5135/19{,}4967 = 59{,}1\%$ |
| MSE (%²) | 3,6683 | $150{,}9021/6 = 25{,}1503$ | $132{,}5608/150{,}9021 = 87{,}8\%$ |

Một phiên trong sáu phiên chiếm 88% tổng bình phương nhưng chỉ 59% tổng trị tuyệt đối. Trên cả đoạn test, 45 phiên có
$\lvert e_t\rvert$ lớn nhất (1% số phiên) chiếm 21,0% tổng $e_t^2$ nhưng chỉ 6,2% tổng $\lvert e_t\rvert$ của M-SGD P2.

### 11.3.5 Tính chất và giả định

- **Đại lượng mà MSE "thưởng".** Dự báo làm cực tiểu kỳ vọng của $e_t^2$ là **kỳ vọng** có điều kiện của $y_t$
  (Gneiting, 2011; Hastie et al., 2009).
- **Nhạy với ngoại lai.** Sai số lớn gấp đôi bị tính nặng gấp bốn, nên MSE do vài phiên cực đoan quyết định (Hyndman &
  Koehler, 2006; Armstrong & Collopy, 1992). Với lợi suất đuôi dày (Cont, 2001), khác biệt này lớn (Bảng 11.3).
- **Đơn vị %²,** không so trực tiếp với MAE được.

### 11.3.6 Trong nghiên cứu này

`point_metrics` tính `MSE = mean(error ** 2)`; bảng kết quả in MSE theo %² (nhân $10^4$). MAE và MSE có thể cho chiều ngược
nhau: với M-SGBR ở thiết kế A, P2 có MAE thấp hơn P1 0,17% nhưng MSE cao hơn 1,53%. Xếp các phiên theo
$\lvert e^2_{P2,t} - e^2_{P1,t}\rvert$ giảm dần, 45 phiên đầu đóng góp 123% phần MSE vượt của P2, còn 4.442 phiên còn lại
cộng lại nghiêng về P2: hai thước đo do hai nhóm phiên khác nhau quyết định (Armstrong & Collopy, 1992). Theo protocol mục
4.1, trường hợp này được báo cáo cả hai thước đo.

## 11.4 Thước đo phụ: RMSE

### 11.4.1 Vấn đề cần giải quyết

MSE có đơn vị %², khó đọc cạnh lợi suất. Cần một thước đo giữ tính chất "phạt nặng sai số lớn" của MSE nhưng có cùng
đơn vị với lợi suất.

### 11.4.2 Định nghĩa và công thức

Căn bậc hai của sai số bình phương trung bình (root mean squared error) (Hyndman & Koehler, 2006):

$$\text{RMSE} = \sqrt{\text{MSE}} = \sqrt{\frac{1}{N}\sum_{t=1}^{N} e_t^2}. \tag{11.5}$$

### 11.4.3 Các bước tính

1. Tính MSE theo (11.4).
2. Lấy căn bậc hai.

### 11.4.4 Ví dụ tính tay

Năm phiên đầu: RMSE $= \sqrt{3{,}6683} = 1{,}9153\%$. Thêm phiên 29/01/2026: RMSE $= \sqrt{25{,}1503} = 5{,}0150\%$. Hiệu
RMSE − MAE tăng từ $1{,}9153 - 1{,}5966 = 0{,}32$ lên $5{,}0150 - 3{,}2494 = 1{,}77$ điểm % khi thêm phiên cực đoan.

### 11.4.5 Tính chất và giả định

- **Cùng thứ hạng với MSE.** Căn bậc hai là hàm tăng, nên RMSE xếp hạng các dãy dự báo giống hệt MSE; RMSE không thêm
  thông tin xếp hạng mới, chỉ đổi đơn vị về %.
- **Luôn không nhỏ hơn MAE.** Theo bất đẳng thức giữa trung bình bậc hai và trung bình cộng,

$$\text{RMSE} \ge \text{MAE}, \tag{11.6}$$

  bằng nhau khi mọi $\lvert e_t\rvert$ bằng nhau. Khoảng cách RMSE − MAE càng lớn thì sai số càng tập trung vào vài phiên
  (Hyndman & Koehler, 2006).

### 11.4.6 Trong nghiên cứu này

`point_metrics` tính `RMSE = sqrt(mse)`, in theo %. Vì RMSE xếp hạng giống MSE, kiểm định cho RMSE dùng chung kiểm định
của MSE (protocol mục 4.1). Test `final/tests/test_experiment.py:test_metrics_conventions` kiểm `RMSE == sqrt(MSE)`.

## 11.5 Thước đo phụ: tỉ lệ đúng chiều (DA)

### 11.5.1 Vấn đề cần giải quyết

Người dùng dự báo lợi suất thường quan tâm trước hết đến chiều: ngày mai vàng tăng hay giảm. MAE, MSE, RMSE không trả lời
câu hỏi này; một dự báo có thể sai số nhỏ mà vẫn sai chiều. Tỉ lệ đúng chiều đếm số phiên dự báo đúng dấu của lợi suất,
và là đại lượng xuất phát của kiểm định Pesaran–Timmermann (Pesaran & Timmermann, 1992).

### 11.5.2 Định nghĩa và công thức

Tỉ lệ đúng chiều (directional accuracy) là tỉ lệ phiên dự báo cùng dấu với thực tế (Pesaran & Timmermann, 1992). Hệ thống
thêm hai quy ước, chốt trong protocol mục 4.1 trước khi chạy:

$$
\text{DA} = \frac{1}{\lvert U \rvert}\sum_{t \in U} \mathbb 1\big[\operatorname{sign}(\hat y_t) = \operatorname{sign}(y_t)
\ \wedge\ \hat y_t \neq 0\big], \qquad U = \{t : y_t \neq 0\}. \tag{11.7}
$$

Trong đó:

- $U$ là tập phiên có lợi suất khác 0; $\lvert U\rvert$ là số phiên dùng cho DA;
- $\operatorname{sign}(x)$ bằng $+1$, $0$ hoặc $-1$;
- $\mathbb 1[\cdot]$ bằng 1 khi điều kiện đúng, 0 khi sai;
- điều kiện $\hat y_t \neq 0$ làm dự báo bằng đúng 0 luôn bị tính là sai chiều.

### 11.5.3 Các bước tính

1. Loại các phiên $y_t = 0$ (giá không đổi, không có chiều để đoán).
2. Với mỗi phiên còn lại: đúng nếu $\hat y_t \neq 0$ và cùng dấu với $y_t$; sai trong mọi trường hợp khác.
3. DA = số phiên đúng chia số phiên còn lại.

### 11.5.4 Ví dụ tính tay

Tám phiên của Bảng 11.1 (M-SGD P2): không phiên nào có $y_t = 0$, nên $\lvert U\rvert = 8$.

**Bảng 11.4.** Đúng / sai chiều ở tám phiên đầu thiết kế A, M-SGD P2.

| Phiên | Dấu $y_t$ | Dấu $\hat y_t$ | Đúng chiều |
|---|---|---|---|
| 02/01/2009 | − | + | Không |
| 05/01/2009 | + | + | Có |
| 06/01/2009 | − | + | Không |
| 07/01/2009 | + | − | Không |
| 08/01/2009 | + | − ($-0{,}0003\%$) | Không |
| 09/01/2009 | − | − | Có |
| 12/01/2009 | − | + | Không |
| 13/01/2009 | − | − | Có |

DA của tám phiên là $3/8 = 37{,}5\%$. Phiên 08/01/2009 cho thấy DA không quan tâm độ lớn: dự báo chỉ lệch 0,047 điểm % nhưng
vẫn bị tính sai chiều.

Ví dụ về quy ước $y_t = 0$: phiên 09/06/2009 có $y_t = 0$, M-SGD P2 dự báo $+0{,}1007\%$. Phiên này bị loại khỏi DA nhưng
vẫn góp $\lvert e_t\rvert = 0{,}1007\%$ vào MAE.

### 11.5.5 Tính chất và giả định

- **Thiên lệch dấu.** DA không phân biệt kỹ năng với việc luôn đoán một chiều: nếu vàng tăng ở tỉ lệ $p_y$ số phiên, dãy
  "luôn đoán tăng" có DA đúng bằng $p_y$ mà không có thông tin gì. Kiểm định Pesaran–Timmermann so DA với mức kỳ vọng khi
  dấu dự báo độc lập với dấu thực tế để tách hai hiện tượng này (Pesaran & Timmermann, 1992).
- **Không đo độ lớn.** Đúng chiều ở một phiên tăng 0,05% được tính như đúng chiều ở một phiên tăng 5%.
- **Phụ thuộc quy ước về 0.** Phiên $y_t = 0$ và dự báo $\hat y_t = 0$ phải được quy ước trước; quy ước khác cho DA khác.

### 11.5.6 Trong nghiên cứu này

- `final/experiment/metrics.py:direction_hits` trả về `used = y != 0` và
  `hit = (sign(forecast) == sign(y)) & (forecast != 0)`; `point_metrics` lấy `DA = hit[used].mean()`.
- Thiết kế A có 18 phiên $y_t = 0$, nên $\lvert U\rvert = 4.469$. Không dãy nào trong 12 dãy (4 model × 3 pipeline) có
  dự báo đúng bằng 0, nên quy ước thứ hai không làm đổi DA của P1, P2, P3.
- 52,92% số phiên trong $U$ là phiên tăng (2.365 / 4.469): đây là mức "luôn đoán tăng" để so DA. Protocol mục 4.1 ghi
  52,7%, tính trên cả 4.487 phiên, thấp hơn mức đúng khoảng 0,2 điểm %.
- Dự báo của M-SGD P2 dương ở 91,3% số phiên, nên DA của nó (52,96%) gần như trùng mức "luôn đoán tăng".
- Test `test_metrics_conventions` gọi `point_metrics` với $y = (0{,}01;\ -0{,}02;\ 0;\ 0{,}03)$ và
  $\hat y = (0{,}02;\ 0;\ 0{,}01;\ -0{,}01)$, rồi kiểm số phiên dùng cho DA bằng 3 (phiên $y = 0$ bị loại) và DA $= 1/3$
  (phiên hai sai vì $\hat y = 0$, phiên bốn sai chiều).

## 11.6 Bốn thước đo trên thiết kế A

### 11.6.1 Bảng kết quả

Bảng dưới đây chép từ `final/results/metrics_all_pipelines.md` (thiết kế A, test 02/01/2009 → 05/11/2026, 4.487 phiên,
seed 1), chỉ giữ ba pipeline của protocol. MAE đặt ở cột đầu vì là thước đo chính. Số in đậm là tốt nhất trong ba
pipeline của cùng model (MAE, MSE, RMSE càng nhỏ càng tốt; DA càng lớn càng tốt).

**Bảng 11.5.** Bốn thước đo của P1, P2, P3, thiết kế A, seed 1. DA tính trên 4.469 phiên $y_t \neq 0$.

| Model | Pipeline | MAE (%) — chính | DA (%) | MSE (%²) | RMSE (%) |
|---|---|---|---|---|---|
| M-SGD | P1 | 0,7767 | 52,38 | 1,2336 | 1,1107 |
| | P2 | **0,7761** | **52,96** | **1,2333** | **1,1105** |
| | P3 | 0,7775 | 52,83 | 1,2360 | 1,1118 |
| M-PA | P1 | 0,7870 | 52,16 | 1,2619 | 1,1233 |
| | P2 | **0,7841** | 51,89 | **1,2562** | **1,1208** |
| | P3 | 0,7859 | **52,23** | 1,2583 | 1,1217 |
| M-ARF | P1 | **0,7816** | 51,85 | **1,2405** | **1,1138** |
| | P2 | 0,7818 | **52,56** | 1,2471 | 1,1167 |
| | P3 | 0,7842 | 51,71 | 1,2532 | 1,1195 |
| M-SGBR | P1 | 0,8261 | **51,22** | **1,3569** | **1,1649** |
| | P2 | **0,8246** | 50,15 | 1,3777 | 1,1737 |
| | P3 | 0,8287 | 50,30 | 1,3884 | 1,1783 |

### 11.6.2 Đọc bảng: thước đo chính trước, thước đo phụ sau

Các thước đo sai số khác nhau có thể xếp hạng các dãy dự báo khác nhau (Armstrong & Collopy, 1992), nên bảng được đọc theo
thước đo chính trước:

1. **MAE (chính).** P2 có MAE thấp nhất ở 3/4 model (M-SGD, M-PA, M-SGBR); ở M-ARF, P1 thấp hơn P2 0,02%. P3 có MAE cao
   hơn P2 ở cả 4 model, từ +0,17% (M-SGD) đến +0,49% (M-SGBR). Mọi chênh lệch giữa các pipeline của cùng model đều dưới
   0,5%.
2. **MSE và RMSE (phụ).** P2 tốt hơn P1 ở M-SGD, M-PA; P1 tốt hơn P2 ở M-ARF, M-SGBR. P3 có MSE cao nhất trong ba pipeline
   ở M-SGD, M-ARF, M-SGBR. Với M-SGBR, MAE và MSE cho chiều ngược nhau ở cặp P2 vs P1 (mục 11.3.6).
3. **DA (phụ).** Trong khoảng 50,15–52,96%, quanh mức "luôn đoán tăng" 52,92%. DA không cùng chiều với MAE: ở M-PA, P3
   có DA cao nhất nhưng MAE không thấp nhất.

Kết luận theo thước đo chính: P2 nhỉnh hơn P1 ở đa số model, P3 kém P2 ở mọi model, và mọi chênh lệch đều rất nhỏ.
[Chương 12](../12-kiem-dinh-thong-ke/README.md) cho biết không chênh lệch nào trong bảng có ý nghĩa thống kê sau hiệu chỉnh
Holm.

### 11.6.3 Vì sao không so MAE giữa các thiết kế

MAE phụ thuộc thang (Hyndman & Koehler, 2006): MAE của một dãy gần như bằng trung bình $\lvert y_t\rvert$ của đoạn test,
nên nó đo trực tiếp độ biến động của đoạn đó. Ví dụ M-SGD P1 có MAE 0,9922% ở thiết kế B (2024–2026) và 0,7767% ở thiết
kế A; hiệu này phản ánh độ biến động cao của 2024–2026, không phải P1 kém đi. Vì vậy các pipeline chỉ được so với nhau
trong cùng một thiết kế ([Chương 14](../14-ket-qua-va-thao-luan/README.md)).

## 11.7 Tóm tắt chương

- Sai số $e_t = y_t - \hat y_t$ tính trên lợi suất log gốc, với dự báo đã nhân lại $\sigma^{20}_t$; mọi thước đo dựng
  từ $e_t$, đơn vị % (MAE, RMSE, DA) hoặc %² (MSE).
- **Thước đo chính: MAE** (11.3), chốt trước theo D1 vì ba lý do: tránh chọn thước đo sau kết quả, lợi suất có đuôi dày,
  và gần với dạng loss của hai model tuyến tính. MAE nhắm tới trung vị có điều kiện.
- **Thước đo phụ:** MSE (11.4) và RMSE (11.5) phạt nặng sai số lớn, nhắm tới kỳ vọng có điều kiện, xếp hạng giống nhau;
  DA (11.7) đo chiều, bỏ phiên $y_t = 0$, tính $\hat y_t = 0$ là sai, và phải so với mức "luôn đoán tăng" 52,92%.
- Một phiên cực đoan có thể chiếm 88% tổng bình phương nhưng chỉ 59% tổng trị tuyệt đối, nên MAE và MSE có thể cho
  chiều ngược nhau; khi đó báo cáo cả hai.
- Ở thiết kế A, theo MAE: P2 tốt nhất ở 3/4 model, P3 kém P2 ở cả 4 model, mọi chênh lệch dưới 0,5%.

## Tài liệu tham khảo

- Armstrong, J. S., & Collopy, F. (1992). Error measures for generalizing about forecasting methods: Empirical comparisons. *International Journal of Forecasting*, *8*(1), 69–80. https://doi.org/10.1016/0169-2070(92)90008-W
- Cont, R. (2001). Empirical properties of asset returns: Stylized facts and statistical issues. *Quantitative Finance*, *1*(2), 223–236. https://doi.org/10.1080/713665670
- Crammer, K., Dekel, O., Keshet, J., Shalev-Shwartz, S., & Singer, Y. (2006). Online passive-aggressive algorithms. *Journal of Machine Learning Research*, *7*(19), 551–585. https://www.jmlr.org/papers/v7/crammer06a.html
- Gama, J., Sebastião, R., & Rodrigues, P. P. (2013). On evaluating stream learning algorithms. *Machine Learning*, *90*(3), 317–346. https://doi.org/10.1007/s10994-012-5320-9
- Gneiting, T. (2011). Making and evaluating point forecasts. *Journal of the American Statistical Association*, *106*(494), 746–762. https://doi.org/10.1198/jasa.2011.r10138
- Hastie, T., Tibshirani, R., & Friedman, J. (2009). *The elements of statistical learning: Data mining, inference, and prediction* (2nd ed.). Springer. https://doi.org/10.1007/978-0-387-84858-7
- Huber, P. J. (1964). Robust estimation of a location parameter. *The Annals of Mathematical Statistics*, *35*(1), 73–101. https://doi.org/10.1214/aoms/1177703732
- Hyndman, R. J., & Koehler, A. B. (2006). Another look at measures of forecast accuracy. *International Journal of Forecasting*, *22*(4), 679–688. https://doi.org/10.1016/j.ijforecast.2006.03.001
- Nosek, B. A., Ebersole, C. R., DeHaven, A. C., & Mellor, D. T. (2018). The preregistration revolution. *Proceedings of the National Academy of Sciences*, *115*(11), 2600–2606. https://doi.org/10.1073/pnas.1708274114
- Pesaran, M. H., & Timmermann, A. (1992). A simple nonparametric test of predictive performance. *Journal of Business & Economic Statistics*, *10*(4), 461–465. https://doi.org/10.1080/07350015.1992.10509922
- Simmons, J. P., Nelson, L. D., & Simonsohn, U. (2011). False-positive psychology: Undisclosed flexibility in data collection and analysis allows presenting anything as significant. *Psychological Science*, *22*(11), 1359–1366. https://doi.org/10.1177/0956797611417632

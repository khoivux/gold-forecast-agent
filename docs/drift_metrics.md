# Đo chất lượng phát hiện drift: accuracy, precision, recall, F1, độ trễ, số bỏ sót, ARL

Tài liệu giải thích cách tính các thước đo cho bài toán phát hiện drift của P3, áp cho hai bối cảnh của dự án. Tài liệu
chỉ mô tả cách đo, không thay code. Code hiện có liên quan:

- `experiment/metrics.py::drift_hits`: ghép lần báo với sự kiện D9, tính trúng, trễ, bỏ sót, báo động lạc;
- `experiment/evaluate.py::drift_table`: xuất `results/<thiết kế>/summary/drift_hits.csv`;
- `experiment/calibrate_detectors.py`: hiệu chuẩn ngưỡng trên dòng giả lập.

Lý thuyết nền (đánh đổi báo lạc và trễ, giới hạn Lorden) nằm ở `THEORY.md` mục 8–9. Kế hoạch thí nghiệm cho bộ phát
hiện mới nằm ở `drift_detector_proposal.md` mục 6.

## 1. Bài toán và ký hiệu

Phát hiện drift **không** phải bài toán phân loại từng phiên. Bộ phát hiện đọc một dòng $x_1, x_2, \dots, x_T$ và thỉnh
thoảng phát một **lần báo**. Ta cần so các lần báo với các **điểm đổi thật**.

| Ký hiệu | Nghĩa |
|---|---|
| $T$ | số phiên được chấm (thiết kế A: 4.487) |
| $\tau_1 < \dots < \tau_K$ | các điểm đổi thật: biết chính xác trên dữ liệu giả lập, là mốc sự kiện D9 trên dữ liệu thật |
| $a_1 < \dots < a_M$ | các phiên bộ phát hiện báo |
| $W$ | cửa sổ trúng: một lần báo trong $[\tau_k, \tau_k + W]$ được tính là phát hiện $\tau_k$. Dự án dùng $W = 60$ phiên (`event_hit_window`) |

Mọi khoảng cách đo bằng **số phiên giao dịch**, không phải số ngày lịch. Code đổi ngày sang chỉ số phiên bằng
`dates.searchsorted`.

## 2. Ghép lần báo với điểm đổi

Mọi thước đo phía sau đều phụ thuộc vào quy tắc ghép, nên phải chốt quy tắc trước khi chạy. Quy tắc trong
`drift_hits`:

1. Với mỗi $\tau_k$, lấy **lần báo đầu tiên** trong $[\tau_k, \tau_k + W]$. Có thì $\tau_k$ được phát hiện (TP), trễ
   $d_k = a - \tau_k$. Không có thì $\tau_k$ bị **bỏ sót** (FN, miss).
2. Mọi lần báo khác trong cửa sổ của một sự kiện được coi là **báo lặp**. Báo lặp không là TP thứ hai, cũng không là
   báo lạc. P3 nghỉ 50 phiên sau mỗi lần drift, nên mỗi cửa sổ 60 phiên có tối đa 2 lần báo.
3. Lần báo không rơi vào cửa sổ nào là **báo động lạc** (FP).

Hệ quả cần biết khi đọc số:

- **Báo trước sự kiện** luôn bị tính là FP. Mốc D9 trên dữ liệu thật chỉ là ngày ước lượng, nên một bộ "đoán trước"
  vài phiên vẫn bị phạt. Nếu muốn nới, dùng cửa sổ $[\tau_k - W_{\text{trước}}, \tau_k + W]$ và chốt $W_{\text{trước}}$
  trước khi chạy.
- **Báo muộn hơn $W$** bị phạt hai lần: sự kiện thành FN, lần báo thành FP.
- **Các cửa sổ chồng nhau:** một lần báo có thể khớp hai sự kiện gần nhau. Code hiện tại cho nó trúng cả hai. Năm sự
  kiện D9 cách nhau nhiều năm nên chưa gặp, nhưng dữ liệu giả lập nhiều điểm đổi dày thì phải xử lý: ghép theo thứ tự
  thời gian, mỗi lần báo chỉ dùng một lần.

## 3. Ma trận nhầm lẫn ở mức sự kiện

Sau khi ghép:

| | Có điểm đổi | Không có điểm đổi |
|---|---|---|
| **Có báo** | TP = số điểm đổi được phát hiện | FP = số lần báo động lạc |
| **Không báo** | FN = số điểm đổi bị bỏ sót | TN = **không xác định** |

TN không xác định vì "không báo khi không có gì đổi" không phải một sự kiện đếm được. Một dòng dài có vô số khoảng
"không báo". Vì vậy precision, recall, F1 tính được trực tiếp, còn accuracy thì phải định nghĩa thêm (mục 5).

### 3.1 Số bỏ sót, recall

$$\text{miss} = \text{FN} = K - \text{TP}, \qquad \text{Recall} = \frac{\text{TP}}{K}, \qquad \text{miss rate} = 1 - \text{Recall}$$

Recall còn gọi là **tỉ lệ phát hiện** (detection rate). Trên dữ liệu giả lập, recall thường được tính theo nhiều chân
trời $H$: xác suất phát hiện trong $H$ phiên sau điểm đổi, với $H \in \{60, 250, 500, 1.000, 2.000\}$
(`drift_detector_proposal.md` mục 3). Recall theo $H$ cho ta cả một đường cong, tốt hơn một con số tại một $W$.

### 3.2 Precision

$$\text{Precision} = \frac{\text{TP}}{\text{TP} + \text{FP}}$$

Mẫu số là số lần báo **sau khi bỏ báo lặp**, không phải $M$. Precision trả lời: khi bộ phát hiện báo, bao nhiêu phần là
có thay đổi thật. Ở P3, mỗi lần báo kích hoạt hồi tưởng và cập nhật lại model, nên báo lạc có chi phí thật.

### 3.3 F1

$$F_1 = \frac{2 \cdot \text{Precision} \cdot \text{Recall}}{\text{Precision} + \text{Recall}} = \frac{2\,\text{TP}}{2\,\text{TP} + \text{FP} + \text{FN}}$$

F1 cân bằng báo lạc với bỏ sót. Muốn nghiêng về một phía thì dùng $F_\beta$ ($\beta > 1$ coi trọng recall). F1 phụ
thuộc $W$: nới $W$ thì TP tăng, FP giảm. Vì vậy luôn ghi $W$ cạnh F1 và không so F1 giữa hai $W$ khác nhau.

### 3.4 Đúng loại drift

P3 gắn nhãn cho mỗi lần báo: `relation`, `mean`, `volatility`. Trên dữ liệu giả lập biết loại thay đổi, ta tính thêm:

- ma trận nhầm lẫn giữa loại thật và nhãn báo;
- precision và recall cho từng loại.

Một lần báo trúng thời điểm nhưng sai loại vẫn là TP về thời điểm. Nó cần được tách riêng: ví dụ dòng `relation` báo
khi chỉ biến động đổi (THEORY.md mục 9).

## 4. Độ trễ phát hiện

### 4.1 Định nghĩa

Với mỗi điểm đổi được phát hiện: $d_k = a_{(k)} - \tau_k$, trong đó $a_{(k)}$ là lần báo đầu tiên trong cửa sổ của
$\tau_k$. Báo cáo trung vị, trung bình và lớn nhất của $d_k$.

Trễ có một mức sàn, không về 0 được:

- nhãn $y_t$ chỉ biết sau 1 phiên (delayed labelling), nên dòng sai số trễ ít nhất 1 phiên;
- ADWIN của MOA chỉ xét mỗi 32 phần tử, nên lần báo bị làm tròn theo lưới 32 phiên;
- trong 200 phiên khởi động và 50 phiên nghỉ sau drift, P3 không báo.

### 4.2 Bẫy: trễ chỉ tính trên các lần trúng

Trung bình $d_k$ chỉ lấy trên các TP. Một bộ gần như không báo, chỉ trúng một sự kiện rất rõ, sẽ có trễ đẹp và recall
tồi. Vì vậy **luôn báo cáo trễ cạnh recall**, hoặc dùng một trong hai cách sau.

- **Trễ bị chặn:** sự kiện bỏ sót nhận trễ $= W$ (hoặc số phiên đến cuối dòng), rồi lấy trung bình trên cả $K$ sự kiện.
- **Trễ theo lý thuyết phát hiện thay đổi** (chỉ tính được trên dữ liệu giả lập, đổi tại $\tau$, lặp $R$ lần):
  - **ARL₁ / CADD**: $\mathbb{E}[\,t_a - \tau \mid t_a \ge \tau\,]$, với $t_a$ là lần báo đầu tiên. Lần chạy báo trước
    $\tau$ bị loại khỏi mẫu, và tỉ lệ bị loại được ghi riêng như một dạng báo lạc.
  - **Trễ trong trường hợp xấu nhất** (Lorden 1971): sup theo $\tau$ và lịch sử trước $\tau$. Dùng để so với giới hạn lý
    thuyết.

### 4.3 So với giới hạn lý thuyết

Với mọi bộ phát hiện có $\text{ARL}_0 \ge \gamma$, trễ trong trường hợp xấu nhất không nhỏ hơn khoảng $\ln\gamma / \text{KL}$
(THEORY.md mục 9.1). Từ đó định nghĩa **hiệu suất**:

$$\text{hiệu suất} = \frac{\ln\gamma / \text{KL}}{\text{trễ đo được}} \in (0, 1]$$

Ví dụ: biến động nhân 2 có KL ≈ 0,807 mỗi phiên. Bộ `volatility` (ADWIN trên |lợi suất|) có ARL₀ ước lượng khoảng
140.000 phiên (mục 6.3), nên giới hạn là $\ln(140.000)/0{,}807 \approx 15$ phiên. Trễ trung vị đo được là 47 phiên
(`results/calibration/kept_detectors.csv`), nên hiệu suất khoảng 31%. Phần lớn khoảng cách đến từ lưới 32 phiên của
ADWIN.

## 5. Accuracy

Accuracy cần TN nên phải chọn một đơn vị đếm. Có ba cách, và hai cách đầu cho con số **gây hiểu lầm** vì lớp rất lệch.

### 5.1 Theo từng phiên

Gán nhãn thật 1 cho mọi phiên trong $[\tau_k, \tau_k + W]$, nhãn dự đoán 1 cho phiên có báo.

Ví dụ ở thiết kế A với 5 sự kiện D9: có $5 \times 61 = 305$ phiên dương trên 4.487 phiên.

- Một bộ **không bao giờ báo** đạt accuracy $4.182 / 4.487 = 93{,}2\%$.
- P3 của SGD báo 4 lần, trúng 2: TP = 2, FP = 2, FN = 303, TN = 4.180. Accuracy $= 4.182 / 4.487 = 93{,}2\%$, **bằng
  hệt** bộ không báo.

Lý do: bộ phát hiện báo một phiên rồi thôi, trong khi nhãn thật kéo dài 61 phiên. Accuracy theo phiên vô nghĩa cho bài
toán này. Không dùng nó.

### 5.2 Theo khối

Chia dòng thành khối cố định, ví dụ 61 phiên. Khối dương là khối có điểm đổi; khối "báo" là khối có lần báo. Cách này
đỡ hơn, nhưng vẫn lệch lớp: khoảng 5 khối dương trên 73 khối. Nó cũng phụ thuộc vị trí cắt khối. Nếu dùng thì báo
cáo **balanced accuracy** $= (\text{TPR} + \text{TNR})/2$ hoặc hệ số MCC, không dùng accuracy thô.

### 5.3 Theo từng dòng giả lập (khuyến nghị)

Sinh $R$ dòng, một nửa có điểm đổi tại $\tau$, một nửa dừng. Trong khoảng $[\tau, \tau + H]$, mỗi dòng là một mẫu phân
loại nhị phân:

- dòng có đổi, báo trong khoảng: TP; dòng có đổi, không báo: FN;
- dòng dừng, không báo suốt dòng: TN; dòng dừng, có báo: FP.

Ở đơn vị này accuracy, precision, recall, F1 đều có nghĩa rõ, và tỉ lệ lớp do ta chọn. Nên ghi kèm tỉ lệ 50/50, vì
precision và accuracy đổi khi tỉ lệ đổi. `calibrate_detectors.py` đã sinh sẵn hai loại dòng này (100 dòng dừng, 100
dòng đổi tại phiên 2.000), nên tính thêm các thước đo này không cần sinh dữ liệu mới.

## 6. ARL: mức báo động lạc

### 6.1 Định nghĩa

- **ARL₀** (average run length dưới giả thuyết không): số phiên trung bình từ lúc bắt đầu đến **lần báo lạc đầu tiên**
  trên dòng **không có thay đổi**. Càng lớn càng tốt.
- **ARL₁**: số phiên trung bình đến lần báo khi thay đổi xảy ra ngay từ đầu. Đây là một cách đo trễ (mục 4.2). Càng nhỏ
  càng tốt.

ARL₀ và trễ là cặp đánh đổi cơ bản (THEORY.md mục 8.1). **So trễ giữa hai bộ phát hiện chỉ có nghĩa khi chúng có cùng
ARL₀.** Một bộ nhanh hơn nhưng báo lạc nhiều hơn thì chưa chắc tốt hơn.

### 6.2 Liên hệ với các cách nói khác về báo lạc

Nếu bộ phát hiện tự khởi động lại sau mỗi lần báo, thời gian chờ đến lần báo lạc xấp xỉ phân phối hình học, và:

$$\text{số báo lạc / 1.000 phiên} \approx \frac{1.000}{\text{ARL}_0}, \qquad P(\ge 1 \text{ báo lạc trong } T_{\text{eff}} \text{ phiên}) \approx 1 - e^{-T_{\text{eff}}/\text{ARL}_0}$$

với $T_{\text{eff}} = T - 200$ (trừ khởi động). Ở thiết kế A, $T_{\text{eff}} = 4.287$:

| ARL₀ | Báo lạc / 1.000 phiên | P(≥ 1 báo lạc trên thiết kế A) |
|---|---|---|
| 2.520 (1 lần mỗi 10 năm) | 0,40 | 82% |
| 4.487 (1 lần trên độ dài thiết kế A) | 0,22 | 62% |
| 83.600 | 0,012 | 5% |
| 140.700 | 0,007 | 3% |

Điều này cần biết khi đọc mục tiêu hiệu chuẩn "báo lạc ≤ 5% trên một dòng 4.487 phiên" của
`calibrate_detectors.py`: mục tiêu đó tương đương **ARL₀ ≳ 84.000 phiên**, chặt hơn nhiều so với "1 lần mỗi 10 năm".

### 6.3 Ước lượng ARL₀

Chỉ ước lượng được trên dòng **biết chắc không có thay đổi**, tức dữ liệu giả lập. Trên dữ liệu thật không có dòng nào
chắc chắn dừng.

1. Sinh $R$ dòng dừng, chạy bộ phát hiện, ghi lần báo đầu tiên $t_r$ của mỗi dòng.
2. Nhiều dòng sẽ không báo trước khi hết dòng. Đó là quan sát **bị cắt**: chỉ biết $t_r > T_{\text{eff}}$. Không được
   bỏ các dòng đó đi, cũng không được thay $t_r = T_{\text{eff}}$, vì cả hai cách đều làm ARL₀ bị đánh giá thấp.
3. Dưới giả định hình học, ước lượng hợp lý cực đại là
   $\widehat{\text{ARL}}_0 = (\text{tổng số phiên đã quan sát trên mọi dòng}) / (\text{số dòng có báo})$.
   Nếu không muốn giả định, dùng Kaplan–Meier cho phân phối $t_r$, hoặc chạy dòng dài hơn hẳn ARL₀ mục tiêu.
4. Khi **không dòng nào báo** (0/R), chỉ có cận dưới. Theo quy tắc số 3, với độ tin 95% thì
   $P(\ge 1 \text{ báo lạc}) \le 3/R$, nên
   $\text{ARL}_0 \gtrsim T_{\text{eff}} / (-\ln(1 - 3/R))$.

Ví dụ: hai bộ `relation` và `volatility` trong `kept_detectors.csv` có 0/100 dòng báo lạc. Từ đó P ≤ 3% và ARL₀ ≳
140.000 phiên, nhưng **chỉ trên dòng Student-t(4) iid**. Dữ liệu thật có cụm biến động, và cả 3–4 lần P3 báo trên dữ
liệu thật đều rơi vào đợt biến động cao. Vì vậy ARL₀ thật của kênh `relation` thấp hơn nhiều. Đề xuất ở
`drift_detector_proposal.md` mục 6 đo lại trên dòng GARCH và dòng đổi mức biến động (N1, N2) vì lý do này.

## 7. Áp cho dự án

### 7.1 Dữ liệu giả lập: đo đủ mọi thước đo

| Thước đo | Dòng cần sinh |
|---|---|
| ARL₀, P(≥ 1 báo lạc), báo lạc / 1.000 phiên | dòng dừng: iid, GARCH, đổi mức biến động nhưng quan hệ giữ nguyên |
| Recall theo $H$, trễ (trung vị, trung bình, CADD), hiệu suất so giới hạn Lorden | dòng có một điểm đổi tại $\tau$, theo từng loại và từng độ lớn thay đổi |
| Precision, recall, F1 ở mức sự kiện, báo lặp | dòng có nhiều điểm đổi, khoảng cách ngẫu nhiên |
| Accuracy, balanced accuracy, MCC | trộn dòng dừng và dòng có đổi theo tỉ lệ đã chốt (mục 5.3) |
| Đúng loại drift | dòng có đổi đã biết loại |

Lặp ít nhất vài trăm lần cho mỗi ô. Báo cáo khoảng tin cậy Monte Carlo cho mọi con số.

### 7.2 Dữ liệu thật với sự kiện D9: chỉ để đối chiếu

Kết quả seed 1 ở thiết kế A (`results/A/summary/drift_hits.csv`, $W = 60$):

| Model | Lần báo | TP | FN (bỏ sót) | FP | Precision | Recall | F1 | Trễ (phiên) |
|---|---|---|---|---|---|---|---|---|
| SGD, PA | 4 | 2 | 3 | 2 | 50% | 40% | 0,44 | 36 (2011-09), 33 (2020-03) |
| ARF, SGBR | 3 | 2 | 3 | 1 | 67% | 40% | 0,50 | 36, 33 |

Các sự kiện bỏ sót: 12/04/2013, 16/03/2022, 01/03/2024. Lần báo lạc: 28/05/2025 (mọi model) và 02/04/2026 (SGD, PA).

Không nên đọc các con số này như đánh giá chất lượng bộ phát hiện, vì ba lý do.

- **$K = 5$ quá nhỏ.** Khoảng tin cậy Wilson 95% của recall 2/5 là 12–77%. Hai model chênh 1 lần báo đã làm precision
  chênh 17 điểm.
- **Nhãn thật không chắc chắn.** Mốc D9 là sự kiện thị trường được chọn tay. Không có gì bảo đảm quan hệ feature → lợi
  suất đổi đúng ngày đó, hoặc chỉ đổi vào những ngày đó. Một "báo lạc" có thể là thay đổi thật nằm ngoài danh sách.
- **Không đo được ARL₀.** Dữ liệu thật không có đoạn chắc chắn dừng.

Vì vậy phần dữ liệu thật chỉ dùng để mô tả: báo khi nào, gắn với đợt biến động nào. Mọi kết luận về chất lượng bộ phát
hiện lấy từ mục 7.1.

### 7.3 Mẫu bảng báo cáo

Mỗi bộ phát hiện, mỗi kịch bản một dòng. Cột:

- $W$ (hoặc $H$), $K$, $M$;
- TP, FN (miss), FP, số báo lặp;
- Precision, Recall, F1;
- trễ trung vị, trễ trung bình, trễ lớn nhất, trễ bị chặn;
- ARL₀ (kèm khoảng tin cậy hoặc cận dưới), báo lạc / 1.000 phiên;
- hiệu suất so giới hạn Lorden.

## 8. Tóm tắt

| Thước đo | Công thức | Dùng khi |
|---|---|---|
| Số bỏ sót | $K - \text{TP}$ | luôn báo cáo |
| Recall | $\text{TP}/K$ | kèm $W$ hoặc theo từng $H$ |
| Precision | $\text{TP}/(\text{TP} + \text{FP})$ | sau khi bỏ báo lặp |
| F1 | $2\text{TP}/(2\text{TP} + \text{FP} + \text{FN})$ | chỉ so khi cùng $W$ |
| Accuracy | cần TN | chỉ ở đơn vị dòng giả lập; theo phiên thì vô nghĩa |
| Trễ | $a_{(k)} - \tau_k$ | luôn báo cáo kèm recall; so giới hạn $\ln\gamma/\text{KL}$ |
| ARL₀ | thời gian trung bình đến báo lạc đầu tiên | chỉ trên dòng giả lập dừng; xử lý quan sát bị cắt |
| ARL₁ / CADD | trễ trung bình khi có đổi | so giữa các bộ có cùng ARL₀ |

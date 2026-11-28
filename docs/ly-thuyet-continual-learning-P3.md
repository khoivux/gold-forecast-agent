# Cơ sở lý thuyết continual learning áp dụng trong dự án (pipeline P3)

Tài liệu này trình bày phần lý thuyết continual learning mà pipeline P3 (online + continual) của module 3 thực sự dùng:
định nghĩa, công thức và nguồn gốc học thuật. Không đi vào code. Mỗi mục kết thúc bằng một dòng **Trong dự án** ghi
tham số thật, để người đọc biết lý thuyết được áp vào đâu.

Định nghĩa và công thức được đối chiếu với hai bài giảng "Giới thiệu về Continual Learning" và "Continual Learning:
Tổng quan & Định hướng nghiên cứu" (AI VIET NAM, 2026) trong thư mục `AIO/`; trích dẫn trong bài ghi theo tài liệu
gốc mà hai bài giảng dẫn tới. Những phần của hai bài giảng mà dự án **không dùng** được liệt kê ở mục 8.

**Ký hiệu chung.** $t$ là chỉ số phiên giao dịch; $x_t \in \mathbb{R}^{21}$ là vector feature đã chuẩn hoá; $y_t$ là
log return phiên kế tiếp (nhãn); $f_\theta$ là mô hình với tham số $\theta$; $\ell$ là hàm mất mát trên một mẫu;
$\eta$ là bước học.

---

## 1. Bài toán học liên tục

### 1.1 Định nghĩa continual learning

Continual learning (học liên tục, còn gọi lifelong learning) là việc cập nhật một mô hình qua chuỗi dữ liệu đến dần
theo thời gian, sao cho mô hình vừa tiếp thu tri thức mới vừa giữ được tri thức đã học, trong điều kiện dữ liệu cũ
không còn được truy cập đầy đủ (De Lange et al., 2022; Wang et al., 2024).

Mô hình nhận một chuỗi tập dữ liệu (hay nhiệm vụ) xuất hiện tuần tự:

$$\mathcal{D} = \{\mathcal{D}_1, \mathcal{D}_2, \dots, \mathcal{D}_T\}, \qquad \mathcal{D}_s = \{(x^s_i, y^s_i)\}_{i=1}^{N_s}. \tag{1}$$

Tại giai đoạn $s$, một thuật toán cập nhật $\mathcal{A}$ tạo tham số mới từ tham số cũ, dữ liệu mới và thông tin bổ trợ
$\mathcal{M}_{s-1}$ lưu từ các giai đoạn trước (ví dụ bộ nhớ mẫu cũ):

$$\theta_s = \mathcal{A}\big(\theta_{s-1}, \mathcal{D}_s, \mathcal{M}_{s-1}\big). \tag{2}$$

Nếu giữ được toàn bộ dữ liệu, mục tiêu lý tưởng là cực tiểu tổng mất mát trên mọi giai đoạn cùng lúc (joint training):

$$\min_\theta \sum_{s=1}^{T} \sum_{(x, y) \in \mathcal{D}_s} \ell\big(f_\theta(x), y\big). \tag{3}$$

Continual learning là các cách xấp xỉ (3) khi chỉ có $\mathcal{D}_s$ và $\mathcal{M}_{s-1}$ trong tay
(De Lange et al., 2022; Wang et al., 2024).

**Trong dự án:** mỗi phiên giao dịch là một bước cập nhật; bộ nhớ $\mathcal{M}$ là bộ nhớ replay (mục 3).

### 1.2 Dịch chuyển phân phối và concept drift

Lý do cần học liên tục là phân phối dữ liệu đổi theo thời gian. Phân phối đồng thời của đầu vào $X$ và nhãn $Y$ phân
rã theo hai cách:

$$P(X, Y) = P(X)\,P(Y \mid X) = P(Y)\,P(X \mid Y). \tag{4}$$

Moreno-Torres et al. (2012) phân biệt ba dạng dịch chuyển theo thành phần nào đổi:

| Dạng | Thành phần đổi | Thành phần giữ nguyên |
|---|---|---|
| Covariate shift | $P(X)$ | $P(Y \mid X)$ |
| Prior (label) shift | $P(Y)$ | $P(X \mid Y)$ |
| Concept shift | $P(Y \mid X)$ | không giả định |

Trong học trên dòng dữ liệu, concept drift giữa hai thời điểm $t_0$ và $t_1$ được định nghĩa là (Gama et al., 2014):

$$\exists X: \; P_{t_0}(X, y) \neq P_{t_1}(X, y). \tag{5}$$

Drift **thật** là khi $P(y \mid X)$ đổi, làm ranh giới hay quan hệ mà mô hình học được không còn đúng; drift **ảo** là
khi chỉ $P(X)$ đổi (Gama et al., 2014).

**Trong dự án:** P3 theo dõi ba dòng tương ứng ba thành phần của (4): sai số dự báo cho $P(y \mid x)$, trung bình và
độ biến động của lợi suất cho $P(y)$, kiểm định trên feature cho $P(x)$ (chỉ cảnh báo).

### 1.3 Kịch bản và thiết lập của P3

Các kịch bản học liên tục được phân loại theo thứ được giữ nguyên qua các giai đoạn (van de Ven et al., 2022):

- **Domain-incremental learning (Domain-IL):** cùng một bài toán và cùng không gian đầu ra; phân phối dữ liệu đổi qua
  các giai đoạn; khi dự báo, mô hình không được cho biết đang ở miền nào.
- Task-incremental và class-incremental learning: đổi tác vụ hoặc thêm lớp mới. Hai kịch bản này dành cho phân loại và
  không áp dụng ở đây.

Hai thiết lập khác quyết định độ khó:

- **Online continual learning:** dữ liệu đến thành dòng, mỗi mẫu mới chỉ được học một lần, ngoài các mẫu được giữ lại
  trong bộ nhớ để ôn (Chaudhry et al., 2019; Aljundi et al., 2019).
- **Task-free continual learning:** mô hình không được báo khi nào chuyển sang giai đoạn mới, nên phải tự nhận ra thay
  đổi từ dòng dữ liệu (Aljundi et al., 2019).

**Trong dự án:** P3 là **Domain-IL, online, task-free**. Bài toán luôn là dự báo một số thực (log return phiên kế tiếp)
từ cùng 21 feature. Mỗi phiên mới học đúng một lần. Ranh giới giữa các giai đoạn không được cho trước mà được ước lượng
bằng bộ phát hiện drift (mục 4). Tám chế độ thị trường dùng để **đánh giá** (mục 6) không được đưa cho mô hình khi học.

---

## 2. Quên nghiêm trọng và thế lưỡng nan ổn định – linh hoạt

### 2.1 Catastrophic forgetting

Catastrophic forgetting (quên nghiêm trọng, còn gọi catastrophic interference) là hiện tượng mô hình giảm mạnh hiệu
năng trên dữ liệu cũ sau khi học dữ liệu mới (McCloskey & Cohen, 1989; French, 1999).

Cơ chế nằm ở việc các giai đoạn dùng chung một bộ tham số. Khi học giai đoạn $B$ bằng gradient descent:

$$\theta_{k+1} = \theta_k - \eta\,\nabla_\theta \mathcal{L}_B(\theta_k), \tag{6}$$

hướng cập nhật chỉ do mất mát của $B$ quyết định, nên có thể làm giảm $\mathcal{L}_B$ nhưng làm tăng mất mát
$\mathcal{L}_A$ của giai đoạn trước (Kirkpatrick et al., 2017).

**Trong dự án:** P2 và P3 cập nhật đúng theo (6), mỗi phiên một bước trên mẫu mới nhất, nên về nguyên tắc có thể quên
các chế độ thị trường cũ. Đây là lý do P3 thêm replay.

### 2.2 Stability – plasticity dilemma

Học liên tục phải cân bằng hai khả năng trái ngược (Mermillod et al., 2013):

- **Stability (ổn định):** giữ hiệu năng trên những gì đã học;
- **Plasticity (linh hoạt):** thích nghi với dữ liệu mới.

Nhiều phương pháp viết sự cân bằng này thành mục tiêu có số hạng giữ tri thức cũ (De Lange et al., 2022;
Wang et al., 2024):

$$\theta_s = \arg\min_\theta \Big[\mathcal{L}_{\text{new}}(\theta; \mathcal{D}_s) + \lambda\,\mathcal{R}(\theta; \theta_{s-1}, \mathcal{M}_{s-1})\Big], \qquad \lambda \ge 0. \tag{7}$$

$\mathcal{L}_{\text{new}}$ lo phần linh hoạt; $\mathcal{R}$ lo phần ổn định; $\lambda$ lớn thì ổn định hơn nhưng học cái
mới chậm hơn.

**Trong dự án:** $\mathcal{R}$ là mất mát trên các mẫu ôn lại từ bộ nhớ (mục 3.1); phản ứng khi drift (mục 5) dịch cán
cân về phía linh hoạt trong một thời gian ngắn.

---

## 3. Experience replay

### 3.1 Định nghĩa và hàm mất mát

Experience replay giữ một bộ nhớ nhỏ $\mathcal{M}$ gồm các mẫu cũ và cho mô hình học lại chúng cùng dữ liệu mới
(Rolnick et al., 2019; Chaudhry et al., 2019). Đây là trường hợp riêng của (7) với $\mathcal{R}$ là mất mát trên bộ nhớ
(Wang et al., 2024):

$$\mathcal{L}_{\text{replay}}(\theta) = \mathcal{L}_{\text{new}}(\theta) + \lambda \sum_{(x, y) \in \mathcal{M}} \ell\big(f_\theta(x), y\big). \tag{8}$$

Trong thiết lập online, (8) được tối ưu ngẫu nhiên: mỗi bước, mô hình học mẫu mới cùng một nhóm nhỏ mẫu rút từ bộ
nhớ (Chaudhry et al., 2019). Tỉ lệ mẫu cũ trong một lần cập nhật là

$$r = \frac{b_{\text{old}}}{b_{\text{old}} + b_{\text{new}}}, \tag{9}$$

với $b_{\text{old}}$ là số mẫu cũ và $b_{\text{new}}$ là số mẫu mới. Theo lập luận ổn định – linh hoạt ở mục 2.2, $r$
càng lớn thì tri thức cũ càng được giữ nhưng dữ liệu mới càng chiếm ít phần trong mỗi lần cập nhật.

Hàm mất mát trên một mẫu của M-SGD là loss Huber (Huber, 1964), với $e = y - f_\theta(x)$:

$$\ell_\delta(e) = \begin{cases} \tfrac12 e^2, & \lvert e \rvert \le \delta, \\ \delta\big(\lvert e \rvert - \tfrac12 \delta\big), & \lvert e \rvert > \delta. \end{cases} \tag{10}$$

**Trong dự án:** mỗi phiên, P3 học 1 mẫu mới rồi ôn $k = 2$ mẫu cũ, nên $b_{\text{new}} = 1$, $b_{\text{old}} = 2$ và
$r = 2/3$. Trong giai đoạn học tăng cường sau drift (mục 5.3), mẫu mới được học 2 lần nên $r = 1/2$. Loss Huber dùng
$\delta = 1{,}35$; nhãn học là $y_t / \sigma^{20}_t$ (lợi suất chia độ biến động 20 phiên).

### 3.2 Reservoir sampling

Bộ nhớ có dung lượng cố định $K$ nhưng dòng dữ liệu không biết trước độ dài. Reservoir sampling (Vitter, 1985) giữ một
mẫu ngẫu nhiên đều gồm $K$ phần tử từ $n$ phần tử đã thấy:

1. $K$ phần tử đầu tiên được đưa thẳng vào bộ nhớ.
2. Với phần tử thứ $n > K$, rút $j$ ngẫu nhiên đều trong $\{1, \dots, n\}$. Nếu $j \le K$, phần tử mới thay vào ô $j$;
   nếu không, bỏ qua phần tử mới.

Sau $n$ phần tử, mỗi phần tử đã thấy nằm trong bộ nhớ với cùng xác suất

$$P(\text{phần tử } i \text{ được giữ}) = \frac{K}{n}, \qquad i = 1, \dots, n. \tag{11}$$

Nhờ vậy, mẫu đến sớm hay muộn có cơ hội ngang nhau, và không cần lưu toàn bộ lịch sử (Vitter, 1985). Reservoir sampling
là cách chọn mẫu chuẩn cho replay trong online continual learning (Chaudhry et al., 2019).

**Trong dự án:** mỗi đoạn nhớ (mục 3.3) là một reservoir riêng với $K = 500$ mẫu.

### 3.3 Bộ nhớ chia đoạn và lấy mẫu theo tuổi (thiết kế của dự án)

Episodic memory có thể chia theo giai đoạn, mỗi giai đoạn giữ phần nhớ riêng (Lopez-Paz & Ranzato, 2017). P3 dùng ý
này trong thiết lập task-free: ranh giới giữa các đoạn là các lần drift được xác nhận (mục 4).

- Đoạn 0 chứa dữ liệu pretrain (2003–2008). Mỗi lần xác nhận drift, đoạn hiện tại đóng lại và một đoạn mới mở ra.
- Mẫu ôn chỉ rút từ các đoạn **đã đóng**. Mẫu của đoạn đang mở là dữ liệu của chế độ hiện tại, mô hình đang học trực
  tiếp nên không cần ôn.
- Mẫu $i$ trong bộ nhớ, thuộc phiên $t_i$, có tuổi $a_i = t - t_i$ ở phiên hiện tại $t$. Trọng số và xác suất rút là

$$w_i = \max\big(w_{\min},\; e^{-\gamma a_i}\big), \qquad p_i = \frac{w_i}{\sum_j w_j}. \tag{12}$$

  Mỗi phiên rút $k$ mẫu không lặp theo $p_i$.

Trọng số giảm theo hàm mũ tương tự hệ số mờ dần (fading factor) trong đánh giá dòng dữ liệu (Gama et al., 2013): ưu tiên
quá khứ gần (linh hoạt). Mức sàn $w_{\min}$ bảo đảm chế độ rất cũ vẫn được ôn (ổn định). Từ (12), trọng số giảm còn một
nửa sau $\ln 2 / \gamma$ phiên và chạm sàn sau $\ln(1/w_{\min}) / \gamma$ phiên.

**Trong dự án:** $\gamma = 0{,}0005$ và $w_{\min} = 0{,}05$, nên trọng số giảm một nửa sau khoảng 1.386 phiên (khoảng 5,5
năm giao dịch) và chạm sàn sau khoảng 5.991 phiên.

---

## 4. Ước lượng ranh giới giai đoạn bằng phát hiện drift

Trong thiết lập task-free, mô hình phải tự quyết định khi nào dữ liệu đã sang giai đoạn mới (Aljundi et al., 2019).
P3 dùng hai bộ phát hiện thay đổi trên dòng số.

### 4.1 ADWIN

ADWIN (Bifet & Gavaldà, 2007) giữ một cửa sổ $W$ gồm các giá trị gần nhất, có độ dài thay đổi. Với mọi cách cắt $W$
thành hai cửa sổ con liền nhau $W_0$ (cũ) và $W_1$ (mới), có độ dài $n_0$, $n_1$ và trung bình $\hat\mu_{W_0}$,
$\hat\mu_{W_1}$, ADWIN báo thay đổi và bỏ $W_0$ khi

$$\big\lvert \hat\mu_{W_0} - \hat\mu_{W_1} \big\rvert \ge \varepsilon_{\text{cut}}, \qquad \varepsilon_{\text{cut}} = \sqrt{\frac{1}{2m} \ln \frac{4}{\delta'}}, \qquad m = \frac{1}{1/n_0 + 1/n_1}, \qquad \delta' = \frac{\delta}{n}, \tag{13}$$

với $n = \lvert W \rvert$ và $\delta$ là mức tin cậy. Ngưỡng (13) đến từ bất đẳng thức Hoeffding cho dữ liệu bị chặn, nên
xác suất báo động lạc bị chặn bởi $\delta$ (Bifet & Gavaldà, 2007).

**Trong dự án:** $\delta = 0{,}05$, chạy trên độ lớn sai số dự báo (đã chia thang để nằm trong $[0, 1]$) và trên độ lớn
lợi suất.

### 4.2 Page – Hinkley

Kiểm định Page – Hinkley (Page, 1954; Hinkley, 1971) theo dõi tổng tích luỹ của độ lệch so với trung bình. Để phát hiện
trung bình **tăng**:

$$m_T = \sum_{t=1}^{T} \big(x_t - \bar x_T - \delta\big), \qquad M_T = \min_{1 \le t \le T} m_t, \qquad \text{báo động khi } m_T - M_T > \lambda. \tag{14}$$

$\bar x_T$ là trung bình của $T$ giá trị đầu, $\delta$ là mức thay đổi bỏ qua được, $\lambda$ là ngưỡng báo động. Để phát
hiện trung bình giảm, áp dụng (14) cho $-x_t$.

**Trong dự án:** một bộ một phía trên độ lớn sai số ($\delta = 0{,}005$, $\lambda = 25$) và một cặp hai phía trên lợi suất
đã chuẩn hoá ($\delta = 0{,}05$, $\lambda = 40$, chọn trên dữ liệu giả lập để báo động lạc không quá 5%).

### 4.3 Quy tắc xác nhận ranh giới (thiết kế của dự án)

Gọi $n$ là số phiên P3 đã học và $n_{\text{last}}$ là thời điểm của lần xác nhận trước. Một phiên được coi là ranh giới
giai đoạn khi có ít nhất một bộ phát hiện báo động và

$$n > W_{\text{warm}} \quad \text{và} \quad n - n_{\text{last}} > C_{\text{cool}}. \tag{15}$$

Giai đoạn khởi động $W_{\text{warm}}$ tránh báo động khi bộ phát hiện chưa đủ dữ liệu; giai đoạn nghỉ $C_{\text{cool}}$
tránh một thay đổi bị đếm nhiều lần.

**Trong dự án:** $W_{\text{warm}} = 200$ và $C_{\text{cool}} = 50$ phiên.

---

## 5. Phản ứng khi xác nhận ranh giới

Khi một ranh giới được xác nhận theo (15), P3 làm ba việc. Cả ba đều dịch cán cân của (7) về phía linh hoạt trong một
thời gian ngắn, rồi trả lại như cũ.

### 5.1 Mở đoạn nhớ mới

Đoạn nhớ hiện tại đóng lại và trở thành nguồn mẫu ôn; một reservoir mới (mục 3.2) bắt đầu cho giai đoạn mới. Đây là
cách tách bộ nhớ theo giai đoạn của mục 3.3 (Lopez-Paz & Ranzato, 2017), với ranh giới do mô hình tự ước lượng thay vì
được cho trước (Aljundi et al., 2019). Các bộ phát hiện cũng được khởi động lại để đo thay đổi so với giai đoạn mới.

### 5.2 Đặt lại trung bình Polyak

Dự báo dùng trung bình của các tham số qua thời gian thay vì tham số ở bước cuối. Trung bình này giảm nhiễu của
gradient ngẫu nhiên (Polyak & Juditsky, 1992). P3 dùng dạng trung bình trượt hàm mũ:

$$\bar\theta_t = \beta\,\bar\theta_{t-1} + (1 - \beta)\,\theta_t. \tag{16}$$

Trung bình (16) nhớ tham số của khoảng $1/(1-\beta)$ bước gần nhất, nên ngay sau một thay đổi nó vẫn kéo dự báo về phía
quan hệ cũ. Vì vậy khi xác nhận ranh giới, P3 đặt lại $\bar\theta_t \leftarrow \theta_t$.

**Trong dự án:** $\beta = 0{,}95$; trọng số trong (16) giảm còn một nửa sau $\ln 0{,}5 / \ln 0{,}95 \approx 13{,}5$ phiên.

### 5.3 Học tăng cường trên mẫu mới

Trong $N$ phiên sau ranh giới, mẫu mới được học $m$ lần thay vì 1 lần. Với bước học nhỏ, $m$ bước liên tiếp theo (6)
trên cùng một mẫu xấp xỉ một bước với bước học $m\eta$, vì vậy cách làm này tương đương tạm thời tăng bước học trên dữ
liệu mới. Ý tưởng tăng lại bước học khi dữ liệu chuyển sang phân phối mới, kết hợp với replay dữ liệu cũ, được dùng trong
học liên tục ở quy mô lớn (Ibrahim et al., 2024).

**Trong dự án:** $m = 2$, $N = 50$ phiên. Trong giai đoạn này tỉ lệ replay (9) giảm từ $2/3$ xuống $1/2$.

---

## 6. Đo quên

### 6.1 Ma trận kết quả

Lopez-Paz & Ranzato (2017) đánh giá học liên tục bằng ma trận $R \in \mathbb{R}^{T \times T}$: phần tử $R_{i,j}$ là
hiệu năng trên tập kiểm tra của giai đoạn $j$, đo bằng mô hình ngay sau khi học xong giai đoạn $i$. Hàng $i$ cho biết
mô hình nhớ các giai đoạn ra sao tại thời điểm $i$; đường chéo $R_{j,j}$ là hiệu năng ngay sau khi học giai đoạn $j$.

**Trong dự án:** thiết kế A, $T = 8$ chế độ thị trường (2009–2026), hiệu năng đo bằng MAE (càng nhỏ càng tốt). Tập
kiểm tra của mỗi chế độ là các phiên "đề thi": cứ 10 phiên thì 1 phiên được chấm điểm nhưng không ai học, để giữ một
tập kiểm tra không bị mô hình nhìn thấy khi học.

### 6.2 Backward transfer và mức quên

Backward transfer (BWT) đo ảnh hưởng của việc học các giai đoạn sau lên hiệu năng ở các giai đoạn trước
(Lopez-Paz & Ranzato, 2017):

$$\text{BWT} = \frac{1}{T - 1} \sum_{j=1}^{T-1} \big(R_{T,j} - R_{j,j}\big). \tag{17}$$

Với thước đo dạng độ chính xác, BWT âm nghĩa là đã quên. Với thước đo dạng **sai số** như MAE thì ngược dấu. Vì vậy dự án
viết mức quên của từng giai đoạn là

$$F_j = R_{T,j} - R_{j,j}, \qquad j = 1, \dots, T - 1, \tag{18}$$

trong đó $F_j > 0$ nghĩa là sai số trên chế độ $j$ tăng lên sau khi học các chế độ sau, tức là đã quên. Trung bình các
$F_j$ chính là (17) áp cho MAE.

**Trong dự án:** (18) được tính cho P2 và P3, để kiểm tra replay có làm giảm quên so với học online thuần hay không. P1
không học thêm nên $F_j = 0$ theo định nghĩa.

---

## 7. Tóm tắt: khái niệm và thành phần tương ứng của P3

| Khái niệm | Nguồn | Thành phần trong P3 |
|---|---|---|
| Domain-IL, online, task-free | van de Ven et al. (2022); Aljundi et al. (2019) | Một bài toán hồi quy, học mỗi phiên một lần, ranh giới tự ước lượng |
| Concept drift | Gama et al. (2014); Moreno-Torres et al. (2012) | Ba dòng theo dõi: sai số, lợi suất, feature |
| Catastrophic forgetting | McCloskey & Cohen (1989); French (1999) | Lý do thêm replay vào học online |
| Stability – plasticity | Mermillod et al. (2013) | Cân bằng giữa replay và phản ứng khi drift |
| Experience replay | Rolnick et al. (2019); Chaudhry et al. (2019) | $k = 2$ mẫu cũ mỗi phiên, $r = 2/3$ |
| Reservoir sampling | Vitter (1985) | Mỗi đoạn nhớ $K = 500$ mẫu |
| Bộ nhớ theo giai đoạn | Lopez-Paz & Ranzato (2017) | Đoạn nhớ mở mới ở mỗi drift, lấy mẫu theo tuổi (12) |
| ADWIN, Page – Hinkley | Bifet & Gavaldà (2007); Page (1954); Hinkley (1971) | Phát hiện ranh giới, xác nhận theo (15) |
| Trung bình Polyak | Polyak & Juditsky (1992) | $\beta = 0{,}95$, đặt lại khi drift |
| Tăng bước học sau thay đổi | Ibrahim et al. (2024) | Học mẫu mới $m = 2$ lần trong $N = 50$ phiên |
| Ma trận kết quả, BWT | Lopez-Paz & Ranzato (2017) | Ma trận quên 8 × 8 theo MAE, mức quên (18) |

## 8. Phần lý thuyết trong hai bài giảng mà dự án không dùng

Để phạm vi rõ ràng, các nội dung sau có trong hai bài giảng nhưng **không** có trong P3, nên không trình bày ở đây:
kịch bản task-incremental và class-incremental; chọn mẫu theo prototype (Herding, iCaRL); View-batch; Dark Experience
Replay (DER, DER++); GSS, MIR, GEM, A-GEM; generative replay và latent replay; nhóm regularization (EWC, LwF); nhóm
kiến trúc (PackNet, Progressive Networks, LoRA); các độ đo Average Accuracy, Forgetting Measure dạng lấy cực đại,
Forward Transfer và Average Incremental Accuracy.

---

## Tài liệu tham khảo

Aljundi, R., Kelchtermans, K., & Tuytelaars, T. (2019). Task-free continual learning. In *2019 IEEE/CVF Conference on
Computer Vision and Pattern Recognition (CVPR)* (pp. 11246–11255). IEEE. https://doi.org/10.1109/CVPR.2019.01151

Bifet, A., & Gavaldà, R. (2007). Learning from time-changing data with adaptive windowing. In *Proceedings of the 2007
SIAM International Conference on Data Mining* (pp. 443–448). Society for Industrial and Applied Mathematics.
https://doi.org/10.1137/1.9781611972771.42

Chaudhry, A., Rohrbach, M., Elhoseiny, M., Ajanthan, T., Dokania, P. K., Torr, P. H. S., & Ranzato, M. (2019). *On tiny
episodic memories in continual learning* (arXiv:1902.10486). arXiv. https://doi.org/10.48550/arXiv.1902.10486

De Lange, M., Aljundi, R., Masana, M., Parisot, S., Jia, X., Leonardis, A., Slabaugh, G., & Tuytelaars, T. (2022). A
continual learning survey: Defying forgetting in classification tasks. *IEEE Transactions on Pattern Analysis and
Machine Intelligence, 44*(7), 3366–3385. https://doi.org/10.1109/TPAMI.2021.3057446

French, R. M. (1999). Catastrophic forgetting in connectionist networks. *Trends in Cognitive Sciences, 3*(4), 128–135.
https://doi.org/10.1016/S1364-6613(99)01294-2

Gama, J., Sebastião, R., & Rodrigues, P. P. (2013). On evaluating stream learning algorithms. *Machine Learning, 90*(3),
317–346. https://doi.org/10.1007/s10994-012-5320-9

Gama, J., Žliobaitė, I., Bifet, A., Pechenizkiy, M., & Bouchachia, A. (2014). A survey on concept drift adaptation.
*ACM Computing Surveys, 46*(4), 1–37. https://doi.org/10.1145/2523813

Hinkley, D. V. (1971). Inference about the change-point from cumulative sum tests. *Biometrika, 58*(3), 509–523.
https://doi.org/10.1093/biomet/58.3.509

Huber, P. J. (1964). Robust estimation of a location parameter. *The Annals of Mathematical Statistics, 35*(1), 73–101.
https://doi.org/10.1214/aoms/1177703732

Ibrahim, A., Thérien, B., Gupta, K., Richter, M. L., Anthony, Q., Lesort, T., Belilovsky, E., & Rish, I. (2024). Simple
and scalable strategies to continually pre-train large language models. *Transactions on Machine Learning Research*.
https://openreview.net/forum?id=DimPeeCxKO

Kirkpatrick, J., Pascanu, R., Rabinowitz, N., Veness, J., Desjardins, G., Rusu, A. A., Milan, K., Quan, J., Ramalho, T.,
Grabska-Barwinska, A., Hassabis, D., Clopath, C., Kumaran, D., & Hadsell, R. (2017). Overcoming catastrophic forgetting
in neural networks. *Proceedings of the National Academy of Sciences, 114*(13), 3521–3526.
https://doi.org/10.1073/pnas.1611835114

Lopez-Paz, D., & Ranzato, M. (2017). Gradient episodic memory for continual learning. In *Advances in Neural
Information Processing Systems* (Vol. 30). Curran Associates, Inc.

McCloskey, M., & Cohen, N. J. (1989). Catastrophic interference in connectionist networks: The sequential learning
problem. In G. H. Bower (Ed.), *Psychology of Learning and Motivation* (Vol. 24, pp. 109–165). Academic Press.
https://doi.org/10.1016/S0079-7421(08)60536-8

Mermillod, M., Bugaiska, A., & Bonin, P. (2013). The stability-plasticity dilemma: Investigating the continuum from
catastrophic forgetting to age-limited learning effects. *Frontiers in Psychology, 4*, 504.
https://doi.org/10.3389/fpsyg.2013.00504

Moreno-Torres, J. G., Raeder, T., Alaiz-Rodríguez, R., Chawla, N. V., & Herrera, F. (2012). A unifying view on dataset
shift in classification. *Pattern Recognition, 45*(1), 521–530. https://doi.org/10.1016/j.patcog.2011.06.019

Page, E. S. (1954). Continuous inspection schemes. *Biometrika, 41*(1/2), 100–115. https://doi.org/10.1093/biomet/41.1-2.100

Polyak, B. T., & Juditsky, A. B. (1992). Acceleration of stochastic approximation by averaging. *SIAM Journal on Control
and Optimization, 30*(4), 838–855. https://doi.org/10.1137/0330046

Rolnick, D., Ahuja, A., Schwarz, J., Lillicrap, T., & Wayne, G. (2019). Experience replay for continual learning. In
*Advances in Neural Information Processing Systems* (Vol. 32). Curran Associates, Inc.

van de Ven, G. M., Tuytelaars, T., & Tolias, A. S. (2022). Three types of incremental learning. *Nature Machine
Intelligence, 4*(12), 1185–1197. https://doi.org/10.1038/s42256-022-00568-3

Vitter, J. S. (1985). Random sampling with a reservoir. *ACM Transactions on Mathematical Software, 11*(1), 37–57.
https://doi.org/10.1145/3147.3165

Wang, L., Zhang, X., Su, H., & Zhu, J. (2024). A comprehensive survey of continual learning: Theory, method and
application. *IEEE Transactions on Pattern Analysis and Machine Intelligence, 46*(8), 5362–5383.
https://doi.org/10.1109/TPAMI.2024.3367329

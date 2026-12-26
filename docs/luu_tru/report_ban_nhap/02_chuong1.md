# CHƯƠNG 1: TỔNG QUAN VỀ BÀI TOÁN DỰ ĐOÁN GIÁ VÀNG

---

## 1.1. Tổng quan

### 1.1.1. Bối cảnh đặt ra vấn đề

Vàng là một trong những tài sản tài chính quan trọng nhất trong hệ thống tài chính toàn cầu, đóng vai trò vừa là kho lưu trữ giá trị (*store of value*), vừa là công cụ phòng hộ lạm phát (*inflation hedge*) và tài sản trú ẩn an toàn (*safe-haven asset*) trong các giai đoạn bất ổn kinh tế và địa chính trị [^comparative2026]. Dữ liệu lịch sử qua nhiều cuộc khủng hoảng lớn — từ cuộc khủng hoảng tài chính toàn cầu 2008 đến đại dịch COVID-19 2020 — đều cho thấy giá vàng có xu hướng tăng hoặc duy trì giá trị khi các thị trường tài sản khác sụt giảm mạnh. Điều này khiến giá vàng là đối tượng được nhà đầu tư cá nhân, tổ chức tài chính, quỹ đầu tư và ngân hàng trung ương theo dõi sát sao mỗi ngày [^tfa2026].

Giai đoạn từ đầu năm 2024 đến giữa năm 2025 chứng kiến một chu kỳ tăng giá vàng đặc biệt mạnh mẽ: giá vàng thế giới tăng khoảng 92,9% trong vòng 22 tháng, từ mức đáy 1.987,20 USD/troy ounce lên mức đỉnh 3.933,31 USD/troy ounce [^tfa2026]. Sự leo thang này được thúc đẩy bởi hàng loạt yếu tố đan xen: (1) chính sách tiền tệ nới lỏng và sự bất định về lộ trình lãi suất của Fed; (2) đồng USD suy yếu kéo dài do thâm hụt ngân sách Mỹ gia tăng; (3) nhu cầu mua vàng kỷ lục từ các ngân hàng trung ương, đặc biệt từ Trung Quốc, Ấn Độ và Ba Lan, nhằm đa dạng hóa dự trữ ngoại hối; (4) căng thẳng địa chính trị leo thang tại nhiều điểm nóng trên thế giới; và (5) làn sóng bất định thương mại từ các chính sách thuế quan của Mỹ năm 2025.

Giá vàng là chuỗi thời gian có tính phi tuyến (*nonlinear*) cao và phi dừng (*non-stationary*) — đặc điểm này được xác nhận trong nhiều nghiên cứu dự báo tài chính [^vidya2020][^comparative2026]. Hành vi của nó chịu chi phối bởi một tập hợp lớn các yếu tố đa chiều và thường xuyên thay đổi trọng số đóng góp theo từng giai đoạn kinh tế-địa chính trị. Điều này tạo ra nhu cầu cấp thiết về các công cụ dự báo thích nghi, có khả năng:

- Tiếp nhận dữ liệu mới liên tục theo thời gian thực;
- Duy trì tri thức về các quy luật dài hạn trong khi thích nghi với môi trường thay đổi;
- Minh bạch hóa cơ chế dự báo để người dùng có thể kiểm chứng và tin tưởng vào kết quả.

### 1.1.2. Những thách thức trong việc giải quyết bài toán

**Thách thức 1 — Tính phi tuyến và phi dừng của chuỗi thời gian giá vàng**

Giá vàng không tuân theo một quy luật thống kê cố định theo thời gian. Phương sai và hệ tương quan tự hồi quy thay đổi liên tục, khiến các mô hình tuyến tính cổ điển như ARIMA — vốn yêu cầu tính dừng (*stationarity*) — không thể nắm bắt đầy đủ động lực thực sự của thị trường [^comparative2026]. Nghiên cứu của Tarigan et al. (2026) xác nhận điều này khi ARIMAX và Prophet — hai phương pháp thống kê — thua xa LSTM và XGBoost trên mọi chỉ số đánh giá trong kịch bản dự báo nhiều giai đoạn [^comparative2026].

**Thách thức 2 — Hiện tượng concept drift**

Mối quan hệ giữa các biến đặc trưng và giá vàng không ổn định theo thời gian. Chẳng hạn, trong giai đoạn 2020-2022 khi lạm phát là yếu tố chủ đạo, tín hiệu CPI và lợi suất trái phiếu thực (*real yield*) có trọng số đóng góp rất lớn vào sự biến động giá vàng; nhưng sang giai đoạn 2024-2025 khi căng thẳng địa chính trị leo thang, tín hiệu *safe-haven demand* và nhu cầu từ ngân hàng trung ương trở thành yếu tố thống trị. Hiện tượng thay đổi phân phối dữ liệu và mối quan hệ thống kê này được gọi là *concept drift* — một thách thức đặc thù của các bài toán học máy trên luồng dữ liệu tài chính.

**Thách thức 3 — Giới hạn của phương pháp đánh giá truyền thống**

Các phương pháp huấn luyện và đánh giá mô hình truyền thống bộc lộ nhiều hạn chế khi áp dụng cho dữ liệu tài chính:

- *Phân chia train/test cố định*: Việc chia cố định 80% dữ liệu đầu cho huấn luyện và 20% cuối cho kiểm tra khiến các mẫu ở giai đoạn cuối không bao giờ được đưa vào huấn luyện. Mô hình thiếu dữ liệu sát thời điểm hiện tại sẽ suy giảm độ chính xác khi triển khai thực tế.

- *Rò rỉ dữ liệu tương lai với k-fold cross-validation*: Cơ chế hoán đổi fold trên dữ liệu chuỗi thời gian có thể khiến tập kiểm tra nằm ở thời điểm sớm hơn tập huấn luyện, dẫn đến mô hình vô tình "nhìn thấy" dữ liệu tương lai và làm sai lệch đánh giá hiệu năng [^comparative2026].

- *Holdout định kỳ kém hiệu quả*: Giữ cố định tập kiểm tra và huấn luyện lại theo chu kỳ gây lãng phí dữ liệu và không thể đại diện cho tất cả giai đoạn thị trường.

**Thách thức 4 — Thiếu tính minh bạch và khả năng giải thích**

Phần lớn mô hình học máy và học sâu hiện tại chỉ xuất ra giá trị dự đoán mà không làm rõ *tại sao* mô hình đưa ra dự đoán đó. Điều này đặt ra vấn đề về độ tin cậy (*trustworthiness*) trong bối cảnh hỗ trợ ra quyết định tài chính — nơi mà người dùng cần không chỉ một con số dự đoán mà còn cần hiểu được bối cảnh và bằng chứng đằng sau dự đoán đó.

### 1.1.3. Yêu cầu phi chức năng đối với bài toán

Từ những thách thức trên, bài toán dự báo giá vàng trong kịch bản thực tế đặt ra các yêu cầu phi chức năng quan trọng sau:

| Yêu cầu | Nội dung |
|---------|---------|
| **Thích nghi theo thời gian thực** | Mô hình phải có khả năng cập nhật với dữ liệu mới mà không cần huấn luyện lại từ đầu |
| **Chống catastrophic forgetting** | Khi học tri thức mới, mô hình không được quên các quy luật dài hạn đã học |
| **Phát hiện concept drift** | Hệ thống phải có cơ chế phát hiện khi phân phối dữ liệu thay đổi đáng kể |
| **Minh bạch và giải thích được** | Kết quả dự đoán phải đi kèm với giải thích rõ ràng về các yếu tố đóng góp |
| **Độ trễ thấp** | Thời gian dự đoán và cập nhật mô hình phải đủ nhanh cho môi trường giao dịch |
| **Tính ổn định** | Mô hình không được dao động bất thường khi nhận được một số ít điểm dữ liệu nhiễu |

---

## 1.2. Tổng quan tình hình nghiên cứu

Nghiên cứu về dự báo giá vàng đã trải qua một quá trình phát triển dài, từ các phương pháp thống kê kinh điển đến học máy và học sâu hiện đại.

### 1.2.1. Các phương pháp thống kê kinh điển

Những công trình đầu tiên trong lĩnh vực này sử dụng các mô hình thống kê tuyến tính như ARIMA (*AutoRegressive Integrated Moving Average*), GARCH, và hồi quy tuyến tích bội. Những phương pháp này có ưu điểm là có lý luận thống kê rõ ràng và dễ diễn giải, nhưng bị giới hạn bởi giả thiết tính dừng và tuyến tính — điều không phù hợp với bản chất phi tuyến của thị trường vàng.

### 1.2.2. Học máy truyền thống

Sự xuất hiện của các phương pháp học máy (*Machine Learning*) đánh dấu một bước tiến quan trọng. Các thuật toán như Support Vector Machine (SVM), Random Forest và XGBoost đã chứng minh khả năng học các mối quan hệ phi tuyến phức tạp trong dữ liệu tài chính.

**Nghiên cứu của Vinora et al. (2026)** [^vinora2026] so sánh ba mô hình — Random Forest Regressor, XGBoost Regressor và Polynomial Lasso Regression — trong việc dự đoán giá vàng (biến mục tiêu GLD ETF) dựa trên các chỉ số tài chính S&P 500 (SPX), giá dầu thô ETF (USO), giá bạc ETF (SLV), và tỷ giá EUR/USD. Kết quả cho thấy XGBoost đạt R² ≈ 0,98 và RMSE thấp nhất, vượt trội so với hai mô hình còn lại. Nghiên cứu khẳng định XGBoost đủ mạnh để nắm bắt các xu hướng phi tuyến trong chuỗi thời gian tài chính.

**Nghiên cứu của Chrisstianto et al. (2026)** [^chrisstianto2026] tiếp cận bài toán dự đoán giá vàng như một bài toán phân loại nhị phân — dự đoán hướng tăng/giảm của giá vàng ngày hôm sau thay vì dự đoán giá trị tuyệt đối. Nhóm sử dụng dữ liệu giá vàng Indonesia và áp dụng feature engineering với log-return, tỷ số trung bình động và độ biến động ngắn hạn. Ba mô hình phân loại — Naïve Bayes, Logistic Regression và Support Vector Machine — được đánh giá bằng Accuracy, F1-score, MCC và ROC AUC. Kết quả: Logistic Regression đạt hiệu năng tốt nhất, tiếp theo là SVM, trong khi Naïve Bayes bị hạn chế bởi giả thiết độc lập giữa các đặc trưng. Nghiên cứu minh chứng rằng feature engineering phù hợp cho phép ngay cả những mô hình đơn giản cũng đạt được khả năng dự đoán hướng giá khả quan.

### 1.2.3. Học sâu — LSTM và các biến thể

Sự ra đời của mạng *Long Short-Term Memory* (LSTM) — được đề xuất lần đầu bởi Hochreiter & Schmidhuber (1997) [^lstm1997] — đã tạo ra cuộc cách mạng trong dự báo chuỗi thời gian tài chính. LSTM giải quyết vấn đề *vanishing gradient* của RNN truyền thống thông qua cơ chế cổng bộ nhớ, cho phép mô hình học và lưu giữ các phụ thuộc dài hạn (*long-term dependencies*).

**Nghiên cứu của Vidya & Hari (2020)** [^vidya2020] là một trong những công trình đầu tiên áp dụng LSTM thuần túy cho bài toán dự đoán giá vàng. Sử dụng bộ dữ liệu 10.850 ngày giao dịch (từ tháng 1/1979 đến tháng 7/2020) lấy từ World Gold Council, nhóm xây dựng mô hình LSTM với optimizer Adam và đánh giá bằng RMSE. Kết quả cho thấy RMSE = 7,385 trên tập kiểm tra, với đầu ra dự đoán bám sát đường giá thực tế. Nghiên cứu khẳng định LSTM vượt trội so với các phương pháp truyền thống như ARIMA, SVR, CNN đơn lẻ và hồi quy sâu.

**Nghiên cứu của Taghipour et al. (2025)** [^taghipour2025] đề xuất kiến trúc LSTM–MLP kết hợp tối ưu hóa siêu tham số bằng thuật toán *Gray Wolf Optimizer* (GWO). Hệ thống gồm hai mạng LSTM độc lập: LSTM ngắn hạn (*daily*) học từ dữ liệu kỹ thuật (giá vàng, DXY, Dow Jones, dầu thô, khối lượng giao dịch) và LSTM dài hạn (*monthly*) học từ dữ liệu kinh tế vĩ mô (GDP, CPI, PPI, tỷ lệ thất nghiệp, lạm phát). Hai LSTM được kết hợp qua một mạng MLP để tạo ra dự báo cuối cùng. Trên bộ dữ liệu 2010–2021, mô hình đạt MAE = 0,21 USD/ngày và MAE = 22,23 USD/tháng — kết quả nổi bật về độ chính xác tuyệt đối. Hơn nữa, nhóm thiết kế một chiến lược giao dịch đơn giản dựa trên dự báo và đạt lợi suất ~171% trong 3 tháng thử nghiệm thực tế.

### 1.2.4. Mô hình lai và tích hợp đa nguồn thông tin

Xu hướng nghiên cứu gần đây tập trung vào việc kết hợp (*hybrid*) nhiều kiến trúc và tích hợp dữ liệu từ nhiều nguồn, đặc biệt là phân tích cảm xúc từ tin tức (*news sentiment analysis*).

**Nghiên cứu của Amini & Kalantari (2024)** [^amini2024] đề xuất mô hình CNN–BiLSTM với *Grid Search* tự động điều chỉnh siêu tham số. Trong kiến trúc này, CNN đóng vai trò trích xuất đặc trưng cục bộ từ chuỗi giá, còn BiLSTM xử lý phụ thuộc theo cả hai chiều thời gian. Trên bộ dữ liệu 44 năm (1978–2021), mô hình đạt R² và RMSE vượt trội so với các baseline như LSTM đơn lẻ, CNN–LSTM và Stacked LSTM. Nhóm cũng thực hiện phân tích độ nhạy (*sensitivity analysis*) trên các siêu tham số look-back, learning rate và batch size.

**Nghiên cứu của Saravanan et al. (2026)** [^saravanan2026] phát triển tiếp hướng CNN–BiLSTM bằng cách thay thế Grid Search bằng *Bayesian Optimization* để điều chỉnh siêu tham số tự động và hiệu quả hơn. CNN đa tỉ lệ (*multi-scale CNN*) trích xuất đặc trưng thời gian ở nhiều độ phân giải khác nhau, trong khi BiLSTM nắm bắt phụ thuộc hai chiều. Bayesian Optimization xác định tối ưu các siêu tham số như độ sâu mạng, kích thước kernel, learning rate và độ dài cửa sổ chuỗi. Kết quả thực nghiệm cho thấy mô hình đạt sai số thấp hơn đáng kể so với các phương pháp tham chiếu.

**Nghiên cứu của Arnold et al. (2026)** [^arnold2026] đề xuất mô hình đa phương thức (*multi-modal*) kết hợp CNN, LSTM và cơ chế Attention, đồng thời tích hợp phân tích cảm xúc từ tin tức tài chính. Kiến trúc này sử dụng Attention tự thích nghi để xác định động trọng số cho từng luồng thông tin (kỹ thuật, cơ bản và cảm xúc) tùy theo điều kiện thị trường. Nhóm triển khai demo thời gian thực qua giao diện Streamlit và tích hợp SHAP để giải thích quá trình dự báo. Kết quả: RMSE giảm 4,5% và R² tăng 6,8% so với các mô hình ensemble truyền thống.

**Nghiên cứu của Wahed et al. (2026)** [^tfa2026] đề xuất kiến trúc TFA-Net (*Temporal-Fusion Attention Network*) kết hợp LSTM, Random Forest và Attention, với dữ liệu cảm xúc được trích xuất từ bài đăng mạng xã hội tài chính qua mô hình FinBERT. Luồng LSTM học phụ thuộc thời gian trong dữ liệu giá lịch sử, luồng Random Forest mô hình hóa tương tác phi tuyến giữa các chỉ số kinh tế vĩ mô, và cơ chế Attention Fusion điều chỉnh động trọng số đóng góp của từng luồng. Trên dữ liệu giao dịch từ tháng 1/2024 đến tháng 10/2025 — giai đoạn giá vàng tăng mạnh nhất lịch sử — TFA-Net đạt MAPE = 1,2%, vượt trội so với LSTM và Random Forest đơn lẻ.

**Nghiên cứu của Daniati et al. (2025)** [^daniati2025] tích hợp phân tích cảm xúc tiếng Indonesia qua IndoBERT vào mô hình LSTM để dự đoán giá vàng. Điểm đặc biệt là nhóm sử dụng chiến lược trễ cảm xúc (*lagged sentiment*) — tức là cảm xúc tại thời điểm t-2 được dùng để dự đoán giá tại t. Kết quả: LSTM với cảm xúc lag-2 đạt MAPE = 1,51% và RMSE = 60,92 USD/troy ounce, cải thiện đáng kể so với LSTM thuần túy (MAPE = 1,91%, RMSE = 81,83 USD), và vượt xa các baseline ARIMA (MAPE = 11,9%) và KNN (MAPE = 13,61%).

**Nghiên cứu của Tarigan et al. (2026)** [^comparative2026] cung cấp một đánh giá toàn diện và có hệ thống nhất trong số các nghiên cứu được khảo sát. Nhóm so sánh năm mô hình — ARIMAX, Prophet, LSTM, XGBoost và Ensemble (LSTM+XGBoost) — trong cùng một khung thực nghiệm chuẩn hóa, sử dụng dữ liệu đa biến (giá vàng + CPI + S&P 500 + dầu thô + lợi suất thị trường) và chiến lược *rolling-origin cross-validation* với chân trời dự báo cố định 730 ngày. Kết quả: LSTM đạt MAE, RMSE, MAPE, SMAPE thấp nhất trong số các mô hình đơn lẻ; mô hình ensemble mang lại cải thiện nhỏ nhưng nhất quán. SHAP-based interpretability analysis cho thấy các đặc trưng quan trọng nhất là giá vàng trễ ngắn hạn, lạm phát và lãi suất dài hạn.

### 1.2.5. Tổng hợp và đánh giá các nghiên cứu trước

Bảng 1.1 tổng hợp các đặc điểm chính của các nghiên cứu được khảo sát:

| Nghiên cứu | Năm | Mô hình chính | Dữ liệu đầu vào | Metric tốt nhất | Hạn chế |
|------------|-----|---------------|-----------------|-----------------|---------|
| Vidya & Hari [^vidya2020] | 2020 | LSTM | Giá vàng lịch sử | RMSE = 7,385 | Chỉ dùng giá vàng, không có đặc trưng bên ngoài |
| Amini & Kalantari [^amini2024] | 2024 | CNN-BiLSTM + Grid Search | Giá vàng lịch sử | R² cao, RMSE thấp | Không tích hợp đặc trưng vĩ mô |
| Taghipour et al. [^taghipour2025] | 2025 | LSTM–MLP + GWO | Kỹ thuật + Vĩ mô | MAE = 0,21 USD/ngày | Offline, không thích nghi theo thời gian |
| Daniati et al. [^daniati2025] | 2025 | LSTM + IndoBERT | Giá vàng + Sentiment | MAPE = 1,51% | Dataset ngắn (9 tháng), chỉ tiếng Indonesia |
| Arnold et al. [^arnold2026] | 2026 | LSTM–CNN–Attention + Sentiment | Đa nguồn | RMSE giảm 4,5% | Phức tạp về kiến trúc |
| Saravanan et al. [^saravanan2026] | 2026 | CNN-BiLSTM + Bayesian Opt. | Giá vàng lịch sử | Sai số thấp | Chưa thử nghiệm trên dữ liệu đa biến |
| Wahed et al. [^tfa2026] | 2026 | TFA-Net (LSTM+RF+Attention) | Giá + Vĩ mô + Sentiment | MAPE = 1,2% | Chưa xử lý concept drift |
| Tarigan et al. [^comparative2026] | 2026 | LSTM, XGBoost, Ensemble | Đa biến vĩ mô | LSTM tốt nhất | Offline, thiếu cơ chế cập nhật liên tục |
| Vinora et al. [^vinora2026] | 2026 | XGBoost, RF, Lasso | GLD, SPX, USO, SLV, EUR/USD | R² ≈ 0,98 | Phụ thuộc dữ liệu tài sản liên quan |
| Chrisstianto et al. [^chrisstianto2026] | 2026 | LR, SVM, Naïve Bayes | Giá vàng Indonesia | LR tốt nhất | Chỉ phân loại hướng, không dự đoán lợi suất |

**Nhận xét chung:** Qua khảo sát, có thể thấy xu hướng nghiên cứu ngày càng chuyển từ mô hình đơn sang mô hình lai đa kiến trúc và tích hợp đa nguồn thông tin. Độ chính xác dự báo đã được cải thiện đáng kể, đặc biệt khi tích hợp cảm xúc thị trường. Tuy nhiên, tất cả các nghiên cứu trên đều có một điểm chung: mô hình được huấn luyện *ngoại tuyến* trên bộ dữ liệu tĩnh và không có cơ chế tự động thích nghi khi điều kiện thị trường thay đổi.

---

## 1.3. Các khoảng trống nghiên cứu

Từ tổng quan các công trình hiện có, đồ án xác định hai khoảng trống nghiên cứu chính:

### 1.3.1. Thiếu thực nghiệm đối chiếu có hệ thống giữa các chiến lược huấn luyện thích nghi

Phần lớn các nghiên cứu trước đây — dù sử dụng ML hay DL — đều tập trung vào chiến lược huấn luyện *offline* truyền thống: huấn luyện một lần trên toàn bộ dữ liệu lịch sử, sau đó đánh giá trên tập kiểm tra cố định. Chưa có công trình nào thực hiện đánh giá toàn diện và có hệ thống qua đầy đủ ba kiến trúc chiến lược huấn luyện trên *cùng một bộ dữ liệu giá vàng chuẩn hóa*:

1. Huấn luyện ngoại tuyến truyền thống (*Offline Learning*)
2. Học trực tuyến thuần túy (*Pure Online Learning*)
3. Học trực tuyến kết hợp học liên tục (*Online + Continual Learning*)

Khoảng trống này đặc biệt quan trọng trong bối cảnh ứng dụng thực tế, khi mô hình cần vận hành liên tục và cập nhật theo thời gian thực.

### 1.3.2. Thiếu tính minh bạch và khả năng giải thích động theo biến động thị trường

Các mô hình dự báo giá vàng hiện tại thường dừng lại ở việc xuất ra giá trị dự đoán như một hộp đen. Dù một số nghiên cứu như Tarigan et al. (2026) [^comparative2026] và Arnold et al. (2026) [^arnold2026] đã tích hợp SHAP để phân tích tầm quan trọng đặc trưng (*feature importance*), nhưng vẫn còn hai hạn chế:

- **Giải thích ở mức đặc trưng** (feature-level): SHAP cho biết đặc trưng nào đóng góp bao nhiêu vào dự đoán, nhưng không trả lời được câu hỏi mà nhà đầu tư thực sự quan tâm: *"Thị trường hiện tại đang ở trạng thái gì?"*
- **Thiếu theo dõi drift trong giải thích** (*Explanation Drift*): Không có cơ chế phát hiện khi mô hình thay đổi cách nó sử dụng các đặc trưng theo thời gian — điều có thể báo hiệu sự thay đổi regime thị trường.

---

## 1.4. Đề xuất bài toán và hướng giải quyết

### 1.4.1. Phát biểu bài toán

Dựa trên phân tích các nghiên cứu liên quan và những khoảng trống đã chỉ ra, đồ án đề xuất nghiên cứu ứng dụng **Online Continual Learning kết hợp Context-Level Explainable AI** trong dự đoán giá vàng thế giới.

**Biến mục tiêu:** Log lợi suất của giá vàng ngày hôm sau:

$$r_t = \ln\left(\frac{P_t}{P_{t-1}}\right)$$

Trong đó:
- $r_t$: Log lợi suất tại thời điểm $t$
- $P_t$: Giá vàng tại thời điểm hiện tại $t$
- $P_{t-1}$: Giá vàng tại thời điểm liền trước $t-1$

**Lý do chọn log lợi suất thay vì giá tuyệt đối:**

1. *Tính dừng tốt hơn*: Log lợi suất có phương sai ổn định hơn so với chuỗi giá tuyệt đối, thuận lợi cho các mô hình học máy.
2. *Cộng được theo thời gian*: Log return có tính chất cộng (*additive*), thuận tiện cho tổng hợp lợi suất nhiều kỳ.
3. *Loại bỏ xu hướng bậc một*: Chuyển đổi sang log return loại bỏ xu hướng tăng bậc một của chuỗi giá, giúp mô hình tập trung vào học các quy luật biến động tương đối.
4. *Tương thích với thực hành tài chính*: Lợi suất là đơn vị phân tích tiêu chuẩn trong tài chính định lượng và quản lý rủi ro.

**Các mô hình thử nghiệm:** SGD Regressor, Passive Aggressive Regressor, Adaptive Random Forest (ARF) và Stochastic Gradient Boosting Regressor (SGBR) được huấn luyện theo ba chiến lược: Offline, Online Learning và Online + Continual Learning.

### 1.4.2. Pipeline giải quyết tổng thể

Hệ thống được thiết kế theo kiến trúc 6 lớp từ dữ liệu thô đến đầu ra giải thích được:

```
[1] Data Layer         → Thu thập & lưu trữ dữ liệu thị trường theo thời gian thực
         ↓
[2] Feature Engineering → Trích xuất đặc trưng kỹ thuật + vĩ mô + cảm xúc/địa chính trị
         ↓
[3] Prediction Model   → Mô hình ML/Online được huấn luyện theo 3 chiến lược
         ↓
[4] XAI Layer (SHAP)   → Tính toán đóng góp của từng đặc trưng (SHAP values)
         ↓
[5] Context Engine     → Ánh xạ SHAP → Market Concepts (USD Weakness, Safe-Haven, v.v.)
         ↓
[6] AI Agent (LLM)     → Tổng hợp Explanation Object → Câu trả lời ngôn ngữ tự nhiên
```

Điểm khác biệt so với các nghiên cứu trước là lớp **Context Engine** (lớp 5): thay vì chỉ hiển thị SHAP values ở mức đặc trưng thô, hệ thống gom nhóm các đặc trưng liên quan thành các *market concepts* có ngữ nghĩa (*USD Weakness*, *Safe-Haven Demand*, *Real Yield Pressure*, *Market Momentum*, v.v.) và tính điểm đóng góp cho từng concept. Điều này cho phép người dùng hiểu trạng thái thị trường hiện tại theo ngôn ngữ của chuyên gia tài chính, thay vì phải tự diễn giải một danh sách SHAP values thuần túy kỹ thuật.

---

## 1.5. Kết luận chương

Chương 1 đã trình bày bối cảnh bài toán dự đoán giá vàng trong điều kiện thị trường biến động mạnh, khảo sát tổng quan 10 công trình nghiên cứu tiêu biểu từ 2020 đến 2026, và chỉ ra hai khoảng trống nghiên cứu còn tồn tại: (1) thiếu thực nghiệm đối chiếu có hệ thống giữa ba chiến lược huấn luyện thích nghi trên dữ liệu giá vàng; (2) thiếu cơ chế giải thích động ở mức khái niệm thị trường. Từ đó, chương đề xuất bài toán dự báo log lợi suất giá vàng với kiến trúc pipeline tích hợp Online Continual Learning và Context-Level XAI như hướng giải quyết chính của đồ án.

---

## Danh sách tài liệu tham khảo Chương 1

[^tfa2026]: Wahed, M. A., Bashabsheh, M., & Alzubi, M. (2026). *Deep Learning Framework for Gold Price Forecasting Integrating Market Sentiment (TFA-Net)*. IEEE DTISD 2026. DOI: 10.1109/DTISD69661.2026.11668201

[^comparative2026]: Tarigan, D. F. P., Muharram, D. T., Anisa, N., Wildan, M., & Limantara, N. (2026). *A Comparative Study of Statistical, Machine Learning, and Deep Learning Models for Multivariate Gold Price Forecasting*. IEEE IRASET 2026. DOI: 10.1109/IRASET68627.2026.11538489

[^vidya2020]: Vidya, G. S., & Hari, V. S. (2020). *Gold Price Prediction and Modelling using Deep Learning Techniques*. IEEE RAICS 2020. DOI: 10.1109/RAICS51191.2020.9332471

[^amini2024]: Amini, A., & Kalantari, R. (2024). *Gold price prediction by a CNN-Bi-LSTM model along with automatic parameter tuning*. PLoS ONE 19(3): e0298426. DOI: 10.1371/journal.pone.0298426

[^taghipour2025]: Taghipour, H., Rezaee, A., & Hajati, F. (2025). *Gold Price Prediction Using Long Short-Term Memory and Multi-Layer Perceptron with Gray Wolf Optimizer*. arXiv:2512.22606

[^daniati2025]: Daniati, T., Gunawan, P. H., & Indwiarti. (2025). *Gold Price Prediction With Integrated News Sentiment Analysis Using Long Short-Term Memory (LSTM)*. IEEE BTS-I2C 2025. DOI: 10.1109/BTS-I2C67944.2025.11399462

[^arnold2026]: Arnold, J., Abinesh, F. D., Reethiga, M., & Genitha, C. H. (2026). *Multi-Modal Hybrid Attention-based LSTM-CNN Framework for Real-Time Gold Price Forecasting*. IEEE ICCNCT 2026. DOI: 10.1109/ICCNCT68477.2026.11590615

[^saravanan2026]: Saravanan, T., Balamurugan, A. G., Gomathi, N., Umadevi, V., & Edward John, J. P. (2026). *A CNN-BiLSTM Hybrid Model with Bayesian-Optimized Hyperparameters for Improved Gold Price Prediction*. IEEE TQCEBT 2026. DOI: 10.1109/TQCEBT67648.2026.11681530

[^vinora2026]: Vinora, A., Mubeena Fatima, S., & Muthumalar, G. (2026). *Gold Price Prediction Using Machine Learning*. IEEE ICSES 2026. DOI: 10.1109/ICSES66558.2026.11479072

[^chrisstianto2026]: Chrisstianto, C., Setiyanto, J. M., Sjarif, R. U., Ainurrafik, M. R., & Permai, S. D. (2026). *Binary Classification for Next-Day Gold Price Movements Using Machine Learning*. IEEE SIML 2026. DOI: 10.1109/SIML69834.2026.11621237

[^lstm1997]: Hochreiter, S., & Schmidhuber, J. (1997). *Long Short-Term Memory*. Neural Computation, 9(8), 1735-1780. DOI: 10.1162/neco.1997.9.8.1735

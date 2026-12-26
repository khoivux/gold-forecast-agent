# LỜI MỞ ĐẦU

## 1. Lý do chọn đề tài

Trong vài năm trở lại đây, giá vàng thế giới và trong nước liên tục ghi nhận những nhịp tăng giảm mạnh và khó lường. Từ mức khoảng 1.800 USD/troy ounce vào đầu năm 2023, giá vàng thế giới đã vượt đỉnh lịch sử 3.000 USD/troy ounce vào đầu năm 2025 rồi tiếp tục leo lên trên 3.900 USD/troy ounce vào giữa năm 2025 — tăng gần 92,9% chỉ trong vòng 22 tháng [^tfa2026]. Sự biến động mạnh mẽ này phản ánh tác động đan xen của nhiều yếu tố: lạm phát toàn cầu leo thang, chính sách điều hành lãi suất của Cục Dự trữ Liên bang Mỹ (Fed), biến động tỷ giá đồng USD, và căng thẳng địa chính trị kéo dài từ xung đột Nga – Ukraine đến các điểm nóng ở Trung Đông. Với vai trò kép là kênh trú ẩn an toàn (*safe-haven asset*) và công cụ phòng hộ lạm phát (*inflation hedge*), vàng thu hút sự chú ý đặc biệt từ cả nhà đầu tư cá nhân lẫn các tổ chức tài chính, ngân hàng trung ương và quỹ đầu tư [^comparative2026].

Tuy nhiên, việc đưa ra quyết định giao dịch vàng dựa trên cảm tính hay phân tích truyền thống tiềm ẩn nhiều rủi ro. Giá vàng là chuỗi thời gian phi tuyến (*nonlinear*), phi dừng (*non-stationary*) với nhiều chế độ biến động thay đổi theo chu kỳ kinh tế-địa chính trị, khiến các mô hình thống kê tuyến tính cổ điển như ARIMA, GARCH không thể nắm bắt đầy đủ động lực thực sự của thị trường [^comparative2026].

Các mô hình dự báo học máy và học sâu thế hệ hiện tại — dù đã vượt trội so với phương pháp thống kê truyền thống [^vidya2020][^amini2024][^tfa2026] — vẫn bộc lộ ba hạn chế lớn trong môi trường vận hành thực tế:

**Thứ nhất**, các mô hình được huấn luyện *ngoại tuyến* (*offline*) trên bộ dữ liệu tĩnh. Khi thị trường xuất hiện những biến động mới — chẳng hạn giai đoạn căng thẳng thương mại Mỹ–Trung năm 2025 khiến giá vàng tăng đột biến — mô hình không thể tự cập nhật và nhanh chóng mất đi tính đại diện cho điều kiện thị trường hiện tại.

**Thứ hai**, nếu chỉ cập nhật cục bộ theo từng điểm dữ liệu ngắn hạn, mô hình dễ rơi vào hiện tượng *catastrophic forgetting* — làm mất đi các quy luật chu kỳ dài hạn đã được học trước đó, chẳng hạn hành vi "flight-to-safety" trong các giai đoạn địa chính trị bất ổn kéo dài.

**Thứ ba**, các mô hình hiện tại vận hành như một *hộp đen* (*black box*): chỉ đưa ra con số dự đoán mà không làm rõ nguyên nhân hay mức độ tác động của từng yếu tố thị trường. Điều này khiến nhà đầu tư khó kiểm chứng kết quả, thiếu cơ sở để tin vào mô hình khi ra quyết định, và cũng hạn chế khả năng phát hiện sớm khi hành vi dự đoán của mô hình thay đổi theo regime thị trường.

Song song với nhu cầu đó, sự phát triển mạnh mẽ của trí tuệ nhân tạo đã mở ra những hướng tiếp cận mới thông qua sự kết hợp giữa **học trực tuyến** (*Online Learning*), **học liên tục** (*Continual Learning*) và **trí tuệ nhân tạo có thể giải thích** (*Explainable AI — XAI*). Trong khi Online Learning cho phép mô hình tiếp nhận dữ liệu phiên giao dịch mới ngay khi xuất hiện với độ trễ thấp, thì các kỹ thuật Continual Learning giúp mô hình tích lũy tri thức mới mà vẫn bảo toàn các quy luật dài hạn qua nhiều chu kỳ thị trường. Đồng thời, các phương pháp XAI — đặc biệt là SHAP (*SHapley Additive exPlanations*) — giúp bóc tách và định lượng mức độ đóng góp của từng đặc trưng tới kết quả dự báo tại mỗi thời điểm, biến mô hình từ hộp đen thành công cụ hỗ trợ ra quyết định minh bạch và trực quan.

---

[^tfa2026]: Wahed, M. A., Bashabsheh, M., & Alzubi, M. (2026). *Deep Learning Framework for Gold Price Forecasting Integrating Market Sentiment (TFA-Net)*. IEEE DTISD 2026. DOI: 10.1109/DTISD69661.2026.11668201  
[^comparative2026]: Tarigan, D. F. P., et al. (2026). *A Comparative Study of Statistical, Machine Learning, and Deep Learning Models for Multivariate Gold Price Forecasting*. IEEE IRASET 2026. DOI: 10.1109/IRASET68627.2026.11538489  
[^vidya2020]: Vidya, G. S., & Hari, V. S. (2020). *Gold Price Prediction and Modelling using Deep Learning Techniques*. IEEE RAICS 2020. DOI: 10.1109/RAICS51191.2020.9332471  
[^amini2024]: Amini, A., & Kalantari, R. (2024). *Gold price prediction by a CNN-Bi-LSTM model along with automatic parameter tuning*. PLoS ONE 19(3): e0298426. DOI: 10.1371/journal.pone.0298426

---

## 2. Mục tiêu và phạm vi nghiên cứu

Mục tiêu chính của đồ án là khảo sát, xây dựng và đánh giá hiệu quả của các phương pháp học máy thích nghi liên tục và trí tuệ nhân tạo có thể giải thích trong việc dự báo biến động giá vàng. Cụ thể, nghiên cứu hướng tới bốn mục tiêu sau:

**Mục tiêu 1 — Xây dựng bộ dữ liệu tích hợp:** Thu thập và tiền xử lý dữ liệu từ các nguồn công khai để xây dựng bộ dữ liệu giá vàng hoàn chỉnh, bao gồm chuỗi giá lịch sử kết hợp các đặc trưng trễ, chỉ báo kỹ thuật và thông tin bối cảnh thị trường (vĩ mô, tâm lý, địa chính trị) phục vụ bài toán dự báo.

**Mục tiêu 2 — Thử nghiệm đa chiến lược huấn luyện:** Thiết kế và thử nghiệm thực nghiệm có hệ thống các chiến lược huấn luyện gồm huấn luyện ngoại tuyến truyền thống (*Offline*), học trực tuyến (*Online Learning*) và học trực tuyến kết hợp học liên tục (*Online + Continual Learning*) trên các mô hình SGD Regressor, Passive Aggressive, Adaptive Random Forest (ARF) và Stochastic Gradient Boosting Regressor (SGBR), nhằm đánh giá khả năng thích nghi với *concept drift* và hạn chế hiện tượng quên tri thức dài hạn.

**Mục tiêu 3 — Phân tích sự đánh đổi độ chính xác–chi phí cập nhật:** Xác định phương pháp tối ưu cân bằng giữa độ chính xác dự báo và thời gian/chi phí cập nhật mô hình khi dữ liệu mới liên tục chảy vào, đảm bảo tính khả thi trong kịch bản theo dõi và cập nhật thường xuyên theo thời gian thực.

**Mục tiêu 4 — Tích hợp XAI và Context Engine:** Tích hợp các kỹ thuật XAI để bóc tách mức độ đóng góp của từng đặc trưng tới kết quả dự báo, đồng thời xây dựng *Context Engine* ánh xạ các giá trị SHAP thành các khái niệm thị trường có ngữ nghĩa (*market concepts*) nhằm nâng cao tính minh bạch và hỗ trợ ra quyết định đầu tư.

**Phạm vi nghiên cứu** tập trung vào dự đoán *log lợi suất* của giá vàng quốc tế (XAU/USD) theo ngày. Nghiên cứu không bao gồm giá vàng trong nước (SJC), không dự đoán trực tiếp mức giá tuyệt đối, và không xây dựng hệ thống giao dịch tự động (*automated trading system*). Phạm vi dữ liệu bao gồm giá vàng lịch sử kết hợp với các chỉ số vĩ mô (DXY, lợi suất trái phiếu Mỹ 10Y, VIX, S&P 500, giá dầu) và chỉ số rủi ro địa chính trị (GPR Index).

---

## 3. Tóm tắt nội dung đồ án

Đồ án được cấu trúc thành ba chương chính:

**Chương 1: Tổng quan về bài toán dự đoán giá vàng** trình bày bối cảnh biến động thị trường vàng và những thách thức đặt ra cho bài toán dự báo, tổng quan các nghiên cứu trước đây từ góc độ mô hình và phương pháp, từ đó chỉ ra các khoảng trống nghiên cứu và đề xuất hướng giải quyết của đồ án.

**Chương 2: Cơ sở lý thuyết và các thuật toán sử dụng** trình bày nền tảng lý thuyết phục vụ nghiên cứu, bao gồm: các mô hình học máy hồi quy và cây quyết định, nguyên lý học trực tuyến đối chiếu với học ngoại tuyến truyền thống, kỹ thuật học liên tục xử lý *concept drift*, và các phương pháp XAI — đặc biệt là SHAP và kiến trúc *Context Engine*.

**Chương 3: Xây dựng hệ thống và đánh giá thực nghiệm** trình bày quy trình thu thập và chuẩn hóa bộ dữ liệu, thiết lập kịch bản thử nghiệm, kết quả đánh giá so sánh giữa ba chiến lược huấn luyện, phân tích giải thích mô hình bằng XAI và Context Engine, cùng với giao diện demo trực quan hóa kết quả dự báo.


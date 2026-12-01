**(format lại đồ án để sau vì việc này nhanh chắc mất tầm 1 ngày là format xong thôi, nhớ note lại reference nhé. Để dễ dàng thao tác hơn:)**

**Phần 1\. Nội dung hình thức của DATN**

1. Trang bìa (2 trang)  
     
2. Lời cảm ơn (1 trang)

Trước hết, chúng em xin gửi lời cảm ơn sâu sắc các thầy cô giáo Học viện Công nghệ Bưu chính Viễn thông, đặc biệt là các thầy, cô trong Khoa Công nghệ thông tin 1, những người đã truyền đạt cho chúng em rất nhiều kiến thức, kinh nghiệm quý báu trong hơn 4 năm qua. Chúng em xin chân thành cảm ơn ThS. Nguyễn Quang Huy, người đã tận tình hướng dẫn chúng em trong suốt quá trình nghiên cứu đồ án tốt nghiệp. Nhờ sự chỉ dẫn của thầy, chúng em không chỉ hoàn thành đồ án mà còn học hỏi được nhiều kiến thức. Những kiến thức này giúp chúng em mở rộng hiểu biết về ngành Công nghệ thông tin và định hướng rõ ràng hơn cho việc phát triển bản thân và nghề nghiệp trong tương lai. Trong quá trình thực hiện đồ án tốt nghiệp, chúng em đã nỗ lực, cố gắng hết mình để hoàn thành nghiên cứu và báo cáo một cách tốt nhất. Tuy nhiên, chúng em nhận thức rằng vẫn có thể có những thiếu sót nhất định. Chúng em rất mong nhận được sự đóng góp ý kiến từ các thầy cô để giúp đề tài của chúng em được hoàn thiện hơn. Một lần nữa, chúng em xin chân thành cảm ơn\!

3. Trang nhận xét và cho điểm của GVHD \+ GV phản biện (2 trang)

4. Mục lục  
5. Danh mục từ viết tắt  
6. Danh mục hình ảnh  
7. Danh mục bảng biểu

8. Lời mở đầu  
> > > * Lý do chọn đề tài

Trong vài năm trở lại đây, giá vàng thế giới và trong nước liên tục ghi nhận những nhịp tăng giảm mạnh và khó lường do tác động đan xen của lạm phát, chính sách điều hành lãi suất của các ngân hàng trung ương Mỹ, biến động tỷ giá và căng thẳng địa chính trị toàn cầu, đặc biệt là xung đột Nga – Ukraine và Mỹ \- Iran.  Vàng không chỉ là kênh trú ẩn an toàn nhờ tính thanh khoản cao và khả năng bảo toàn giá trị trước việc đồng tiền mất giá mà còn là tài sản được nhà đầu tư cá nhân lẫn tổ chức theo dõi sát sao từng ngày. Tuy nhiên, việc đưa ra quyết định giao dịch dựa trên cảm tính hoặc các phương pháp phân tích truyền thống tiềm ẩn nhiều rủi ro do giá vàng biến động liên tục và chịu chi phối bởi nhiều yếu tố phức tạp và thường xuyên thay đổi quy luật vận động theo từng giai đoạn kinh tế. Từ đó, nhu cầu về các công cụ phân tích và dự báo xu hướng giá theo thời gian thực trở nên vô cùng cấp thiết.

Các mô hình dự báo học máy truyền thống hiện nay thường bộc lộ ba hạn chế lớn: thứ nhất là huấn luyện ngoại tuyến (offline) trên dữ liệu tĩnh nên nhanh chóng lỗi thời khi thị trường xuất hiện biến động mới; thứ hai là nếu chỉ cập nhật cục bộ theo từng điểm dữ liệu ngắn hạn, mô hình dễ rơi vào hiện tượng catastrophic forgetting, làm mất đi các quy luật chu kỳ dài hạn đã học trước đó; thứ ba là hoạt động theo cơ chế hộp đen, chỉ đưa ra con số dự đoán mà không làm rõ được nguyên nhân hay mức độ tác động của từng yếu tố thị trường, khiến nhà đầu tư khó kiểm chứng, phân vân và khó sẵn sàng tin vào kết quả đã dự đoán khi ra quyết định.

Song song với nhu cầu phân tích thị trường theo thời gian thực và minh bạch hóa quyết định đầu tư, sự phát triển mạnh mẽ của trí tuệ nhân tạo đã mở ra những hướng tiếp cận mới thông qua sự kết hợp giữa học trực tuyến (online learning), học liên tục (continual learning) và trí tuệ nhân tạo có thể giải thích (Explainable AI – XAI). Trong khi Online Learning cho phép mô hình tiếp nhận dữ liệu phiên giao dịch mới ngay khi xuất hiện với độ trễ thấp, thì các kỹ thuật Continual Learning giúp mô hình tích lũy tri thức mới mà vẫn bảo toàn được các quy luật dài hạn của thị trường qua nhiều chu kỳ biến động, tránh phải huấn luyện lại từ đầu. Đồng thời, các phương pháp XAI giúp bóc tách và định lượng mức độ đóng góp của từng đặc trưng tới kết quả dự báo tại mỗi thời điểm, biến mô hình từ hộp đen thành công cụ hỗ trợ ra quyết định minh bạch và trực quan.

> > > * Mục tiêu và phạm vi nghiên cứu 

Mục tiêu chính của đồ án này là khảo sát, xây dựng và đánh giá hiệu quả của các phương pháp học máy thích nghi liên tục và khả năng giải thích trong việc dự báo biến động giá vàng, cụ thể là lợi suất của giá vàng. Nghiên cứu hướng tới các mục tiêu sau:

Thứ nhất, thu thập và tiền xử lý dữ liệu từ các nguồn công khai trên mạng để xây dựng một bộ dữ liệu giá vàng hoàn chỉnh, bao gồm chuỗi giá lịch sử kết hợp các đặc trưng trễ, chỉ báo liên quan và thông tin bối cảnh thị trường phục vụ bài toán dự báo.

Thứ hai, thiết kế và thử nghiệm thực nghiệm các chiến lược huấn luyện gồm huấn luyện mô hình truyền thống (offline), học trực tuyến và học trực tuyến kết hợp học liên tục  trên các mô hình như SGD Regressor, Passive Aggressive, ARF và SGBR nhằm đánh giá khả năng thích nghi với concept drift và hạn chế hiện tượng quên tri thức dài hạn

Thứ ba, phân tích và tìm ra phương pháp tối ưu cân bằng giữa độ chính xác dự báo và thời gian/chi phí cập nhật mô hình khi dữ liệu mới chảy vào liên tục, đảm bảo tính khả thi trong kịch bản theo dõi và cập nhật thường xuyên.

Thứ tư, tích hợp các kỹ thuật trí tuệ nhân tạo có thể giải thích (XAI) để bóc tách và làm rõ mức độ đóng góp của từng đặc trưng tới kết quả dự báo, giúp người dùng kiểm chứng và tăng độ tin cậy cho các quyết định phân tích tài chính.

Phạm vi nghiên cứu tập trung vào việc thu thập dữ liệu giá vàng từ các nguồn công khai, xây dựng pipeline huấn luyện và đánh giá so sánh giữa các phương pháp học (Offline, Online, Online kết hợp Continual Learning) trên các mô hình SGD, Passive Aggressive, ARF và SGBR, đồng thời áp dụng XAI để giải thích kết quả dự báo và phân tích sự đánh đổi giữa độ chính xác và thời gian xử lý.

> > > * Tóm tắt nội dung đồ án

Đồ án được cấu trúc thành 3 chương chính:

Chương 1: Tổng quan về bài toán dự đoán giá vàng \- Trình bày tổng quan về bối cảnh biến động thị trường vàng, những thách thức và yêu cầu đặt ra cho bài toán dự báo tài chính, tổng quan các nghiên cứu và phương pháp tiếp cận trước đây, từ đó đề xuất bài toán và kiến trúc pipeline giải quyết tổng thể.

Chương 2: Cơ sở lý thuyết và các thuật toán sử dụng \- Trình bày chi tiết các nền tảng lý thuyết phục vụ nghiên cứu, bao gồm kỹ thuật trích xuất dữ liệu bối cảnh/tri thức, các mô hình học máy hồi quy và cây quyết định, nguyên lý học trực tuyến (Online Learning) đối chiếu với học ngoại tuyến truyền thống, kỹ thuật học liên tục (Continual Learning) xử lý concept drift, cùng các phương pháp trí tuệ nhân tạo có thể giải thích (Explainable AI – XAI).

Chương 3: Xây dựng hệ thống và đánh giá thực nghiệm \- Trình bày quy trình thu thập, phân tích và chuẩn hóa bộ dữ liệu giá vàng, thiết lập kịch bản thử nghiệm, kết quả đánh giá so sánh thực nghiệm giữa các chiến lược huấn luyện (Offline, Online và Online kết hợp Continual Learning) và phân tích giải thích mô hình bằng XAI, cùng với việc xây dựng ứng dụng demo trực quan hóa kết quả dự báo.

**Phần 2\. Các chương của DATN**

Chương 1: Tổng quan về bài toán dự đoán giá vàng

1. Tổng quan  
   1. Bối cảnh đặt ra vấn đề   
   2. Những thách thức trong việc giải quyết  
   3. Yêu cầu (phi chức năng đối với bài toán)  
2. Tổng quan tình hình nghiên cứu   
   1. Liệt kê các nghiên cứu trước đây  
   2. Đánh giá ưu/nhược điểm

Các phương pháp huấn luyện mô hình truyền thống tuy đảm bảo nguyên tắc tránh rò rỉ dữ liệu trong môi trường tĩnh, nhưng bộc lộ nhiều hạn chế lớn khi áp dụng cho chuỗi thời gian tài chính biến động liên tục như giá vàng:

Lãng phí dữ liệu gần thời điểm hiện tại khi chia train/test theo thời gian: Việc chia cố định (như 80% dữ liệu đầu cho train và 20% cuối cho test) khiến các mẫu ở giai đoạn test không bao giờ được đưa vào quá trình huấn luyện. Với giá vàng thay đổi từng ngày theo diễn biến kinh tế thực tế, mô hình thiếu dữ liệu sát thời điểm hiện tại sẽ suy giảm độ chính xác khi dự báo.

Nguy cơ rò rỉ dữ liệu tương lai khi dùng k-fold cross validation: Cơ chế chia và hoán đổi các fold trên dữ liệu chuỗi thời gian dễ khiến tập test nằm ở thời điểm trước tập train. Điều này làm mô hình vô tình nhìn thấy trước tương lai, khiến kết quả đánh giá thiếu tính khách quan trong thực tế.

Kém hiệu quả và thiếu tính đại diện ở phương pháp holdout định kỳ: Cách giữ cố định tập test (thường chiếm khoảng 20% dữ liệu) và huấn luyện lại theo từng chu kỳ thu thập mới gây lãng phí cả dữ liệu lẫn thời gian chờ giữa các kỳ cập nhật. Hơn nữa, một tập test duy nhất không thể đại diện cho mọi giai đoạn thị trường khi quy luật biến động giá vàng qua từng năm (chẳng hạn sự khác biệt giữa các chu kỳ biến động kinh tế – địa chính trị) liên tục dịch chuyển.

3. Các khoảng trống nghiên cứu hiện tại

Bên cạnh các hạn chế kỹ thuật của phương pháp học ngoại tuyến nêu trên, các công trình nghiên cứu hiện có trong lĩnh vực dự báo giá vàng vẫn tồn tại những khoảng trống quan trọng cần được giải quyết để đáp ứng nhu cầu vận hành thực tế:

Thứ nhất, thiếu các thực nghiệm đối chiếu có hệ thống giữa các chiến lược huấn luyện thích nghi: Phần lớn các nghiên cứu trước đây (cả ML và DL) chỉ tập trung huấn luyện mô hình offline. Chưa có nhiều công trình thực hiện trên phương pháp học trực tuyến cũng như đánh giá toàn diện sự chuyển dịch hiệu năng qua đầy đủ ba kiến trúc: từ huấn luyện mô hình truyền thống, học trực tuyến thuần túy, cho đến học trực tuyến kết hợp học liên tục trên cùng một bộ dữ liệu giá vàng chuẩn hóa.

Thứ hai, thiếu tính minh bạch và khả năng giải thích động theo biến động thị trường: Các mô hình dự báo giá vàng ứng dụng học máy thường dừng lại ở việc xuất ra giá trị dự đoán (mức giá hoặc lợi suất) như một hộp đen, thiếu tích hợp các cơ chế để bóc tách mức độ đóng góp của từng đặc trưng qua từng giai đoạn biến động, gây hạn chế về độ tin cậy cho người dùng khi hỗ trợ.

3. Đề xuất bài toán và hướng giải quyết  
   1. Bài toán lựa chọn (mục tiêu giải quyết, phương pháp thực hiện \+ giải thích)

Dựa trên phân tích các nghiên cứu liên quan và những khoảng trống đã chỉ ra, đồ án này đề xuất bài toán ứng dụng Online Continual Learning và Explainable AI trong dự đoán giá vàng, cụ thể hơn là dự đoán log lợi suất của giá vàng ngày hôm sau.

Mục tiêu dự đoán: log lợi suất của giá vàng, đại diện cho độ tăng/giảm của giá vàng hiện tại so với một thời điểm trong quá khứ. Log của lợi suất giá vàng được tính theo công thức sau:

Trong đó:

rt: Log lợi suất tại thời điểm t (theo ngày, giờ hoặc phiên giao dịch).

Pt: Giá vàng tại thời điểm hiện tại t

Pt-1: Giá vàng tại thời điểm trước đó t-1

ln(): Hàm logarit tự nhiên (cơ số e).

 

2. Mô tả một pipeline cơ bản  
4. Kết luận chương

Chương 2:  Cơ sở lý thuyết và các thuật toán sử dụng

1. Phần lý thuyết của Khôi (t nhớ có dùng KG hay gì đó thì ghi vào không thì thôi)  
2. Lý thuyết về các mô hình  
   1. Hồi quy  
   2. Cây   
3. Lý thuyết về Online learning  
   1. Đi kèm so sánh với ưu nhược điểm của train model offline  
4. Lý thuyết về Continual learning \+ concept drift  
5. Lý thuyết về XAI  (Long)  
6. Kết luận chương

Chương 3: Xây dựng hệ thống và đánh giá thực nghiệm 

1. Xây dựng bộ dữ liệu (Khôi)  
   1. Quy trình thu thập dữ liệu (nguồn dữ liệu,…)  
   2. Định nghĩa các thuộc tính của dữ liệu  
   3. Phân tích đặc trưng và thách thức của dữ liệu  
   4. Quy trình chuẩn hóa & xử lý dữ liệu (lưu ý nhớ nói về lưu trữ dữ liệu)  
   5. Phân chia dữ liệu  
2. Thiết lập kịch bản thử nghiệm (Khánh \+ Long)  
   1. Cấu hình phần cứng và phần mềm  
   2. Lựa chọn cấu hình thử nghiệm (các pipeline \+ siêu tham số)  
   3. Các metrics để đánh giá kết quả  
      1. Cho phần xây dựng mô hình dự đoán giá vàng   
      2. Cho phần XAI  
3. Kết quả thực nghiệm  
   1. Phần Online & Continual learning (kèm đánh giá)  
   2. Phần XAI  
   3. Kết luận về việc lựa chọn model  
4. Xây dựng ứng dụng demo   
   1. Luồng xử lý  
   2. Giao diện & trực quan hóa  
   3. Kết quả chạy thử nghiệm

Kết luận và hướng phát triển

1. Kết luận  
2. Hướng phát triển   
   1. Xây dựng bộ phát hiện concept drift chính xác hơn  
   2. Ứng dụng XAI trong chọn lọc feature cho bộ dữ liệu  
   3. Tìm kiếm các phương pháp sử dụng context thời sự trong dự đoán giá vàng

Tài liệu tham khảo


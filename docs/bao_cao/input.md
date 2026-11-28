---
loai_tai_lieu: Đồ án tốt nghiệp
khoa: Khoa Công nghệ thông tin 1
nganh: Công nghệ thông tin
de_tai: Ứng dụng Online Continual Learning và Explainable AI trong dự đoán giá vàng
giang_vien_huong_dan: ThS. Nguyễn Quang Huy
sinh_vien: "[Họ tên SV 1] – [Họ tên SV 2] – [Họ tên SV 3]"
ma_sinh_vien: "[Mã SV 1] – [Mã SV 2] – [Mã SV 3]"
lop: "[Lớp]"
khoa_hoc: "[2022 – 2027]"
he_dao_tao: Đại học chính quy
dia_diem: Hà Nội
thoi_gian: Tháng 12/2026
trang_nhan_xet: true
viet_tat:
  - [ADWIN, Adaptive Windowing – cửa sổ thích nghi phát hiện thay đổi]
  - [API, Application Programming Interface – giao diện lập trình ứng dụng]
  - [ARF, Adaptive Random Forest – rừng ngẫu nhiên thích nghi]
  - [CFTC, Commodity Futures Trading Commission – Ủy ban Giao dịch Hàng hóa Tương lai Mỹ]
  - [CL, Continual Learning – học liên tục]
  - [CSDL, Cơ sở dữ liệu]
  - [DA, Directional Accuracy – tỉ lệ dự báo đúng chiều]
  - [DM, Diebold–Mariano (kiểm định so sánh độ chính xác dự báo)]
  - [DXY, US Dollar Index – chỉ số sức mạnh đồng USD]
  - [EFFR, Effective Federal Funds Rate – lãi suất quỹ liên bang hiệu dụng]
  - [ETF, Exchange-Traded Fund – quỹ hoán đổi danh mục]
  - [FRED, Federal Reserve Economic Data]
  - [GPR, Geopolitical Risk Index – chỉ số rủi ro địa chính trị]
  - [KS, Kolmogorov–Smirnov (kiểm định hai mẫu)]
  - [LLM, Large Language Model – mô hình ngôn ngữ lớn]
  - [LSTM, Long Short-Term Memory]
  - [MAE, Mean Absolute Error – sai số tuyệt đối trung bình]
  - [MSE, Mean Squared Error – sai số bình phương trung bình]
  - [PA, Passive-Aggressive (thuật toán học trực tuyến)]
  - [PH, Page-Hinkley (bộ phát hiện thay đổi)]
  - [RMSE, Root Mean Squared Error – căn sai số bình phương trung bình]
  - [SGBR, Streaming Gradient Boosted Regression – hồi quy tăng cường gradient trên luồng]
  - [SGD, Stochastic Gradient Descent – hạ gradient ngẫu nhiên]
  - [SHAP, SHapley Additive exPlanations]
  - [XAI, Explainable Artificial Intelligence – trí tuệ nhân tạo có thể giải thích]
---

# Lời cam đoan {front}

Chúng em xin cam đoan đồ án tốt nghiệp với đề tài "Ứng dụng Online Continual Learning và Explainable AI trong dự đoán giá vàng" là công trình nghiên cứu của nhóm, được thực hiện dưới sự hướng dẫn của ThS. Nguyễn Quang Huy. Các số liệu, kết quả thực nghiệm trình bày trong đồ án là trung thực, được sinh ra từ mã nguồn và dữ liệu của nhóm; những nội dung tham khảo từ công trình khác đều được trích dẫn đầy đủ. Nếu có bất kỳ sai phạm nào, chúng em xin hoàn toàn chịu trách nhiệm.

>> Hà Nội, ngày …… tháng …… năm 2026
>> Nhóm sinh viên thực hiện
>> *(Ký và ghi rõ họ tên)*
>>
>> ==[Họ tên SV 1] – [Họ tên SV 2] – [Họ tên SV 3]==

# Lời cảm ơn {front}

Trước hết, chúng em xin gửi lời cảm ơn sâu sắc các thầy cô giáo Học viện Công nghệ Bưu chính Viễn thông, đặc biệt là các thầy, cô trong Khoa Công nghệ thông tin 1, những người đã truyền đạt cho chúng em rất nhiều kiến thức, kinh nghiệm quý báu trong hơn 4 năm qua. Chúng em xin chân thành cảm ơn ThS. Nguyễn Quang Huy, người đã tận tình hướng dẫn chúng em trong suốt quá trình nghiên cứu đồ án tốt nghiệp. Nhờ sự chỉ dẫn của thầy, chúng em không chỉ hoàn thành đồ án mà còn học hỏi được nhiều kiến thức. Những kiến thức này giúp chúng em mở rộng hiểu biết về ngành Công nghệ thông tin và định hướng rõ ràng hơn cho việc phát triển bản thân và nghề nghiệp trong tương lai.

Trong quá trình thực hiện đồ án tốt nghiệp, chúng em đã nỗ lực, cố gắng hết mình để hoàn thành nghiên cứu và báo cáo một cách tốt nhất. Tuy nhiên, chúng em nhận thức rằng vẫn có thể có những thiếu sót nhất định. Chúng em rất mong nhận được sự đóng góp ý kiến từ các thầy cô để giúp đề tài của chúng em được hoàn thiện hơn. Một lần nữa, chúng em xin chân thành cảm ơn!

>> Hà Nội, ngày …… tháng …… năm 2026
>> Nhóm sinh viên thực hiện

# Lời mở đầu {-}

## Lý do chọn đề tài

Trong vài năm trở lại đây, giá vàng thế giới và trong nước liên tục ghi nhận những nhịp tăng giảm mạnh và khó lường do tác động đan xen của lạm phát, chính sách điều hành lãi suất của các ngân hàng trung ương, biến động tỷ giá và căng thẳng địa chính trị toàn cầu, đặc biệt là xung đột Nga – Ukraine và căng thẳng Mỹ – Iran. Chỉ trong giai đoạn từ đầu năm 2024 đến giữa năm 2025, giá vàng thế giới đã tăng khoảng 92,9% trong vòng 22 tháng [@wahed2026]. Vàng không chỉ là kênh trú ẩn an toàn nhờ tính thanh khoản cao và khả năng bảo toàn giá trị trước việc đồng tiền mất giá [@baur2010], mà còn là tài sản được nhà đầu tư cá nhân lẫn tổ chức theo dõi sát sao từng ngày. Tuy nhiên, việc đưa ra quyết định giao dịch dựa trên cảm tính hoặc các phương pháp phân tích truyền thống tiềm ẩn nhiều rủi ro do giá vàng biến động liên tục, chịu chi phối bởi nhiều yếu tố phức tạp và thường xuyên thay đổi quy luật vận động theo từng giai đoạn kinh tế. Từ đó, nhu cầu về các công cụ phân tích và dự báo xu hướng giá theo thời gian thực trở nên vô cùng cấp thiết.

Các mô hình dự báo học máy truyền thống hiện nay thường bộc lộ ba hạn chế lớn. Thứ nhất, mô hình được huấn luyện ngoại tuyến (offline) trên dữ liệu tĩnh nên nhanh chóng lỗi thời khi thị trường xuất hiện biến động mới. Thứ hai, nếu chỉ cập nhật cục bộ theo từng điểm dữ liệu ngắn hạn, mô hình dễ rơi vào hiện tượng quên thảm họa (*catastrophic forgetting*), làm mất đi các quy luật chu kỳ dài hạn đã học trước đó [@mccloskey1989]. Thứ ba, mô hình hoạt động theo cơ chế hộp đen, chỉ đưa ra con số dự đoán mà không làm rõ nguyên nhân hay mức độ tác động của từng yếu tố thị trường, khiến nhà đầu tư khó kiểm chứng và khó tin vào kết quả khi ra quyết định.

Song song với nhu cầu phân tích thị trường theo thời gian thực và minh bạch hóa quyết định đầu tư, sự phát triển mạnh mẽ của trí tuệ nhân tạo đã mở ra những hướng tiếp cận mới thông qua sự kết hợp giữa học trực tuyến (*online learning*), học liên tục (*continual learning*) và trí tuệ nhân tạo có thể giải thích (*Explainable AI – XAI*). Trong khi học trực tuyến cho phép mô hình tiếp nhận dữ liệu phiên giao dịch mới ngay khi xuất hiện với độ trễ thấp, các kỹ thuật học liên tục giúp mô hình tích lũy tri thức mới mà vẫn bảo toàn được các quy luật dài hạn của thị trường qua nhiều chu kỳ biến động [@parisi2019]. Đồng thời, các phương pháp XAI giúp bóc tách và định lượng mức độ đóng góp của từng đặc trưng tới kết quả dự báo tại mỗi thời điểm [@lundberg2017], biến mô hình từ hộp đen thành công cụ hỗ trợ ra quyết định minh bạch và trực quan. Đó là lý do nhóm lựa chọn đề tài "Ứng dụng Online Continual Learning và Explainable AI trong dự đoán giá vàng".

## Mục tiêu và phạm vi nghiên cứu

Mục tiêu chính của đồ án là khảo sát, xây dựng và đánh giá hiệu quả của các phương pháp học máy thích nghi liên tục và khả năng giải thích trong việc dự báo biến động giá vàng, cụ thể là log lợi suất của giá vàng. Nghiên cứu hướng tới các mục tiêu sau:

- Thứ nhất, thu thập và tiền xử lý dữ liệu từ các nguồn công khai để xây dựng một bộ dữ liệu giá vàng hoàn chỉnh, gồm chuỗi giá lịch sử, các đặc trưng trễ, chỉ báo vĩ mô và thông tin bối cảnh thị trường (rủi ro địa chính trị, vị thế đầu cơ, lượng vàng của quỹ ETF); tổ chức lưu trữ trong cơ sở dữ liệu phục vụ huấn luyện và truy vấn.
- Thứ hai, thiết kế và thử nghiệm các chiến lược huấn luyện gồm huấn luyện truyền thống (offline), học trực tuyến và học trực tuyến kết hợp học liên tục trên bốn mô hình SGD Regressor, Passive-Aggressive, ARF và SGBR nhằm đánh giá khả năng thích nghi với *concept drift* và hạn chế hiện tượng quên tri thức dài hạn.
- Thứ ba, phân tích sự cân bằng giữa độ chính xác dự báo và chi phí cập nhật mô hình khi dữ liệu mới chảy vào liên tục, đảm bảo tính khả thi trong kịch bản cập nhật hằng ngày.
- Thứ tư, tích hợp kỹ thuật XAI để bóc tách mức độ đóng góp của từng đặc trưng, ánh xạ sang các khái niệm (*concept*) thị trường có ngữ nghĩa và sinh lời giải thích bằng ngôn ngữ tự nhiên, giúp người dùng kiểm chứng và tăng độ tin cậy của kết quả.
- Thứ năm, đóng gói toàn bộ thành một hệ thống có giao diện web, cho phép người dùng xem dự báo, các yếu tố tác động và hỏi đáp với trợ lý AI.

Phạm vi nghiên cứu tập trung vào giá vàng thế giới (hợp đồng tương lai vàng COMEX, mã GC=F) theo ngày trong giai đoạn 2003–2026, với mục tiêu dự báo log lợi suất của phiên kế tiếp. Đồ án không dự báo giá vàng trong nước, không dự báo trực tiếp mức giá tuyệt đối và không xây dựng hệ thống giao dịch tự động. Dữ liệu đầu vào chỉ lấy từ các nguồn công khai, miễn phí.

## Tóm tắt nội dung đồ án

Ngoài phần mở đầu và kết luận, đồ án được cấu trúc thành ba chương:

Chương 1 – Tổng quan về bài toán dự đoán giá vàng: trình bày bối cảnh biến động thị trường vàng, những thách thức và yêu cầu đặt ra cho bài toán dự báo, tổng quan các nghiên cứu trước đây, các khoảng trống nghiên cứu, từ đó đề xuất bài toán và kiến trúc pipeline giải quyết tổng thể.

Chương 2 – Cơ sở lý thuyết và các thuật toán sử dụng: trình bày các nền tảng lý thuyết phục vụ nghiên cứu, gồm kỹ thuật thu thập dữ liệu, cơ sở dữ liệu đặc trưng và tác tử AI; các mô hình hồi quy tuyến tính và cây quyết định trên luồng dữ liệu; nguyên lý học trực tuyến đối chiếu với học ngoại tuyến; học liên tục và concept drift; cùng các phương pháp XAI.

Chương 3 – Xây dựng hệ thống và đánh giá thực nghiệm: trình bày quy trình xây dựng bộ dữ liệu, thiết lập kịch bản thử nghiệm, kết quả so sánh giữa các chiến lược huấn luyện, kết quả phần giải thích mô hình, lựa chọn mô hình và xây dựng ứng dụng web minh họa.

# Tổng quan về bài toán dự đoán giá vàng

## Tổng quan

### Bối cảnh đặt ra vấn đề

Vàng là một trong những tài sản quan trọng nhất của hệ thống tài chính toàn cầu, vừa là kho lưu trữ giá trị, vừa là công cụ phòng hộ lạm phát và tài sản trú ẩn an toàn trong các giai đoạn bất ổn kinh tế và địa chính trị [@baur2010; @tarigan2026]. Dữ liệu qua nhiều cuộc khủng hoảng lớn, từ khủng hoảng tài chính toàn cầu năm 2008 đến đại dịch COVID-19 năm 2020, cho thấy giá vàng có xu hướng tăng hoặc giữ giá trị khi các thị trường tài sản khác sụt giảm mạnh. Vì vậy giá vàng được nhà đầu tư cá nhân, quỹ đầu tư và ngân hàng trung ương theo dõi hằng ngày.

Giai đoạn từ đầu năm 2024 đến giữa năm 2025 chứng kiến một chu kỳ tăng giá đặc biệt mạnh: giá vàng thế giới tăng từ mức đáy khoảng 1.987 USD/troy ounce lên trên 3.900 USD/troy ounce [@wahed2026]. Đà tăng này được thúc đẩy bởi nhiều yếu tố đan xen: sự bất định về lộ trình lãi suất của Cục Dự trữ Liên bang Mỹ (Fed), đồng USD suy yếu, nhu cầu mua vàng kỷ lục của các ngân hàng trung ương, căng thẳng địa chính trị và làn sóng bất định thương mại. Trong bộ dữ liệu của đồ án, giá đóng cửa hợp đồng vàng tương lai đã tăng từ khoảng 351 USD/troy ounce đầu năm 2003 lên 4.074,9 USD/troy ounce vào phiên 06/11/2026 (Hình @fig:gia_vang_che_do).

Giá vàng là chuỗi thời gian phi tuyến và không dừng (*non-stationary*) [@vidya2020; @tarigan2026]. Hành vi của nó chịu chi phối bởi một tập lớn các yếu tố đa chiều và thường xuyên thay đổi trọng số đóng góp theo từng giai đoạn. Điều này tạo ra nhu cầu về các công cụ dự báo có khả năng tiếp nhận dữ liệu mới liên tục, duy trì tri thức dài hạn trong khi vẫn thích nghi với môi trường thay đổi, và minh bạch hóa cơ chế dự báo để người dùng có thể kiểm chứng.

### Những thách thức trong việc giải quyết

Thách thức thứ nhất là tín hiệu dự báo rất yếu. Theo giả thuyết thị trường hiệu quả, thông tin công khai đã được phản ánh phần lớn vào giá, nên lợi suất theo ngày gần như không dự báo được; các nghiên cứu thực nghiệm cho thấy rất khó vượt qua mốc dự báo đơn giản là trung bình lịch sử [@welch2008]. Trên dữ liệu của đồ án, lợi suất log ngày của vàng có trung bình khoảng 0,04%/phiên trong khi độ lệch chuẩn khoảng 1,16%, tức tín hiệu nhỏ hơn nhiễu gần 30 lần.

Thách thức thứ hai là tính không dừng và hiện tượng *concept drift*. Mối quan hệ giữa các yếu tố đầu vào và giá vàng thay đổi theo thời gian [@gama2014; @lu2019]. Ví dụ, trong giai đoạn Fed siết chặt tiền tệ 2022–2023, lãi suất thực tăng mạnh nhưng giá vàng vẫn giữ vững nhờ nhu cầu của ngân hàng trung ương, trái với quan hệ ngược chiều quen thuộc giữa lãi suất thực và vàng. Độ biến động của vàng cũng thay đổi theo cụm: những đợt biến động mạnh như năm 2011, 2013, 2020 và 2025 xen kẽ các giai đoạn đi ngang.

Thách thức thứ ba là giới hạn của các phương pháp huấn luyện và đánh giá truyền thống. Các phương pháp huấn luyện mô hình truyền thống tuy đảm bảo nguyên tắc tránh rò rỉ dữ liệu trong môi trường tĩnh, nhưng bộc lộ nhiều hạn chế khi áp dụng cho chuỗi thời gian tài chính biến động liên tục như giá vàng:

- Lãng phí dữ liệu gần thời điểm hiện tại khi chia train/test theo thời gian: việc chia cố định (như 80% dữ liệu đầu cho huấn luyện và 20% cuối cho kiểm tra) khiến các mẫu ở giai đoạn kiểm tra không bao giờ được đưa vào huấn luyện. Với giá vàng thay đổi từng ngày theo diễn biến kinh tế, mô hình thiếu dữ liệu sát thời điểm hiện tại sẽ suy giảm độ chính xác khi dự báo.
- Nguy cơ rò rỉ dữ liệu tương lai khi dùng k-fold cross validation: cơ chế chia và hoán đổi các fold trên dữ liệu chuỗi thời gian dễ khiến tập kiểm tra nằm ở thời điểm trước tập huấn luyện, làm mô hình vô tình nhìn thấy trước tương lai và khiến kết quả đánh giá thiếu khách quan.
- Kém hiệu quả và thiếu tính đại diện ở phương pháp holdout định kỳ: giữ cố định tập kiểm tra và huấn luyện lại theo từng chu kỳ gây lãng phí cả dữ liệu lẫn thời gian chờ giữa các kỳ cập nhật; một tập kiểm tra duy nhất không thể đại diện cho mọi giai đoạn thị trường khi quy luật biến động liên tục dịch chuyển.

Thách thức thứ tư là thiếu tính minh bạch. Phần lớn mô hình học máy và học sâu chỉ xuất ra giá trị dự đoán mà không cho biết vì sao mô hình đưa ra dự đoán đó [@arrieta2020]. Trong bối cảnh hỗ trợ ra quyết định tài chính, người dùng cần không chỉ một con số mà còn cần hiểu bối cảnh và bằng chứng phía sau.

Thách thức thứ năm là dữ liệu đa nguồn, khác tần suất và khác thời điểm công bố. Giá vàng chốt theo phiên COMEX, các chuỗi vĩ mô của FRED công bố sau giờ đóng cửa, báo cáo vị thế CFTC chỉ có theo tuần và công bố trễ nhiều ngày. Nếu không căn lịch cẩn thận, mô hình sẽ dùng phải thông tin chưa tồn tại tại thời điểm dự báo.

### Yêu cầu phi chức năng đối với bài toán

Từ những thách thức trên, hệ thống dự báo giá vàng trong kịch bản vận hành thực tế cần đáp ứng các yêu cầu phi chức năng ở Bảng @tab:yeucau.

Bảng: Các yêu cầu phi chức năng của hệ thống {#tab:yeucau}
| Yêu cầu | Nội dung |
|---|---|
| Thích nghi theo thời gian | Cập nhật mô hình với dữ liệu mới mỗi phiên mà không cần huấn luyện lại từ đầu |
| Hạn chế quên tri thức | Khi học dữ liệu mới, mô hình không được đánh mất các quy luật dài hạn đã học |
| Phát hiện thay đổi | Có cơ chế phát hiện khi phân phối dữ liệu hoặc độ biến động thay đổi đáng kể |
| Không rò rỉ dữ liệu | Mọi đặc trưng chỉ dùng thông tin đã công bố trước thời điểm dự báo; đánh giá theo thứ tự thời gian |
| Giải thích được | Mỗi dự báo đi kèm đóng góp của từng yếu tố, nhóm theo khái niệm thị trường và diễn đạt bằng ngôn ngữ tự nhiên |
| Trung thực khi giải thích | Lời giải thích sinh bởi LLM không được thêm số liệu ngoài dữ liệu hệ thống cung cấp |
| Độ trễ thấp | Cập nhật và dự báo hằng ngày hoàn tất trong vài giây; API phản hồi đủ nhanh cho giao diện web |
| Tái lập được | Dữ liệu thực nghiệm được chốt (snapshot có mã băm), cấu hình và seed được ghi lại |
| Chi phí thấp | Chỉ dùng nguồn dữ liệu miễn phí, chạy được trên máy tính cá nhân |

## Tổng quan tình hình nghiên cứu

### Các nghiên cứu trước đây

Nghiên cứu về dự báo giá vàng đã trải qua quá trình phát triển từ các mô hình thống kê đến học máy và học sâu.

Các mô hình thống kê như ARIMA, GARCH hay hồi quy tuyến tính bội có cơ sở lý thuyết rõ ràng, dễ diễn giải, nhưng giả định tính dừng và tuyến tính khiến chúng khó nắm bắt động lực phi tuyến của thị trường. Tarigan và cộng sự so sánh ARIMAX, Prophet, LSTM, XGBoost và mô hình kết hợp LSTM–XGBoost trên dữ liệu đa biến (giá vàng, CPI, S&P 500, dầu thô, lợi suất trái phiếu) với chiến lược *rolling-origin*; LSTM đạt sai số thấp nhất trong các mô hình đơn lẻ, còn mô hình kết hợp cải thiện nhỏ nhưng nhất quán, và phân tích SHAP cho thấy giá trễ ngắn hạn, lạm phát và lãi suất dài hạn là các đặc trưng quan trọng nhất [@tarigan2026].

Với học máy truyền thống, Vinora và cộng sự so sánh Random Forest, XGBoost và hồi quy Lasso đa thức để dự báo giá quỹ GLD từ S&P 500, dầu, bạc và tỷ giá EUR/USD, trong đó XGBoost đạt R² xấp xỉ 0,98 [@vinora2026]. Chrisstianto và cộng sự tiếp cận theo hướng phân loại chiều tăng/giảm của giá vàng ngày hôm sau bằng Naive Bayes, hồi quy logistic và SVM, với đặc trưng log lợi suất, tỉ số trung bình động và độ biến động ngắn hạn; hồi quy logistic cho kết quả tốt nhất [@chrisstianto2026].

Với học sâu, mạng LSTM [@hochreiter1997] được dùng rộng rãi. Vidya và Hari áp dụng LSTM trên chuỗi 10.850 ngày giao dịch (1979–2020) và cho thấy LSTM vượt các phương pháp ARIMA, SVR [@vidya2020]. Amini và Kalantari đề xuất CNN–BiLSTM với tìm kiếm lưới siêu tham số trên dữ liệu 44 năm [@amini2024]; Saravanan và cộng sự phát triển tiếp CNN–BiLSTM với tối ưu Bayes [@saravanan2026]. Taghipour và cộng sự kết hợp hai mạng LSTM ngắn hạn và dài hạn với MLP, tối ưu bằng Gray Wolf Optimizer [@taghipour2025].

Xu hướng gần đây là kết hợp nhiều kiến trúc và tích hợp thông tin cảm xúc tin tức. Daniati và cộng sự tích hợp cảm xúc tin tức (IndoBERT) có độ trễ vào LSTM, giảm MAPE từ 1,91% xuống 1,51% [@daniati2025]. Arnold và cộng sự xây dựng mô hình đa phương thức LSTM–CNN–Attention kết hợp cảm xúc tin tức, có giao diện thời gian thực và tích hợp SHAP [@arnold2026]. Wahed và cộng sự đề xuất TFA-Net kết hợp LSTM, Random Forest và cơ chế attention với cảm xúc trích xuất bằng FinBERT, đạt MAPE 1,2% trên giai đoạn 2024–2025 [@wahed2026].

### Đánh giá ưu, nhược điểm

Bảng @tab:nghiencuu tổng hợp các nghiên cứu tiêu biểu được khảo sát.

Bảng: Tổng hợp các nghiên cứu dự báo giá vàng tiêu biểu {#tab:nghiencuu}
| Nghiên cứu | Mô hình chính | Dữ liệu đầu vào | Ưu điểm | Hạn chế |
|---|---|---|---|---|
| Vidya và Hari [@vidya2020] | LSTM | Giá vàng lịch sử | Chuỗi dài 40 năm | Chỉ dùng giá, huấn luyện offline |
| Amini và Kalantari [@amini2024] | CNN–BiLSTM | Giá vàng lịch sử | Tự động chọn siêu tham số | Không có đặc trưng vĩ mô |
| Taghipour và cộng sự [@taghipour2025] | LSTM–MLP + GWO | Kỹ thuật + vĩ mô | Kết hợp ngắn và dài hạn | Offline, không thích nghi |
| Daniati và cộng sự [@daniati2025] | LSTM + IndoBERT | Giá + cảm xúc tin | Có thông tin tin tức | Dữ liệu ngắn |
| Arnold và cộng sự [@arnold2026] | LSTM–CNN–Attention | Đa nguồn | Có SHAP, có demo | Kiến trúc phức tạp |
| Saravanan và cộng sự [@saravanan2026] | CNN–BiLSTM + Bayes | Giá vàng lịch sử | Tối ưu siêu tham số hiệu quả | Đơn biến |
| Wahed và cộng sự [@wahed2026] | TFA-Net | Giá + vĩ mô + cảm xúc | Sai số thấp giai đoạn 2024–2025 | Chưa xử lý concept drift |
| Tarigan và cộng sự [@tarigan2026] | LSTM, XGBoost, Ensemble | Đa biến vĩ mô | So sánh có hệ thống, có SHAP | Offline, không cập nhật liên tục |
| Vinora và cộng sự [@vinora2026] | XGBoost, RF, Lasso | GLD, SPX, USO, SLV, EUR/USD | Đơn giản, R² cao | Dự báo mức giá, dễ gây ảo giác độ chính xác |
| Chrisstianto và cộng sự [@chrisstianto2026] | LR, SVM, Naive Bayes | Giá vàng | Dự báo chiều, có đặc trưng lợi suất | Không dự báo độ lớn |

Ưu điểm chung của các nghiên cứu trên là độ chính xác dự báo ngày càng được cải thiện nhờ kiến trúc lai và dữ liệu đa nguồn. Tuy nhiên, có thể chỉ ra các nhược điểm phổ biến sau. Thứ nhất, hầu hết dự báo mức giá tuyệt đối; với chuỗi giá có tự tương quan rất cao, dự báo "giá ngày mai bằng giá hôm nay" đã cho R² trên 0,99 nên các chỉ số R², MAPE trên mức giá dễ tạo ảo giác về năng lực dự báo. Thứ hai, mọi mô hình đều được huấn luyện ngoại tuyến một lần và đánh giá trên một tập kiểm tra cố định, không có cơ chế tự cập nhật khi điều kiện thị trường thay đổi. Thứ ba, phần lớn không so sánh với các mốc dự báo ngây thơ như dự báo bằng 0 hoặc trung bình lịch sử, cũng không kiểm định ý nghĩa thống kê của chênh lệch. Thứ tư, nếu có giải thích thì chỉ dừng ở mức tầm quan trọng của từng đặc trưng, chưa gắn với ngữ cảnh thị trường mà người dùng hiểu được.

## Các khoảng trống nghiên cứu hiện tại

Bên cạnh các hạn chế kỹ thuật của phương pháp học ngoại tuyến nêu trên, các công trình hiện có trong lĩnh vực dự báo giá vàng vẫn tồn tại những khoảng trống quan trọng cần được giải quyết để đáp ứng nhu cầu vận hành thực tế.

Thứ nhất, thiếu các thực nghiệm đối chiếu có hệ thống giữa các chiến lược huấn luyện thích nghi. Phần lớn các nghiên cứu trước đây chỉ tập trung huấn luyện mô hình offline. Chưa có nhiều công trình đánh giá toàn diện sự thay đổi hiệu năng qua đủ ba cách tiếp cận: huấn luyện truyền thống, học trực tuyến thuần túy và học trực tuyến kết hợp học liên tục, trên cùng một bộ dữ liệu giá vàng chuẩn hóa, cùng mô hình, cùng siêu tham số và cùng tập kiểm tra.

Thứ hai, thiếu tính minh bạch và khả năng giải thích động theo biến động thị trường. Các mô hình dự báo giá vàng thường dừng lại ở việc xuất ra giá trị dự đoán như một hộp đen. Dù một số nghiên cứu đã dùng SHAP [@tarigan2026; @arnold2026], giải thích vẫn ở mức đặc trưng thô, chưa được ánh xạ sang khái niệm thị trường và chưa theo dõi sự thay đổi của giải thích theo thời gian khi mô hình liên tục học.

Thứ ba, thiếu sự kết nối giữa mô hình và hệ thống phục vụ người dùng. Ít công trình xây dựng trọn vẹn chuỗi từ thu thập dữ liệu tự động, lưu trữ dữ liệu, dự báo, giải thích đến giao diện hỏi đáp, trong đó lời giải thích bằng ngôn ngữ tự nhiên được ràng buộc chặt vào số liệu của hệ thống.

## Đề xuất bài toán và hướng giải quyết

### Bài toán lựa chọn

Dựa trên phân tích các nghiên cứu liên quan và những khoảng trống đã chỉ ra, đồ án đề xuất bài toán ứng dụng Online Continual Learning và Explainable AI trong dự đoán giá vàng, cụ thể là dự đoán log lợi suất của giá vàng phiên kế tiếp và giải thích dự đoán đó.

Mục tiêu dự đoán là log lợi suất của giá vàng, đại diện cho mức tăng/giảm tương đối của giá giữa hai phiên liên tiếp:

$$r_t = \ln\left(\frac{P_t}{P_{t-1}}\right), \qquad y_t = r_{t+1} = \ln\left(\frac{P_{t+1}}{P_t}\right)$$

Trong đó *rₜ* là log lợi suất tại phiên *t*; *Pₜ* là giá đóng cửa vàng tại phiên *t*; *Pₜ₋₁* là giá tại phiên liền trước; ln là logarit tự nhiên. Cuối phiên *t*, mô hình dùng thông tin đã biết đến phiên *t* để dự báo *yₜ*; nhãn này chỉ biết ở cuối phiên *t* + 1, tức nhãn trễ một phiên.

Lý do chọn log lợi suất thay vì giá tuyệt đối: (1) chuỗi giá không dừng, quy luật học ở mức giá cũ không dùng được ở mức giá mới, trong khi lợi suất dao động quanh 0 với phân phối ổn định hơn; (2) log lợi suất có tính cộng theo thời gian; (3) tránh ảo giác độ chính xác của bài toán dự báo mức giá; (4) lợi suất là đơn vị phân tích chuẩn trong tài chính định lượng. Do lợi suất gần như không dự báo được [@welch2008], mọi kết quả đều được so sánh với hai mốc ngây thơ: dự báo bằng 0 và trung bình lịch sử.

Phương pháp thực hiện gồm ba phần gắn với ba module của hệ thống:

- Module 1 (dữ liệu, agent, cơ sở dữ liệu, web): xây dựng agent thu thập dữ liệu tự động từ các nguồn công khai, làm sạch, căn lịch theo phiên vàng và độ trễ công bố, tính đặc trưng và lưu vào cơ sở dữ liệu, cung cấp AI Agent và giao diện web.
- Module 3 (học trực tuyến và học liên tục): trên bộ 21 đặc trưng thuộc 10 khái niệm thị trường, so sánh ba pipeline P1 (offline), P2 (online) và P3 (online + continual) với bốn mô hình học được theo từng mẫu (SGD, PA, ARF, SGBR); cung cấp API dự báo hằng ngày.
- Phần giải thích (XAI): dùng giá trị SHAP để tính đóng góp từng đặc trưng, ánh xạ sang 10 concept thị trường, sinh Explanation Object và gọi LLM để diễn đạt thành lời giải thích tự nhiên có kiểm soát.

### Mô tả pipeline tổng thể

Hình @fig:kien_truc_tong_the mô tả kiến trúc tổng thể của hệ thống. Luồng xử lý như sau: người dùng truy cập trang web dự đoán giá vàng; khi cần dự báo, web (qua AI Agent của module 1) gọi API do module 3 cung cấp. Module 3 lấy dữ liệu mới nhất từ module 1 để huấn luyện và học trực tuyến; khi có kết quả dự báo, module 3 gọi hàm XAI để tính đóng góp của các đặc trưng và ánh xạ sang concept, đóng gói dữ liệu rồi gọi LLM để sinh lời giải thích tự nhiên, sau đó trả kết quả về cho web hiển thị.

![Kiến trúc tổng thể của hệ thống dự đoán và giải thích giá vàng](figures/kien_truc_tong_the.png)

Trong Hình @fig:kien_truc_tong_the, mỗi cột là một module. Module 1 gồm chuỗi khối thu thập, làm sạch (căn lịch phiên, kiểm tra chất lượng), lưu trữ (cơ sở dữ liệu SQLite chứa dữ liệu thô và bảng đặc trưng `features_daily`, cùng kho đặc trưng *point-in-time* dạng tệp), AI Agent xây dựng bằng LangGraph kèm cổng FastAPI, và giao diện web Streamlit. Module 3 gồm khối xây dựng 21 đặc trưng (chuẩn hóa z-score đóng băng, nhãn *y*/σ²⁰), khối mô hình học theo ba pipeline P1 offline, P2 online, P3 online + continual với bốn mô hình SGD, PA, ARF, SGBR, khối phát hiện drift (ADWIN, Page-Hinkley, KS) cùng bộ nhớ replay, và khối API (/api/v1/xai/explain, /api/v1/forecast, /api/v1/continual/drift-status). Module 2 gồm khối tính đóng góp SHAP (φᵢ = *wᵢ*·*xᵢ*), Context Engine ánh xạ 21 đặc trưng sang 10 concept, khối sinh câu bằng chứng từ mẫu và Explanation Object dạng JSON, và LLM sinh lời giải thích có guardrail và mẫu câu dự phòng. Các mũi tên đánh số là luồng giữa các module:

1. Module 3 đọc dữ liệu ngày (21 đặc trưng, giá vàng và nhãn) từ bảng `features_daily` trong cơ sở dữ liệu SQLite của module 1, ở chế độ chỉ đọc.
2. AI Agent của module 1 gọi API của module 3 khi người dùng cần dự báo (mũi tên nét đứt).
3. Module 3 chuyển trọng số *w*(*t*), đặc trưng *x*(*t*) và dự báo ŷ sang module 2 để giải thích.
4. Module 2 trả lời giải thích (Explanation Object và câu văn của LLM) về cho API.
5. API trả JSON gồm dự báo và giải thích về cho web hiển thị.

Pipeline gồm sáu lớp: (1) lớp dữ liệu thu thập và lưu trữ dữ liệu thị trường hằng ngày; (2) lớp đặc trưng trích xuất các đặc trưng dạng lợi suất, chênh lệch không rò rỉ; (3) lớp mô hình học trực tuyến theo ba chiến lược; (4) lớp XAI tính đóng góp của từng đặc trưng; (5) lớp Context Engine ánh xạ đóng góp sang concept thị trường như sức mạnh USD, áp lực lãi suất thực, rủi ro địa chính trị; (6) lớp tác tử AI và LLM tổng hợp kết quả thành câu trả lời tự nhiên cho người dùng.

## Kết luận chương

Chương 1 đã trình bày bối cảnh bài toán dự đoán giá vàng trong điều kiện thị trường biến động mạnh, các thách thức về tín hiệu yếu, concept drift, đánh giá không rò rỉ và tính minh bạch, cùng các yêu cầu phi chức năng của hệ thống. Qua khảo sát các nghiên cứu tiêu biểu, đồ án chỉ ra ba khoảng trống: thiếu so sánh có hệ thống giữa các chiến lược huấn luyện thích nghi, thiếu giải thích ở mức khái niệm thị trường theo thời gian, và thiếu hệ thống hoàn chỉnh từ dữ liệu đến giao diện người dùng. Từ đó, chương đề xuất bài toán dự báo log lợi suất giá vàng phiên kế tiếp với kiến trúc ba module tích hợp học trực tuyến, học liên tục và XAI. Chương 2 sẽ trình bày cơ sở lý thuyết cho từng thành phần.

# Cơ sở lý thuyết và các thuật toán sử dụng

Chương này trình bày nền tảng lý thuyết cho ba thành phần của hệ thống: tầng dữ liệu và tác tử AI (thu thập dữ liệu, cơ sở dữ liệu, LLM), tầng mô hình học trực tuyến và học liên tục, và tầng giải thích mô hình.

## Thu thập dữ liệu, cơ sở dữ liệu và tác tử AI

### Thu thập và căn chỉnh dữ liệu tài chính đa nguồn

Dữ liệu cho bài toán dự báo giá vàng đến từ nhiều nguồn có tần suất và thời điểm công bố khác nhau: giá thị trường theo phiên (vàng, bạc, dầu, chỉ số USD, chỉ số chứng khoán), chuỗi vĩ mô theo ngày làm việc (lãi suất thực, lãi suất danh nghĩa, lạm phát kỳ vọng), chỉ số rủi ro địa chính trị theo ngày dựa trên tần suất bài báo nói về căng thẳng và xung đột [@caldara2022], dữ liệu dòng tiền quỹ ETF vàng và báo cáo vị thế đầu cơ theo tuần. Một hệ thống thu thập dữ liệu tự động (*data agent*) cần giải quyết ba vấn đề.

Thứ nhất là căn lịch. Mọi chuỗi được căn theo lịch phiên giao dịch vàng; những phiên mà sàn không chốt giá nhưng nguồn dữ liệu vẫn ghi một dòng (ví dụ ngày lễ ở Mỹ) bị loại. Các chuỗi có số liệu cả cuối tuần (như chỉ số GPR) được gộp vào phiên kế tiếp.

Thứ hai là nguyên tắc tại-thời-điểm (*point-in-time*). Mỗi chuỗi có độ trễ công bố riêng: chuỗi nào chốt hoặc công bố sau giờ chốt giá vàng thì tại phiên *t* chỉ được dùng giá trị của ngày *t* − 1; báo cáo vị thế CFTC chốt ngày thứ Ba nhưng công bố chiều thứ Sáu nên chỉ được dùng sau 7 ngày. Vi phạm nguyên tắc này dẫn tới rò rỉ dữ liệu tương lai (*look-ahead bias*), làm kết quả thực nghiệm lạc quan giả tạo.

Thứ ba là xử lý thiếu dữ liệu. Giá trị thiếu chỉ được điền tiến (*forward fill*) trong giới hạn ngắn và không bao giờ điền lùi (*backward fill*), vì điền lùi chính là dùng giá trị tương lai. Các bộ kiểm tra chất lượng (*quality gate*) phát hiện khoảng trống, giá trị bất thường và kiểm tra tự động rằng việc thay đổi dữ liệu tương lai không làm thay đổi đặc trưng quá khứ.

### Cơ sở dữ liệu và kho đặc trưng

Dữ liệu thô được lưu trong cơ sở dữ liệu quan hệ theo từng nhóm (giá thị trường, vĩ mô, chỉ số địa chính trị, thống kê sự kiện GDELT), mỗi bản ghi gắn thời điểm thu thập để phục vụ kiểm toán. Từ dữ liệu thô, hệ thống dựng kho đặc trưng (*feature store*) dạng bảng theo phiên, trong đó mỗi dòng chỉ chứa thông tin đã biết tại thời điểm đó; bảng này được ghi cả ra tệp và vào chính cơ sở dữ liệu để các module khác đọc trực tiếp. Để đảm bảo tính tái lập của thực nghiệm, bộ dữ liệu dùng cho nghiên cứu được chốt thành một ảnh chụp (*snapshot*) có mã băm SHA-256; dữ liệu vận hành hằng ngày được cập nhật riêng và không ghi đè ảnh chụp này.

### Tác tử AI và mô hình ngôn ngữ lớn

Mô hình ngôn ngữ lớn (LLM) có khả năng diễn đạt dữ liệu có cấu trúc thành văn bản tự nhiên, nhưng có thể sinh ra nội dung không có trong dữ liệu (ảo giác). Kiến trúc tác tử (*agent*) kết hợp suy luận của LLM với việc gọi công cụ (*tool*) bên ngoài để lấy dữ liệu thật, rồi mới tổng hợp câu trả lời [@yao2023]. Một tác tử điển hình gồm các bước: phân tích ý định câu hỏi, chọn và gọi các công cụ phù hợp (lấy dữ liệu thị trường, dự báo, giải thích, trạng thái drift), tổng hợp kết quả và sinh câu trả lời.

Để đảm bảo tính trung thực, đồ án áp dụng ba nguyên tắc: (1) LLM chỉ được diễn giải dữ liệu nằm trong đối tượng giải thích, không tự tính toán hay bổ sung số liệu; (2) câu trả lời phải qua bộ kiểm tra (*guardrail*) đối chiếu mọi con số và tiêu đề bài báo với dữ liệu công cụ trả về; (3) khi LLM không khả dụng hoặc câu trả lời không qua kiểm tra, hệ thống dùng mẫu câu (*template*) cố định. Câu trả lời không được chứa lời khuyên đầu tư và luôn kèm mức độ bất định cùng lời miễn trừ trách nhiệm.

## Lý thuyết về các mô hình

Đồ án dùng bốn mô hình, đều học được từng mẫu một bằng cùng một thuật toán từ giai đoạn huấn luyện ban đầu (*pretrain*) đến giai đoạn trực tuyến. Điều kiện này bảo đảm so sánh công bằng giữa các chiến lược huấn luyện: chênh lệch kết quả chỉ đến từ cách học, không đến từ việc đổi thuật toán.

### Mô hình hồi quy

Mô hình hồi quy tuyến tính dự báo nhãn đã chuẩn hóa bằng tổ hợp tuyến tính của *d* = 21 đặc trưng đã chuẩn hóa *z*:

$$\hat{\tilde{y}} = \mathbf{w}^{\top}\mathbf{z} + b$$

Mô hình SGD Regressor dùng hàm mất mát Huber với ngưỡng δ [@huber1964]. Sai số nhỏ được phạt như bình phương, sai số lớn chỉ phạt tuyến tính, nhờ đó vài phiên cực đoan không kéo lệch mô hình, điều quan trọng với lợi suất có phân phối đuôi dày:

$$\ell_{\delta}(r) = \frac{1}{2}r^2 \;\; (|r| \leq \delta), \qquad \ell_{\delta}(r) = \delta\left(|r| - \frac{\delta}{2}\right) \;\; (|r| > \delta)$$

Tham số được cập nhật bằng hạ gradient ngẫu nhiên [@robbins1951] với bước học hằng η và phạt L2 hệ số α, trong đó ψ(r) = clip(r, −δ, δ) là đạo hàm của hàm Huber:

$$\mathbf{w} \leftarrow \mathbf{w} + \eta\left(\psi(r)\,\mathbf{z} - \alpha\,\mathbf{w}\right)$$

Để giảm dao động của trọng số khi học với bước hằng, dự báo dùng trọng số trung bình Polyak **w̄** (trung bình trượt của các trọng số qua các bước) thay cho trọng số tức thời [@polyak1992].

Mô hình Passive-Aggressive (PA-I) dùng hàm mất mát không nhạy ε [@crammer2006]. Nếu sai số nằm trong vùng ±ε, mô hình giữ nguyên (bị động); nếu không, mô hình cập nhật vừa đủ để sửa sai nhưng không vượt trần *C* (chủ động):

$$\tau = \min\left(C,\; \frac{\max(0,\, |r| - \varepsilon)}{\|\mathbf{z}\|^2}\right), \qquad \mathbf{w} \leftarrow \mathbf{w} + \tau\,\mathrm{sign}(r)\,\mathbf{z}$$

Hai mô hình tuyến tính có ưu điểm là ít tham số (22 tham số), cập nhật rất nhanh, khó học thuộc nhiễu và có thể giải thích chính xác bằng trọng số (mục 2.5).

### Mô hình cây

Cây quyết định thông thường cần toàn bộ dữ liệu để chọn điểm tách. Cây Hoeffding (VFDT) học từng mẫu một: mỗi lá tích lũy thống kê và chỉ tách khi có đủ bằng chứng [@domingos2000]. Cận Hoeffding [@hoeffding1963] cho biết với *n* quan sát độc lập của một biến có miền rộng *R*, với xác suất ít nhất 1 − δ, trung bình thật nằm trong khoảng ±ε quanh trung bình mẫu:

$$\epsilon = \sqrt{\frac{R^2 \ln(1/\delta)}{2n}}$$

Lá được tách khi điểm tách tốt nhất hơn điểm tốt nhì một khoảng lớn hơn ε. FIMT-DD mở rộng cây Hoeffding cho bài toán hồi quy, chọn điểm tách theo mức giảm phương sai của nhãn [@ikonomovska2011]. Tham số *grace period* quy định số mẫu tối thiểu ở lá giữa hai lần xét tách.

Adaptive Random Forest (ARF) là rừng gồm nhiều cây Hoeffding, đa dạng hóa nhờ bagging trực tuyến – mỗi mẫu được học *k* ~ Poisson(λ) lần ở mỗi cây [@oza2001] – và không gian con đặc trưng ngẫu nhiên tại mỗi lần tách; dự báo là trung bình của các cây [@gomes2017]. Streaming Gradient Boosted Regression (SGBR) ghép tuần tự nhiều bộ học yếu, bộ học thứ *k* học phần sai còn lại của tổng các bộ học trước, và mọi bộ học được cập nhật theo từng mẫu [@gunasekara2024].

Mô hình cây có thể biểu diễn quan hệ phi tuyến và tương tác giữa các đặc trưng, nhưng nhiều tham số hơn, dễ học nhiễu khi tín hiệu yếu và chi phí cập nhật cao hơn. Việc chọn hai mô hình tuyến tính và hai mô hình cây giúp phủ hai đầu của độ phức tạp mô hình.

## Lý thuyết về học trực tuyến

### Nguyên lý học trực tuyến

Học trực tuyến (*online learning*) xử lý dữ liệu dưới dạng luồng: tại mỗi bước, mô hình nhận một mẫu mới, đưa ra dự báo, nhận nhãn thật và cập nhật tham số ngay, không cần lưu và học lại toàn bộ dữ liệu [@gama2014]. Trong bài toán giá vàng theo ngày, mỗi phiên giao dịch là một bước của luồng.

Đánh giá phù hợp với học trực tuyến là đánh giá tuần tự (*prequential*, hay *test-then-train*): mỗi mẫu được dùng để kiểm tra trước, sau đó mới được dùng để học [@gama2013]. Mọi dự báo vì vậy là dự báo ngoài mẫu thật, và toàn bộ dữ liệu đều được dùng cho cả đánh giá lẫn huấn luyện. Hình @fig:prequential minh họa thứ tự các bước tại một phiên.

![Đánh giá tuần tự (prequential): dự báo trước, học sau](figures/prequential.png)

Các phiên đi theo thứ tự thời gian, không phiên nào được nhìn dữ liệu tương lai. Tại phiên *t* (ô tô màu), ba bước được thực hiện theo đúng thứ tự đánh số: (1) nhãn *y*ₜ₋₁ của phiên trước vừa được biết, P2 và P3 học trên mẫu đó; (2) cả ba pipeline P1, P2, P3 đưa ra dự báo ŷₜ; (3) sai số của ŷₜ được ghi lại khi *y*ₜ được biết ở phiên sau.

Với hạ gradient bước hằng, ảnh hưởng của một mẫu học ở phiên *s* lên trọng số ở phiên *t* co lại theo hàm mũ của *t* − *s*. Nói cách khác, mô hình trực tuyến có "trí nhớ mờ dần": bước học lớn giúp bám nhanh theo thay đổi nhưng đồng thời học cả nhiễu, bước học nhỏ ổn định hơn nhưng phản ứng chậm. Khi tín hiệu yếu, sự đánh đổi này khiến lợi ích của học trực tuyến so với mô hình đóng băng thường nhỏ.

### So sánh với huấn luyện mô hình offline

Bảng @tab:sosanh so sánh ba cách học được dùng trong đồ án.

Bảng: So sánh huấn luyện offline, học trực tuyến và học trực tuyến kết hợp học liên tục {#tab:sosanh}
| Tiêu chí | Offline (P1) | Online (P2) | Online + Continual (P3) |
|---|---|---|---|
| Cách học | Học một lần trên đoạn dữ liệu lịch sử rồi đóng băng | Từ cùng điểm xuất phát, học thêm mỗi phiên | Như P2, thêm ôn tập mẫu cũ và phản ứng khi phát hiện drift |
| Dùng dữ liệu mới | Không (trừ khi huấn luyện lại) | Có, ngay phiên kế tiếp | Có, ngay phiên kế tiếp |
| Chi phí cập nhật | Bằng 0 khi vận hành; huấn luyện lại tốn kém | Một bước cập nhật mỗi phiên | Khoảng ba bước cập nhật mỗi phiên |
| Điểm mạnh | Ổn định, không bị nhiễu mới kéo lệch | Theo kịp thay đổi của thị trường | Kỳ vọng vừa theo kịp cái mới vừa không quên cái cũ |
| Điểm yếu | Lỗi thời khi quan hệ thay đổi; lãng phí dữ liệu gần nhất | Quên cái cũ, học cả nhiễu | Phức tạp; ôn cái cũ có thể kéo mô hình về quan hệ đã lỗi thời |
| Đánh giá phù hợp | Chia train/test theo thời gian | Prequential | Prequential |

Để so sánh công bằng, ba cách học phải dùng cùng mô hình, cùng siêu tham số và cùng tập kiểm tra; cả ba xuất phát từ cùng một ảnh chụp mô hình sau giai đoạn huấn luyện ban đầu.

## Lý thuyết về học liên tục và concept drift

### Bài toán học liên tục

Học liên tục (*continual learning*, còn gọi *lifelong learning*) là việc cập nhật một mô hình qua chuỗi dữ liệu đến dần theo thời gian, sao cho mô hình vừa tiếp thu tri thức mới vừa giữ được tri thức đã học, trong điều kiện dữ liệu cũ không còn được truy cập đầy đủ [@delange2022; @wang2024]. Mô hình nhận một chuỗi tập dữ liệu xuất hiện tuần tự:

$$\mathcal{D} = \{\mathcal{D}_1, \mathcal{D}_2, \ldots, \mathcal{D}_T\}, \qquad \mathcal{D}_s = \{(x^s_i, y^s_i)\}_{i=1}^{N_s}$$

Tại giai đoạn *s*, một thuật toán cập nhật 𝒜 tạo tham số mới từ tham số cũ, dữ liệu mới và thông tin bổ trợ ℳ(*s* − 1) lưu từ các giai đoạn trước, ví dụ bộ nhớ mẫu cũ:

$$\theta_s = \mathcal{A}(\theta_{s-1}, \mathcal{D}_s, \mathcal{M}_{s-1})$$

Nếu giữ được toàn bộ dữ liệu, mục tiêu lý tưởng là cực tiểu tổng mất mát trên mọi giai đoạn cùng lúc (huấn luyện chung):

$$\min_{\theta} \sum_{s=1}^{T} \sum_{(x, y) \in \mathcal{D}_s} \ell(f_\theta(x), y)$$

Học liên tục là các cách xấp xỉ mục tiêu trên khi trong tay chỉ có 𝒟(*s*) và ℳ(*s* − 1) [@delange2022; @wang2024]. Trong đồ án, mỗi phiên giao dịch là một bước cập nhật và ℳ là bộ nhớ replay.

Các kịch bản học liên tục được phân loại theo thứ được giữ nguyên qua các giai đoạn [@vandeven2022]. Trong kịch bản học tăng dần theo miền (*domain-incremental learning*, Domain-IL), bài toán và không gian đầu ra giữ nguyên, phân phối dữ liệu đổi qua các giai đoạn, và khi dự báo mô hình không được cho biết đang ở miền nào. Hai kịch bản còn lại (tăng dần theo tác vụ và theo lớp) dành cho bài toán phân loại nên không áp dụng ở đây. Hai thiết lập khác quyết định độ khó: học liên tục trực tuyến (*online continual learning*), trong đó mỗi mẫu mới chỉ được học một lần ngoài các mẫu giữ lại để ôn [@chaudhry2019; @aljundi2019]; và học liên tục không biết ranh giới (*task-free continual learning*), trong đó mô hình không được báo khi nào sang giai đoạn mới nên phải tự nhận ra thay đổi từ dòng dữ liệu [@aljundi2019].

Pipeline P3 của đồ án thuộc kịch bản Domain-IL, trực tuyến và không biết ranh giới. Bài toán luôn là dự báo một số thực (lợi suất log phiên kế tiếp) từ cùng 21 đặc trưng; mỗi phiên mới được học đúng một lần; ranh giới giữa các giai đoạn được ước lượng bằng bộ phát hiện drift. Tám chế độ thị trường chỉ dùng để đánh giá, không được đưa cho mô hình khi học.

### Concept drift

Lý do cần học liên tục là phân phối dữ liệu đổi theo thời gian. Phân phối đồng thời của đầu vào *X* và nhãn *Y* phân rã theo hai cách:

$$P(X, Y) = P(X)\,P(Y \mid X) = P(Y)\,P(X \mid Y)$$

Theo thành phần nào thay đổi, có ba dạng dịch chuyển phân phối (Bảng @tab:dichchuyen) [@morenotorres2012].

Bảng: Ba dạng dịch chuyển phân phối {#tab:dichchuyen}
| Dạng | Thành phần thay đổi | Thành phần giữ nguyên |
|---|---|---|
| Dịch chuyển đầu vào (*covariate shift*) | *P*(*X*) | *P*(*Y* ∣ *X*) |
| Dịch chuyển nhãn (*prior shift*) | *P*(*Y*) | *P*(*X* ∣ *Y*) |
| Dịch chuyển khái niệm (*concept shift*) | *P*(*Y* ∣ *X*) | Không giả định |

Trong học trên dòng dữ liệu, concept drift giữa hai thời điểm *t*₀ và *t*₁ được định nghĩa là sự tồn tại của *X* sao cho *P*ₜ₀(*X*, *y*) ≠ *P*ₜ₁(*X*, *y*) [@gama2014; @lu2019]. Drift thật xảy ra khi *P*(*y* | *X*) đổi, làm quan hệ mà mô hình đã học không còn đúng; drift ảo xảy ra khi chỉ *P*(*X*) đổi [@gama2014]. Theo dạng diễn tiến, drift có thể đột ngột, từ từ hoặc lặp lại; khi một chế độ cũ quay lại, việc giữ tri thức cũ trở nên có ích.

P3 theo dõi ba dòng ứng với ba thành phần của phân rã trên: độ lớn sai số dự báo ứng với *P*(*y* | *x*), trung bình và độ biến động của lợi suất ứng với *P*(*y*), và kiểm định trên đặc trưng ứng với *P*(*x*) (chỉ cảnh báo). Với chuỗi tài chính, độ biến động đi theo cụm nên phân phối độ lớn sai số thay đổi liên tục ngay cả khi quan hệ không đổi. Đây là lý do một bộ phát hiện chỉ nhìn độ lớn sai số dễ nhầm biến động tăng với drift thật.

### Quên nghiêm trọng và thế lưỡng nan ổn định – linh hoạt

Quên nghiêm trọng (*catastrophic forgetting*) là hiện tượng mô hình giảm mạnh hiệu năng trên dữ liệu cũ sau khi học dữ liệu mới [@mccloskey1989; @french1999]. Nguyên nhân là các giai đoạn dùng chung một bộ tham số. Khi học giai đoạn *B* bằng hạ gradient:

$$\theta_{k+1} = \theta_k - \eta\,\nabla_{\theta}\mathcal{L}_B(\theta_k)$$

hướng cập nhật chỉ do mất mát của *B* quyết định, nên có thể làm giảm ℒB nhưng làm tăng mất mát ℒA của giai đoạn trước [@kirkpatrick2017]. P2 và P3 cập nhật đúng theo công thức này, mỗi phiên một bước trên mẫu mới nhất, nên về nguyên tắc có thể quên các chế độ thị trường cũ. Đây là lý do P3 thêm replay.

Học liên tục phải cân bằng hai khả năng trái ngược: tính ổn định (*stability*), tức giữ hiệu năng trên những gì đã học, và tính linh hoạt (*plasticity*), tức thích nghi với dữ liệu mới [@mermillod2013]. Nhiều phương pháp viết sự cân bằng này thành mục tiêu có một số hạng giữ tri thức cũ [@delange2022; @wang2024]:

$$\theta_s = \arg\min_{\theta}\left[\mathcal{L}_{new}(\theta; \mathcal{D}_s) + \lambda\,\mathcal{R}(\theta; \theta_{s-1}, \mathcal{M}_{s-1})\right], \qquad \lambda \geq 0$$

ℒnew lo phần linh hoạt, ℛ lo phần ổn định; λ lớn thì mô hình ổn định hơn nhưng học cái mới chậm hơn. Có ba họ phương pháp chống quên [@parisi2019]: ôn tập (*replay*) giữ một ít mẫu cũ và học lại [@rolnick2019]; ràng buộc trọng số phạt việc thay đổi các trọng số quan trọng với nhiệm vụ cũ, tiêu biểu là EWC [@kirkpatrick2017]; và mở rộng kiến trúc. Đồ án dùng replay vì chỉ cần thêm lời gọi học, áp dụng được nguyên vẹn cho cả mô hình tuyến tính lẫn mô hình cây. Trong P3, ℛ là mất mát trên các mẫu ôn lại từ bộ nhớ, còn phản ứng khi drift dịch cán cân về phía linh hoạt trong một thời gian ngắn.

### Experience replay và bộ nhớ

Experience replay giữ một bộ nhớ nhỏ ℳ gồm các mẫu cũ và cho mô hình học lại chúng cùng dữ liệu mới [@rolnick2019; @chaudhry2019]. Đây là trường hợp riêng của mục tiêu ổn định – linh hoạt ở trên, với ℛ là mất mát trên bộ nhớ [@wang2024]:

$$\mathcal{L}_{replay}(\theta) = \mathcal{L}_{new}(\theta) + \lambda \sum_{(x, y) \in \mathcal{M}} \ell(f_\theta(x), y)$$

Trong thiết lập trực tuyến, mục tiêu này được tối ưu ngẫu nhiên: mỗi bước, mô hình học mẫu mới cùng một nhóm nhỏ mẫu rút từ bộ nhớ [@chaudhry2019]. Tỉ lệ mẫu cũ trong một lần cập nhật là *r* = *b*old / (*b*old + *b*new), với *b*old là số mẫu cũ và *b*new là số mẫu mới; *r* càng lớn thì tri thức cũ càng được giữ nhưng dữ liệu mới chiếm càng ít phần. Trong P3, mỗi phiên học 1 mẫu mới rồi ôn *k* = 2 mẫu cũ, nên *r* = 2/3; trong giai đoạn học tăng cường sau drift, mẫu mới được học 2 lần nên *r* = 1/2. Hàm mất mát trên một mẫu của SGD là hàm Huber với δ = 1,35 [@huber1964], tính trên nhãn đã chia độ biến động *y*ₜ/σ²⁰ₜ.

Bộ nhớ có dung lượng cố định *K* trong khi dòng dữ liệu không biết trước độ dài. Lấy mẫu hồ chứa (*reservoir sampling*) giữ một mẫu ngẫu nhiên đều gồm *K* phần tử từ *n* phần tử đã thấy [@vitter1985]: *K* phần tử đầu được đưa thẳng vào bộ nhớ; với phần tử thứ *n* > *K*, rút *j* ngẫu nhiên đều trong {1, …, *n*}, nếu *j* ≤ *K* thì phần tử mới thay vào ô *j*, nếu không thì bỏ qua. Sau *n* phần tử, mỗi phần tử đã thấy nằm trong bộ nhớ với cùng xác suất *K*/*n*, nên mẫu đến sớm hay muộn có cơ hội ngang nhau mà không cần lưu toàn bộ lịch sử. Đây là cách chọn mẫu chuẩn cho replay trong học liên tục trực tuyến [@chaudhry2019]. Trong P3, mỗi đoạn nhớ là một reservoir riêng với *K* = 500 mẫu.

Bộ nhớ theo giai đoạn (*episodic memory*) có thể chia theo giai đoạn, mỗi giai đoạn giữ phần nhớ riêng [@lopezpaz2017]. P3 dùng ý này trong thiết lập không biết ranh giới, với ranh giới là các lần drift được xác nhận. Đoạn 0 chứa dữ liệu huấn luyện ban đầu (2003–2008); mỗi lần xác nhận drift, đoạn hiện tại đóng lại và một đoạn mới mở ra. Mẫu ôn chỉ rút từ các đoạn đã đóng, vì mẫu của đoạn đang mở thuộc chế độ hiện tại mà mô hình đang học trực tiếp. Mẫu *i* trong bộ nhớ thuộc phiên *t*ᵢ có tuổi *a*ᵢ = *t* − *t*ᵢ ở phiên hiện tại *t*; trọng số và xác suất rút là:

$$w_i = \max(w_{min},\, e^{-\gamma a_i}), \qquad p_i = \frac{w_i}{\sum_j w_j}$$

Mỗi phiên rút *k* mẫu không lặp theo *p*ᵢ. Trọng số giảm theo hàm mũ, tương tự hệ số mờ dần (*fading factor*) trong đánh giá dòng dữ liệu [@gama2013], giúp ưu tiên quá khứ gần (linh hoạt); mức sàn *w*min bảo đảm chế độ rất cũ vẫn được ôn (ổn định). Trọng số giảm còn một nửa sau ln 2/γ phiên và chạm sàn sau ln(1/*w*min)/γ phiên. Với γ = 0,0005 và *w*min = 0,05 trong đồ án, trọng số giảm một nửa sau khoảng 1.386 phiên (khoảng 5,5 năm giao dịch) và chạm sàn sau khoảng 5.991 phiên.

### Phát hiện ranh giới giai đoạn

Trong thiết lập không biết ranh giới, mô hình phải tự quyết định khi nào dữ liệu đã sang giai đoạn mới [@aljundi2019]. Mọi bộ phát hiện đều đánh đổi giữa báo động lạc (báo khi không có thay đổi) và độ trễ phát hiện (số phiên từ lúc thay đổi đến lúc báo). P3 dùng hai bộ phát hiện thay đổi trên dòng số là ADWIN và Page – Hinkley.

ADWIN (*ADaptive WINdowing*) giữ một cửa sổ *W* gồm các giá trị gần nhất, có độ dài thay đổi [@bifet2007]. Với mọi cách cắt *W* thành hai cửa sổ con liền nhau *W*₀ (cũ) và *W*₁ (mới) có độ dài *n*₀, *n*₁, ADWIN báo thay đổi và bỏ *W*₀ khi:

$$|\hat{\mu}_{W_0} - \hat{\mu}_{W_1}| \geq \epsilon_{cut}, \qquad \epsilon_{cut} = \sqrt{\frac{1}{2m}\ln\frac{4}{\delta'}}, \qquad m = \frac{1}{1/n_0 + 1/n_1}, \qquad \delta' = \frac{\delta}{n}$$

với *n* = |*W*| và δ là mức tin cậy. Ngưỡng này đến từ bất đẳng thức Hoeffding cho dữ liệu bị chặn [@hoeffding1963], nên xác suất báo động lạc bị chặn bởi δ. Cửa sổ tự dài ra khi dữ liệu ổn định và co lại khi có thay đổi. Trong đồ án, δ = 0,05; ADWIN chạy trên độ lớn sai số dự báo (đã chia thang về đoạn [0, 1]) và trên độ lớn lợi suất.

Kiểm định Page – Hinkley [@page1954; @hinkley1971] theo dõi tổng tích lũy của độ lệch so với trung bình. Để phát hiện trung bình tăng:

$$m_T = \sum_{t=1}^{T}(x_t - \bar{x}_T - \delta), \qquad M_T = \min_{1 \leq t \leq T} m_t, \qquad m_T - M_T > \lambda$$

trong đó x̄T là trung bình của *T* giá trị đầu, δ là mức thay đổi bỏ qua được và λ là ngưỡng báo động; để phát hiện trung bình giảm, áp dụng cho −*x*ₜ. Đồ án dùng một bộ một phía trên độ lớn sai số (δ = 0,005, λ = 25) và một cặp hai phía trên lợi suất đã chuẩn hóa (δ = 0,05, λ = 40, chọn trên dữ liệu giả lập để tỉ lệ báo động lạc không quá 5%).

Ngoài hai bộ trên, kiểm định Kolmogorov–Smirnov hai mẫu so sánh phân phối từng đặc trưng giữa cửa sổ tham chiếu và cửa sổ gần nhất bằng khoảng cách lớn nhất giữa hai hàm phân phối tích lũy; do kiểm 21 đặc trưng cùng lúc nên dùng ngưỡng hiệu chỉnh Bonferroni α/21. Kiểm định này phát hiện drift ảo ở đầu vào và chỉ dùng để cảnh báo, không dùng để xác nhận ranh giới.

Gọi *n* là số phiên P3 đã học và *n*last là thời điểm của lần xác nhận trước. Một phiên được coi là ranh giới giai đoạn khi có ít nhất một bộ phát hiện báo động và đồng thời:

$$n > W_{warm} \quad \mathrm{và} \quad n - n_{last} > C_{cool}$$

Giai đoạn khởi động *W*warm tránh báo động khi bộ phát hiện chưa đủ dữ liệu; giai đoạn nghỉ *C*cool tránh một thay đổi bị đếm nhiều lần. Đồ án dùng *W*warm = 200 và *C*cool = 50 phiên.

Một giới hạn lý thuyết quan trọng: độ trễ phát hiện tối thiểu của mọi bộ phát hiện tỉ lệ nghịch với lượng thông tin mỗi phiên mang về thay đổi. Với lợi suất ngày có R² chỉ vài phần trăm, thay đổi của quan hệ cần hàng trăm đến hàng nghìn phiên mới phát hiện được, trong khi thay đổi độ biến động lộ ra sau vài tuần. Vì vậy trong thực tế, các bộ phát hiện dựa trên sai số chủ yếu bắt được các đợt biến động tăng.

### Phản ứng khi xác nhận ranh giới

Khi một ranh giới được xác nhận, P3 làm ba việc. Cả ba đều dịch cán cân ổn định – linh hoạt về phía linh hoạt trong một thời gian ngắn rồi trả lại như cũ.

Thứ nhất, P3 mở đoạn nhớ mới: đoạn nhớ hiện tại đóng lại và trở thành nguồn mẫu ôn, một reservoir mới bắt đầu cho giai đoạn mới. Đây là cách tách bộ nhớ theo giai đoạn [@lopezpaz2017], với ranh giới do mô hình tự ước lượng thay vì được cho trước [@aljundi2019]. Các bộ phát hiện cũng được khởi động lại để đo thay đổi so với giai đoạn mới.

Thứ hai, P3 đặt lại trung bình Polyak. Dự báo dùng trung bình của các tham số qua thời gian thay vì tham số ở bước cuối, giúp giảm nhiễu của gradient ngẫu nhiên [@polyak1992]. P3 dùng dạng trung bình trượt hàm mũ:

$$\bar{\theta}_t = \beta\,\bar{\theta}_{t-1} + (1 - \beta)\,\theta_t$$

Trung bình này nhớ tham số của khoảng 1/(1 − β) bước gần nhất, nên ngay sau một thay đổi nó vẫn kéo dự báo về phía quan hệ cũ. Vì vậy khi xác nhận ranh giới, P3 đặt lại θ̄ₜ ← θₜ. Với β = 0,95 trong đồ án, trọng số trong trung bình giảm còn một nửa sau ln 0,5 / ln 0,95 ≈ 13,5 phiên.

Thứ ba, P3 học tăng cường trên mẫu mới: trong *N* phiên sau ranh giới, mẫu mới được học *m* lần thay vì 1 lần. Với bước học nhỏ, *m* bước liên tiếp trên cùng một mẫu xấp xỉ một bước với bước học *m*η, nên cách làm này tương đương tạm thời tăng bước học trên dữ liệu mới. Ý tưởng tăng lại bước học khi dữ liệu chuyển sang phân phối mới, kết hợp với replay dữ liệu cũ, được dùng trong học liên tục ở quy mô lớn [@ibrahim2024]. Đồ án dùng *m* = 2 và *N* = 50 phiên; trong giai đoạn này tỉ lệ replay giảm từ 2/3 xuống 1/2.

### Đo mức quên

Học liên tục được đánh giá bằng ma trận kết quả *R* ∈ ℝ^(*T*×*T*), trong đó *R*ᵢ,ⱼ là hiệu năng trên tập kiểm tra của giai đoạn *j*, đo bằng mô hình ngay sau khi học xong giai đoạn *i* [@lopezpaz2017]. Hàng *i* cho biết mô hình nhớ các giai đoạn ra sao tại thời điểm *i*; đường chéo *R*ⱼ,ⱼ là hiệu năng ngay sau khi học giai đoạn *j*. Chỉ số chuyển giao ngược (*backward transfer*, BWT) đo ảnh hưởng của việc học các giai đoạn sau lên hiệu năng ở các giai đoạn trước [@lopezpaz2017]:

$$BWT = \frac{1}{T - 1}\sum_{j=1}^{T-1}(R_{T,j} - R_{j,j})$$

Với thước đo dạng độ chính xác, BWT âm nghĩa là đã quên; với thước đo dạng sai số như MAE thì ngược dấu. Vì vậy đồ án viết mức quên của từng giai đoạn là:

$$F_j = R_{T,j} - R_{j,j}, \qquad j = 1, \ldots, T - 1$$

trong đó *F*ⱼ > 0 nghĩa là sai số trên chế độ *j* tăng lên sau khi học các chế độ sau, tức là đã quên; trung bình các *F*ⱼ chính là BWT áp cho MAE. Trong đồ án, *T* = 8 chế độ thị trường của thiết kế A (2009–2026), hiệu năng đo bằng MAE. Tập kiểm tra của mỗi chế độ là các phiên "đề thi": cứ 10 phiên thì 1 phiên được chấm điểm nhưng không pipeline nào được học, để có một tập kiểm tra mà mô hình không nhìn thấy khi học. Mức quên được tính cho P2 và P3 để kiểm tra replay có làm giảm quên so với học trực tuyến thuần hay không; P1 không học thêm nên *F*ⱼ = 0 theo định nghĩa.

Bảng @tab:tomtatcl tóm tắt các khái niệm trên và thành phần tương ứng trong P3.

Bảng: Các khái niệm học liên tục và thành phần tương ứng trong P3 {#tab:tomtatcl}
| Khái niệm | Thành phần trong P3 |
|---|---|
| Domain-IL, trực tuyến, không biết ranh giới [@vandeven2022; @aljundi2019] | Một bài toán hồi quy, học mỗi phiên một lần, ranh giới tự ước lượng |
| Concept drift [@gama2014; @morenotorres2012] | Ba dòng theo dõi: sai số, lợi suất, đặc trưng |
| Quên nghiêm trọng [@mccloskey1989; @french1999] | Lý do thêm replay vào học trực tuyến |
| Ổn định – linh hoạt [@mermillod2013] | Cân bằng giữa replay và phản ứng khi drift |
| Experience replay [@rolnick2019; @chaudhry2019] | *k* = 2 mẫu cũ mỗi phiên, *r* = 2/3 |
| Lấy mẫu hồ chứa [@vitter1985] | Mỗi đoạn nhớ *K* = 500 mẫu |
| Bộ nhớ theo giai đoạn [@lopezpaz2017] | Mở đoạn nhớ mới ở mỗi drift, lấy mẫu theo tuổi |
| ADWIN, Page – Hinkley [@bifet2007; @page1954; @hinkley1971] | Phát hiện ranh giới, xác nhận theo quy tắc khởi động và nghỉ |
| Trung bình Polyak [@polyak1992] | β = 0,95, đặt lại khi drift |
| Tăng bước học sau thay đổi [@ibrahim2024] | Học mẫu mới *m* = 2 lần trong *N* = 50 phiên |
| Ma trận kết quả, BWT [@lopezpaz2017] | Ma trận quên 8 × 8 theo MAE, mức quên *F*ⱼ |

## Lý thuyết về XAI

### Khái niệm và phân loại

Trí tuệ nhân tạo có thể giải thích (XAI) là lĩnh vực nghiên cứu nhằm làm cho mô hình AI minh bạch, hiểu được và đáng tin cậy với con người [@arrieta2020]. Các phương pháp XAI được phân loại theo phạm vi – giải thích toàn cục (hành vi tổng thể của mô hình) và giải thích cục bộ (một dự báo cụ thể) – và theo tính phụ thuộc mô hình: phương pháp không phụ thuộc mô hình như LIME [@ribeiro2016], SHAP KernelExplainer, và phương pháp đặc thù khai thác cấu trúc mô hình như SHAP cho cây [@lundberg2020] hay đóng góp tuyến tính.

Trong đồ án, XAI đảm nhận hai nhiệm vụ: giải thích dự báo tại mỗi phiên (đặc trưng nào đang đẩy dự báo lên hay xuống, tổng hợp thành concept thị trường), và theo dõi sự thay đổi của giải thích theo thời gian khi mô hình học trực tuyến.

### Giá trị Shapley và SHAP

SHAP dựa trên giá trị Shapley của lý thuyết trò chơi hợp tác [@shapley1953; @lundberg2017]: các đặc trưng là "người chơi" cùng tạo ra "phần thưởng" là giá trị dự báo; giá trị Shapley chia phần thưởng công bằng theo đóng góp biên của mỗi người chơi trong mọi liên minh. Với mô hình *f*, tập đặc trưng *F* và quan sát **x**, giá trị Shapley của đặc trưng *i* là:

$$\phi_i = \sum_{S \subseteq F \setminus \{i\}} \frac{|S|!\,(|F| - |S| - 1)!}{|F|!}\left[f_{S \cup \{i\}}(x_{S \cup \{i\}}) - f_S(x_S)\right]$$

Giá trị Shapley là cách phân bổ duy nhất thỏa mãn đồng thời bốn tính chất: hiệu quả (tổng các φᵢ bằng chênh lệch giữa dự báo và kỳ vọng), đối xứng, vô hiệu (đặc trưng không đóng góp nhận giá trị 0) và cộng tính [@lundberg2017].

Tính chính xác giá trị Shapley có độ phức tạp O(2^*d*). Tuy nhiên với mô hình tuyến tính *f*(**x**) = **w**ᵀ**x** + *b* và các đặc trưng độc lập, giá trị Shapley có dạng đóng [@lundberg2017]:

$$\phi_i = w_i\,(x_i - \mathbb{E}[x_i])$$

Do mọi đặc trưng được chuẩn hóa z-score với thống kê tính trên đoạn trước kiểm tra nên E[*xᵢ*] = 0, công thức rút gọn thành φᵢ(*t*) = *wᵢ*(*t*)·*xᵢ*(*t*). Đây là giá trị Shapley chính xác, không cần xấp xỉ và tính được tức thì trong vòng lặp trực tuyến. Vì trọng số *wᵢ*(*t*) thay đổi theo từng phiên, chuỗi φᵢ(*t*) cho thấy từng bước mô hình đang dịch trọng tâm sang nhóm thông tin nào – điều mà mô hình offline đóng băng không thể có.

### Context Engine: giải thích ở mức khái niệm thị trường

Giải thích theo 21 đặc trưng chính xác nhưng khó đọc với người dùng tài chính, vốn suy nghĩ theo khái niệm như "USD mạnh hay yếu", "lãi suất thực tăng hay giảm". Context Engine gom các đặc trưng thành 10 concept thị trường và tính điểm cho từng concept. Hình @fig:context_engine minh họa bốn bước xử lý.

![Các bước của Context Engine: từ đặc trưng đến lời giải thích](figures/context_engine.png)

Bốn bước trong Hình @fig:context_engine là: (1) từ vector 21 đặc trưng đã chuẩn hóa *x*(*t*), tính đóng góp SHAP tuyến tính φᵢ(*t*) = *wᵢ*(*t*)·*xᵢ*(*t*); (2) gom các đóng góp theo 10 concept thành điểm *score*(*c*) = |Σᵢ∈c φᵢ|, kèm chiều kỳ vọng *expected_sign*; (3) đóng gói điểm concept, đặc trưng nổi bật và câu bằng chứng sinh từ mẫu thành Explanation Object dạng JSON; (4) LLM diễn đạt Explanation Object thành câu văn, có guardrail kiểm tra để câu trả lời không chứa số liệu nằm ngoài Explanation Object.

Điểm đóng góp của concept *c* tại phiên *t* là trị tuyệt đối của tổng có dấu các đóng góp thành phần; tỉ phần của concept là điểm đó chia cho tổng điểm mọi concept:

$$score(c, t) = \left|\sum_{i \in c} w_i(t)\,x_i(t)\right|, \qquad share(c, t) = \frac{score(c, t)}{\sum_{c'} score(c', t)}$$

Phải cộng có dấu trước khi lấy trị tuyệt đối để giữ hiệu ứng triệt tiêu bên trong concept; nếu cộng trị tuyệt đối từng đặc trưng, concept có nhiều đặc trưng sẽ bị thổi phồng. Mỗi đặc trưng còn được gán chiều tác động kỳ vọng theo lý thuyết kinh tế (*expected_sign*: +1 có lợi cho giá vàng, −1 bất lợi, 0 không rõ). Đối chiếu dấu trọng số học được với chiều kỳ vọng cho biết khi nào mô hình đang dùng một tín hiệu theo chiều ngược lý thuyết.

Với góc nhìn toàn cục, tổng trọng số theo concept *W*c(*t*) = Σᵢ∈c *wᵢ*(*t*) cho biết dự báo thay đổi bao nhiêu đơn vị nhãn chuẩn hóa khi mọi đặc trưng của concept cùng tăng một độ lệch chuẩn – tức độ nhạy của mô hình với từng nhóm thông tin.

### Theo dõi sự thay đổi của giải thích

Ngoài theo dõi sai số, hệ thống theo dõi đường đi của *W*c(*t*) qua các phiên. Ba dấu hiệu đáng chú ý gồm: trọng số concept đổi chiều so với lý thuyết; độ lớn thay đổi đột ngột quanh các mốc drift (mô hình đang học lại sau cú sốc); và sự đánh đổi giữa các concept (một concept tăng, một concept giảm cùng lúc, tức mô hình dịch nguồn thông tin dựa vào). Đây là công cụ đo trực tiếp hiệu ứng của học liên tục lên cơ chế nội tại của mô hình.

### Sinh lời giải thích bằng ngôn ngữ tự nhiên

Kết quả của Context Engine được đóng gói thành đối tượng giải thích (*Explanation Object*) dạng JSON gồm dự báo, danh sách concept theo thứ tự đóng góp, các đặc trưng thành phần kèm giá trị và câu bằng chứng sinh từ mẫu (ví dụ "Lợi suất 2 năm giảm 0,15 điểm % trong tuần"), cờ đồng thuận với lý thuyết và trạng thái drift. LLM nhận đối tượng này và diễn đạt theo thứ tự cố định: dự báo, các yếu tố chính, độ tin cậy, lời miễn trừ trách nhiệm, với các ràng buộc đã nêu ở mục 2.1.4.

## Kết luận chương

Chương 2 đã trình bày nền tảng lý thuyết cho toàn bộ hệ thống: nguyên tắc thu thập dữ liệu tại-thời-điểm và tác tử AI có kiểm soát; bốn mô hình học được theo từng mẫu gồm SGD với hàm Huber, Passive-Aggressive, ARF và SGBR; nguyên lý học trực tuyến và đánh giá tuần tự; concept drift, các bộ phát hiện ADWIN, Page-Hinkley, KS và kỹ thuật replay chống quên; cuối cùng là giá trị Shapley, dạng đóng cho mô hình tuyến tính và Context Engine ánh xạ đặc trưng sang concept thị trường. Chương 3 trình bày cách hiện thực hóa các nội dung này và kết quả thực nghiệm.

# Xây dựng hệ thống và đánh giá thực nghiệm

## Xây dựng bộ dữ liệu

### Quy trình thu thập dữ liệu

Bộ dữ liệu được thu thập hoàn toàn từ các nguồn công khai, miễn phí bởi agent thu thập dữ liệu của module 1 (Hình @fig:luong_du_lieu_m1). Agent gồm các bộ thu (*collector*) cho từng nguồn, được lập lịch chạy tự động lúc 00:30 giờ New York từ thứ Ba đến thứ Bảy (khoảng 11:30–12:30 giờ Việt Nam), tức sau khi giá của phiên thứ Hai đến thứ Sáu đã chốt; mỗi lần chạy chỉ tải phần dữ liệu mới, ghi nhật ký vào bảng `ingest_log` và dựng lại bảng đặc trưng. Bảng @tab:nguon liệt kê 14 chuỗi thô được dùng để xây dựng đặc trưng cho mô hình.

![Luồng thu thập, xử lý và lưu trữ dữ liệu của module 1](figures/luong_du_lieu_m1.png)

Các bước đánh số trong Hình @fig:luong_du_lieu_m1 như sau:

1. Bảy nguồn được thu bởi bộ Collector: Yahoo Finance (GC=F, SI=F, DXY, CL=F, ^GSPC), FRED hoặc Bộ Tài chính Mỹ (DFII10, DGS2, T10YIE), NY Fed (EFFR), chỉ số GPR ngày của Caldara–Iacoviello, lượng vàng nắm giữ của quỹ SPDR GLD (tấn), báo cáo CFTC COT (vị thế đầu cơ) và GDELT (thống kê sự kiện theo ngày). Collector được lập lịch bằng APScheduler, chạy lúc 00:30 giờ New York từ thứ Ba đến thứ Bảy.
2. Dữ liệu thô được ghi vào các bảng `raw_market_quotes`, `raw_macro`, `raw_gpr` và `gdelt_events_daily` của SQLite.
3. Bộ Cleaner căn mọi chuỗi theo lịch phiên vàng, áp độ trễ công bố của từng nguồn, chỉ điền tiếp giá trị trước (*forward fill*) tối đa 3 phiên và không điền ngược (*backward fill*).
4. Quality Gate kiểm tra khoảng trống, giá trị bất thường và rò rỉ thông tin tương lai.
5. Dữ liệu đạt kiểm tra được dùng để tính 21 đặc trưng và nhãn, rồi ghi vào Feature Store dưới hai dạng: tệp Parquet/CSV kèm tệp mô tả phiên bản, và bảng `features_daily` trong chính cơ sở dữ liệu SQLite chứa dữ liệu thô. Bảng `features_daily` được thay toàn bộ trong một giao dịch ở mỗi lần cập nhật, nên bên đọc không bao giờ thấy bảng ghi dở, và nếu ghi lỗi thì dữ liệu cũ được giữ nguyên.
6. Module 3 đọc bảng `features_daily` ở chế độ chỉ đọc để dự báo hằng ngày; AI Agent và web đọc kho đặc trưng để hiển thị dữ liệu thị trường.

Bảng: Các chuỗi dữ liệu thô và nguồn thu thập {#tab:nguon}
| STT | Chuỗi | Nguồn (mã) | Tần suất / độ trễ dùng |
|:---:|---|---|---|
| 1 | Giá vàng tương lai COMEX | Yahoo Finance (GC=F) | Ngày / 0 |
| 2 | Giá bạc tương lai | Yahoo Finance (SI=F) | Ngày / 1 ngày |
| 3 | Lãi suất thực 10 năm (TIPS) | FRED (DFII10) | Ngày / 1 ngày |
| 4 | Lợi suất trái phiếu 2 năm | FRED (DGS2) | Ngày / 1 ngày |
| 5 | Lãi suất quỹ liên bang hiệu dụng | NY Fed (EFFR) | Ngày làm việc / 1 ngày |
| 6 | Chỉ số đồng USD | Yahoo Finance (DX-Y.NYB) | Ngày / 1 ngày |
| 7 | Lạm phát kỳ vọng 10 năm | FRED (T10YIE) | Ngày / 1 ngày |
| 8 | Dầu thô WTI | Yahoo Finance (CL=F) | Ngày / 1 ngày |
| 9 | Chỉ số S&P 500 | Yahoo Finance (^GSPC) | Ngày / 1 ngày |
| 10–12 | Chỉ số rủi ro địa chính trị ngày: tổng, đe dọa, hành động | Caldara – Iacoviello (GPRD) [@caldara2022] | Ngày, cả cuối tuần / 1 ngày |
| 13 | Lượng vàng quỹ SPDR GLD nắm giữ (tấn) | SPDR Gold Shares | Ngày, từ 18/11/2004 / 1 ngày |
| 14 | Vị thế ròng đầu cơ vàng COMEX / hợp đồng mở | CFTC COT (088691) | Tuần / 7 ngày |

Bên cạnh 14 chuỗi số trên, agent còn thu thập thống kê sự kiện theo ngày từ GDELT để tham khảo; đồ án không thu thập nội dung tin bài. Một số chi tiết kỹ thuật đáng chú ý: khi FRED từ chối kết nối, hệ thống tự chuyển sang dữ liệu gốc của Bộ Tài chính Mỹ; máy chủ CFTC chặn các yêu cầu giả trình duyệt nên agent khai báo đúng tên ứng dụng; giá dầu âm ngày 20/04/2020 được giữ nguyên ở dữ liệu thô và xử lý ở bước tính đặc trưng.

### Định nghĩa các thuộc tính của dữ liệu

Từ 14 chuỗi thô, hệ thống xây dựng 21 đặc trưng, đều ở dạng lợi suất hoặc chênh lệch để có tính dừng tốt hơn, và gán mỗi đặc trưng vào một trong 10 concept thị trường. Danh sách được chốt trước khi chạy đánh giá trên đoạn kiểm tra và không thay đổi sau khi đã xem kết quả, nhằm tránh chọn lọc dữ liệu (*data snooping*). Bảng @tab:dactrung trình bày định nghĩa các đặc trưng.

Bảng: Định nghĩa 21 đặc trưng và 10 concept thị trường {#tab:dactrung}
| Concept | Đặc trưng | Ý nghĩa | Chiều kỳ vọng |
|---|---|---|:---:|
| Market Momentum | ret_1, mom_2, mom_5, vol_20 | Lợi suất vàng 1, 2, 5 phiên và độ lệch chuẩn 20 phiên | 0 |
| Precious Metals | silver_ret_5, gold_silver_ratio_chg_5 | Lợi suất bạc 5 phiên; thay đổi tỉ lệ vàng/bạc | + / 0 |
| Real Yield Pressure | real_yield_diff_1, real_yield_diff_5 | Thay đổi lãi suất thực 10 năm trong 1 và 5 phiên | − |
| Monetary Policy | y2_diff_5, fed_expect_spread, fed_expect_spread_diff_5 | Thay đổi lợi suất 2 năm; chênh lệch 2 năm − EFFR (kỳ vọng Fed) và thay đổi của nó | − |
| USD Strength | dxy_ret_1, dxy_ret_5 | Lợi suất chỉ số USD 1 và 5 phiên | − |
| Inflation Pressure | breakeven_diff_5, oil_ret_5 | Thay đổi lạm phát kỳ vọng; lợi suất dầu 5 phiên | + |
| Risk Sentiment | sp500_ret_5 | Lợi suất S&P 500 trong 5 phiên | − |
| Geopolitical Risk | gpr_ratio_30, gpr_threat_minus_act | GPR so với mức nền 30 ngày; chênh lệch chỉ số đe dọa và hành động | + |
| Investment Demand | gld_flow_5 | Thay đổi lượng vàng quỹ GLD nắm giữ trong 5 phiên | + |
| Speculative Positioning | cftc_net, cftc_net_chg_4w | Vị thế ròng đầu cơ / hợp đồng mở; thay đổi 4 tuần | 0 / + |

Nhãn của mô hình là `target_return` = ln(*P*ₜ₊₁/*P*ₜ). Để nhãn có thang đo ổn định qua các thời kỳ biến động khác nhau, mô hình học nhãn đã chia cho độ lệch chuẩn 20 phiên gần nhất (chỉ dùng quá khứ), sau đó dự báo được nhân ngược lại để về thang gốc:

$$\tilde{y}_t = \frac{y_t}{\sigma^{20}_t}, \qquad \hat{y}_t = \hat{\tilde{y}}_t \cdot \sigma^{20}_t$$

### Phân tích đặc trưng và thách thức của dữ liệu

Bộ dữ liệu chốt cho thực nghiệm gồm 5.957 phiên có đặc trưng, từ 18/02/2003 đến 06/11/2026, không còn giá trị thiếu sau xử lý. Hình @fig:gia_vang_che_do thể hiện giá vàng trong toàn giai đoạn cùng tám chế độ thị trường được dùng để phân tích kết quả: (1) hồi phục sau khủng hoảng 2009–2011, (2) giảm dài 2011–2015, (3) đi ngang biến động thấp 2016–2018, (4) tăng khi lãi suất thực giảm 2019–02/2020, (5) cú sốc COVID 03–04/2020, (6) hậu COVID nới lỏng tiền tệ 2020–2021, (7) Fed siết lãi suất 2022–2023, (8) liên tiếp lập đỉnh từ 2024.

![Giá vàng 2003–2026 và tám chế độ thị trường dùng để phân tích](figures/gia_vang_che_do.png)

Hình @fig:phan_phoi_loi_suat và Bảng @tab:thongke cho thấy các đặc điểm điển hình của lợi suất tài chính: trung bình rất nhỏ so với độ lệch chuẩn, lệch trái và đuôi dày (độ nhọn dư khoảng 6), độ biến động thay đổi mạnh theo cụm thời gian.

![Phân phối lợi suất log ngày và độ biến động 20 phiên](figures/phan_phoi_loi_suat.png)

Bảng: Thống kê mô tả lợi suất log ngày của vàng (2003–2026) {#tab:thongke}
| Chỉ tiêu | Giá trị |
|---|---|
| Số phiên | 5.956 |
| Trung bình | 0,041%/phiên |
| Độ lệch chuẩn | 1,155%/phiên |
| Độ lệch (skewness) | −0,49 |
| Độ nhọn dư (excess kurtosis) | 6,03 |
| Nhỏ nhất / lớn nhất | −11,41% / +8,64% |

Hình @fig:tuong_quan_21_dac_trung là ma trận tương quan của 21 đặc trưng. Cặp tương quan cao nhất là silver_ret_5 với gold_silver_ratio_chg_5 (0,87), tiếp đến ret_1 với mom_2 (0,70) và y2_diff_5 với fed_expect_spread_diff_5 (0,69). Tương quan cùng thời điểm giữa từng đặc trưng với nhãn đều rất thấp, cao nhất chỉ 0,027 (silver_ret_5).

![Ma trận tương quan của 21 đặc trưng](figures/tuong_quan_21_dac_trung.png)

Từ phân tích trên, có thể rút ra các thách thức của dữ liệu: (1) tín hiệu cực yếu, nên mọi so sánh phải đối chiếu với mốc ngây thơ và kiểm định ý nghĩa thống kê; (2) đuôi dày và cụm biến động, cần hàm mất mát bền vững (Huber) và chuẩn hóa nhãn theo độ biến động; (3) một số đặc trưng tương quan cao với nhau, làm đóng góp riêng lẻ của từng đặc trưng kém ổn định – đây cũng là lý do giải thích ở mức concept có ý nghĩa hơn; (4) các chuỗi khác tần suất và độ trễ công bố, đòi hỏi căn lịch nghiêm ngặt.

### Quy trình chuẩn hóa, xử lý và lưu trữ dữ liệu

Quy trình xử lý gồm các bước sau:

1. Căn lịch theo phiên vàng; loại bốn phiên sàn không chốt giá nhưng nguồn vẫn ghi dữ liệu (04/09/2006, 02/01/2007, 23/11/2023, 04/07/2025).
2. Áp độ trễ công bố cho từng chuỗi theo Bảng @tab:nguon; chỉ số GPR có số liệu cuối tuần được gộp vào phiên kế tiếp bằng giá trị lớn nhất.
3. Điền tiến có giới hạn, không điền lùi; chuỗi bắt đầu muộn (GLD) để trống trước ngày bắt đầu và đặt đặc trưng bằng 0 trong giai đoạn quỹ mới được bơm vốn.
4. Tính 21 đặc trưng và nhãn; kiểm tra tự động bằng bộ test chống rò rỉ (đổi nhãn tương lai không làm đổi dự báo quá khứ).
5. Chuẩn hóa z-score với trung bình và độ lệch chuẩn tính chỉ trên đoạn trước kiểm tra, rồi kẹp trong khoảng [−3, 3]. Bộ chuẩn hóa được đóng băng trong đoạn kiểm tra để không để thông tin tương lai lọt vào và để cả ba pipeline có cùng đầu vào.

Về lưu trữ, dữ liệu thô, đặc trưng và dữ liệu phục vụ hệ thống được lưu trong CSDL SQLite với các bảng chính ở Bảng @tab:csdl. Bộ dữ liệu cho thực nghiệm được chốt thành ảnh chụp ngày 06/11/2026, đọc qua hàm có kiểm tra mã băm SHA-256, nên mọi kết quả ở mục 3.3 không đổi khi dữ liệu vận hành được cập nhật. Dữ liệu vận hành nằm ở bảng `features_daily`, là nguồn dữ liệu duy nhất mà module 3 dùng khi dự báo hằng ngày.

Bảng: Các bảng chính trong cơ sở dữ liệu của hệ thống {#tab:csdl}
| Bảng | Nội dung | Khóa chính |
|---|---|---|
| raw_market_quotes | Giá mở, cao, thấp, đóng, khối lượng theo tài sản | (date, asset) |
| raw_macro, raw_macro_vintage | Chuỗi vĩ mô và các phiên bản công bố | (date, series) |
| raw_gpr | Chỉ số GPR ngày: tổng, đe dọa, hành động | date |
| features_daily | Giá vàng, 21 đặc trưng, nhãn *target_return* (trống ở phiên cuối) và thời điểm dựng bảng *built_at*; thay toàn bộ trong một giao dịch mỗi lần cập nhật | date |
| gdelt_events_daily | Thống kê sự kiện GDELT theo ngày | date |
| event_calendar | Lịch sự kiện vĩ mô (FOMC, CPI, NFP) | (date, event) |
| unmatured_predictions | Dự báo chưa đáo hạn và lợi suất thực tế khi đáo hạn | prediction_id |
| ingest_log | Nhật ký mỗi lần thu thập | id |

### Phân chia dữ liệu

Dữ liệu được chia hoàn toàn theo thứ tự thời gian, không xáo trộn (Bảng @tab:chiadulieu). Giai đoạn 2003–2008 dùng để huấn luyện ban đầu và tinh chỉnh siêu tham số, trong đó tinh chỉnh học trên 2003–2006 và đánh giá thử trên 2007–2008. Đoạn kiểm tra chính (thiết kế A) kéo dài từ 02/01/2009 đến 05/11/2026 với 4.487 phiên. Để kiểm tra độ vững, bốn thiết kế phụ dời mốc bắt đầu chấm điểm (và đoạn học của P1) sang 2012, 2016, 2020 và 2024. Trong đoạn kiểm tra, cứ mỗi phiên thứ 10 được giữ làm "đề thi" không pipeline nào được học, dùng để đo mức quên.

Bảng: Các thiết kế phân chia dữ liệu {#tab:chiadulieu}
| Thiết kế | Đoạn kiểm tra | Số phiên | P1 học trên | P2, P3 |
|---|---|---|---|---|
| A (chính) | 02/01/2009 – 05/11/2026 | 4.487 | 2003–2008 | Học trực tuyến từ 2009, chấm từ đầu đoạn kiểm tra |
| B | 02/01/2024 – 05/11/2026 | 716 | 2003–2023 | Học trực tuyến từ 2009, chỉ chấm từ 2024 |
| S2012 | 02/01/2013 – 05/11/2026 | 3.481 | 2003–2012 | Học trực tuyến từ 2009, chỉ chấm từ 2013 |
| S2016 | 03/01/2017 – 05/11/2026 | 2.475 | 2003–2016 | Học trực tuyến từ 2009, chỉ chấm từ 2017 |
| S2020 | 04/01/2021 – 05/11/2026 | 1.469 | 2003–2020 | Học trực tuyến từ 2009, chỉ chấm từ 2021 |

## Thiết lập kịch bản thử nghiệm

### Cấu hình phần cứng và phần mềm

Bảng @tab:moitruong trình bày môi trường thực nghiệm. Phiên bản các thư viện được ghi tự động vào tệp thông tin của mỗi lượt chạy cùng mã commit và mã băm dữ liệu, bảo đảm tái lập được.

Bảng: Môi trường phần cứng và phần mềm {#tab:moitruong}
| Thành phần | Cấu hình |
|---|---|
| CPU | ==Intel Core i5-12500H, 12 nhân== |
| RAM | ==16 GB== |
| Hệ điều hành | ==Windows 11 64-bit== |
| Ngôn ngữ | Python 3.11.9; JDK 11+ (cho CapyMOA) |
| Thư viện mô hình | scikit-learn 1.9.1 (SGD, PA), CapyMOA 0.15.1 (ARF, SGBR, ADWIN, Page-Hinkley) |
| Xử lý dữ liệu | NumPy 2.4.6, pandas 2.3.3, SciPy 1.17.1 |
| Giải thích | shap (LinearExplainer), PyYAML |
| Lưu trữ | SQLite 3 |
| Tác tử và API | LangGraph, FastAPI, Uvicorn |
| Giao diện | Streamlit, Plotly |
| LLM | Claude (Anthropic API, mô hình mặc định claude-haiku-5-5), có chế độ mẫu câu dự phòng |

### Lựa chọn cấu hình thử nghiệm

Ba pipeline được so sánh (Hình @fig:ba_pipeline): P1 học trên đoạn huấn luyện rồi đóng băng; P2 từ cùng ảnh chụp mô hình học thêm một bước mỗi phiên khi nhãn của phiên trước được biết; P3 như P2 nhưng thêm ôn tập *k* mẫu cũ mỗi phiên và phản ứng khi phát hiện drift (mở đoạn nhớ mới, đặt lại trung bình Polyak, học tăng tốc *m* lần trong *N* phiên). Ngoài ra, hai biến thể đối chiếu của P3 được chạy bổ sung sau khi có kết quả chính: P3 không replay (*k* = 0) và P3-D8 (drift được báo đúng bảy lần đổi chế độ thị trường đã biết trước, thay cho bộ phát hiện).

![Ba pipeline được so sánh trong thực nghiệm](figures/ba_pipeline.png)

Trong Hình @fig:ba_pipeline, cả ba pipeline xuất phát từ cùng một ảnh chụp mô hình sau giai đoạn huấn luyện ban đầu 2003–2008 (khối Pretrain) và được chấm trên cùng tập kiểm tra 2009–2026 bằng bốn độ đo MAE, MSE, RMSE và DA (khối Đánh giá). P1 đóng băng mô hình và chỉ dự báo. P2 mỗi phiên dự báo, nhận nhãn trễ một phiên rồi học một bước. P3 làm như P2, thêm ôn tập *k* = 2 mẫu cũ mỗi phiên và bộ phát hiện drift; khi xác nhận drift, P3 mở đoạn nhớ mới, đặt lại trung bình Polyak và học tăng cường *m* = 2 lần trong *N* = 50 phiên.

Siêu tham số được tinh chỉnh trên giai đoạn 2003–2008 và dùng chung cho cả ba pipeline; tham số mà nhiều mô hình cùng có được đặt một giá trị chung (Bảng @tab:sieuthamso).

Bảng: Siêu tham số của các mô hình và lớp học liên tục {#tab:sieuthamso}
| Thành phần | Siêu tham số |
|---|---|
| SGD | Hàm Huber δ = 1,35; α = 10⁻⁴; η = 10⁻⁴ (bước hằng); 5 vòng pretrain; Polyak 0,95 |
| PA | PA-I, ε = 1,0; C = 0,001; 5 vòng pretrain; Polyak 0,95 |
| ARF | 30 cây; λ = 6; 60% đặc trưng mỗi lần tách; grace period 200; độ tin cậy tách 0,01 |
| SGBR | 10 vòng boosting; tốc độ học 1,0; mỗi bộ học gồm 10 cây FIMT-DD, 75% đặc trưng |
| Replay (P3) | k = 2 mẫu/phiên; Q = 500 mẫu/đoạn; decay = 0,0005; sàn f = 0,05 |
| Phản ứng drift (P3) | m = 2 lần học; N = 50 phiên; khởi động 200 phiên; nghỉ 50 phiên giữa hai lần drift |
| Bộ phát hiện | Quan hệ: ADWIN δ = 0,05 hoặc PH (δ = 0,005, λ = 25); trung bình lợi suất: 2 PH (δ = 0,05, λ = 40); độ biến động: ADWIN δ = 0,05; KS 21 đặc trưng cửa sổ 200 phiên (chỉ cảnh báo) |

Các cơ chế phát hiện drift có sẵn bên trong mô hình cây (Page-Hinkley của FIMT-DD, ADWIN từng cây của ARF) được tắt để mọi phản ứng với drift chỉ đến từ lớp P3 dùng chung cho cả bốn mô hình. Ngưỡng λ = 40 của bộ phát hiện trung bình lợi suất được hiệu chuẩn trên dữ liệu giả lập phân phối Student-t với tỉ lệ báo lạc không quá 5%.

### Các độ đo đánh giá

#### Độ đo cho mô hình dự đoán giá vàng

Mọi độ đo đều dựng từ sai số dự báo, là hiệu giữa giá trị thật và giá trị dự báo [@hyndman2006]:

$$e_t = y_t - \hat{y}_t, \qquad \hat{y}_t = \hat{\tilde{y}}_t \cdot \sigma^{20}_t$$

trong đó *t* là chỉ số phiên trong đoạn kiểm tra; *y*ₜ = ln(*P*ₜ₊₁/*P*ₜ) là lợi suất log thật từ phiên *t* sang phiên *t* + 1, với *P*ₜ là giá đóng cửa vàng; ŷₜ là dự báo trên thang gốc, đưa ra trước khi biết *y*ₜ; đầu ra của mô hình là dự báo cho nhãn đã chia độ biến động *y*ₜ/σ²⁰ₜ, với σ²⁰ₜ là độ lệch chuẩn của 20 lợi suất gần nhất. Mọi độ đo tính trên ŷₜ đã nhân lại σ²⁰ₜ, không tính trên nhãn đã chia, nên ba pipeline có cùng nhãn và cùng thang chấm. *e*ₜ > 0 nghĩa là dự báo thấp hơn thực tế. Sai số có dấu nên sai số dương và âm triệt tiêu khi cộng; vì vậy phải bỏ dấu (lấy trị tuyệt đối hoặc bình phương) trước khi gộp. Đánh giá tuần tự bảo đảm ŷₜ chỉ dùng thông tin đến phiên *t* [@gama2013].

Lợi suất ngày là số rất nhỏ (cỡ 0,01) nên kết quả được đổi sang phần trăm: MAE và RMSE có đơn vị % (cùng đơn vị với lợi suất), MSE có đơn vị %² (nhân 10⁴), còn DA là tỉ lệ phần trăm số phiên. Đổi đơn vị là nhân với hằng số dương nên không đổi thứ hạng giữa các dãy dự báo. Khi so hai giá trị, "điểm %" là hiệu tuyệt đối, còn "%" là hiệu tương đối.

Sai số tuyệt đối trung bình (MAE) là trung bình độ lớn của sai số; sai số bình phương trung bình (MSE) là trung bình bình phương sai số; RMSE là căn bậc hai của MSE [@hyndman2006]:

$$MAE = \frac{1}{N}\sum_{t=1}^{N}|e_t|, \qquad MSE = \frac{1}{N}\sum_{t=1}^{N}e_t^2, \qquad RMSE = \sqrt{MSE}$$

với *N* là số phiên chấm của thiết kế (4.487 ở thiết kế A). Bảng @tab:saiso8 minh họa cách tính trên tám phiên đầu của thiết kế A, dãy dự báo SGD + P2.

Bảng: Sai số của SGD + P2 ở tám phiên đầu thiết kế A (đơn vị %) {#tab:saiso8}
| Phiên | *y*ₜ | ŷₜ | *e*ₜ | Trị tuyệt đối *e*ₜ | *e*ₜ² (%²) |
|:---:|:---:|:---:|:---:|:---:|:---:|
| 02/01/2009 | −2,4886 | +0,0889 | −2,5775 | 2,5775 | 6,6434 |
| 05/01/2009 | +0,9521 | +0,1225 | +0,8295 | 0,8295 | 0,6881 |
| 06/01/2009 | −2,8481 | +0,0293 | −2,8774 | 2,8774 | 8,2796 |
| 07/01/2009 | +1,5104 | −0,1413 | +1,6517 | 1,6517 | 2,7280 |
| 08/01/2009 | +0,0468 | −0,0003 | +0,0471 | 0,0471 | 0,0022 |
| 09/01/2009 | −4,0612 | −0,0314 | −4,0298 | 4,0298 | 16,2392 |
| 12/01/2009 | −0,0244 | +0,0221 | −0,0464 | 0,0464 | 0,0022 |
| 13/01/2009 | −1,4617 | −0,0530 | −1,4087 | 1,4087 | 1,9844 |

Ví dụ phiên 02/01/2009: *e* = −2,4886 − 0,0889 = −2,5775%, tức dự báo tăng nhẹ nhưng vàng giảm mạnh. Dự báo có độ lớn cỡ 0,03–0,14%, nhỏ hơn lợi suất thật hàng chục lần, nên *e*ₜ gần như bằng *y*ₜ. Trên năm phiên đầu, tổng |*e*ₜ| là 7,9832 nên MAE = 1,5966%; tổng *e*ₜ² là 18,3413 nên MSE = 3,6683 %² và RMSE = 1,9153%.

Hai họ độ đo "thưởng" hai đại lượng khác nhau. Dự báo làm cực tiểu kỳ vọng của |*e*ₜ| là trung vị có điều kiện của *y*ₜ, còn dự báo làm cực tiểu kỳ vọng của *e*ₜ² là kỳ vọng có điều kiện [@gneiting2011; @hastie2009]. MAE tăng tuyến tính theo độ lớn sai số nên ít bị vài phiên cực đoan chi phối; MSE phạt sai số lớn gấp đôi nặng gấp bốn nên do vài phiên cực đoan quyết định [@hyndman2006; @armstrong1992]. Bảng @tab:cucdoan cho thấy điều này khi thêm phiên có |*e*ₜ| lớn nhất của cả đoạn kiểm tra (29/01/2026: *y* = −11,4060%, ŷ = +0,1075%, *e* = −11,5135%) vào năm phiên đầu.

Bảng: Ảnh hưởng của một phiên cực đoan lên MAE và MSE (SGD + P2) {#tab:cucdoan}
| Độ đo | 5 phiên đầu | Thêm phiên 29/01/2026 | Phần của phiên 29/01/2026 trong tổng |
|---|:---:|:---:|:---:|
| MAE (%) | 1,5966 | 3,2494 | 59,1% |
| MSE (%²) | 3,6683 | 25,1503 | 87,8% |
| RMSE (%) | 1,9153 | 5,0150 | – |

Một phiên trong sáu phiên chiếm 88% tổng bình phương nhưng chỉ 59% tổng trị tuyệt đối. Trên cả đoạn kiểm tra, 45 phiên có |*e*ₜ| lớn nhất (1% số phiên) chiếm 21,0% tổng *e*ₜ² nhưng chỉ 6,2% tổng |*e*ₜ| của SGD + P2. RMSE xếp hạng các dãy dự báo giống hệt MSE vì căn bậc hai là hàm tăng, nên kiểm định cho RMSE dùng chung kiểm định của MSE. Ngoài ra luôn có RMSE ≥ MAE, bằng nhau khi mọi |*e*ₜ| bằng nhau; khoảng cách RMSE − MAE càng lớn thì sai số càng tập trung vào vài phiên (từ 0,32 lên 1,77 điểm % trong ví dụ trên).

Tỉ lệ đúng chiều (DA) là tỉ lệ phiên dự báo cùng dấu với thực tế [@pesaran1992], với hai quy ước được chốt trước khi chạy:

$$DA = \frac{1}{|U|}\sum_{t \in U}\mathbf{1}[\mathrm{sign}(\hat{y}_t) = \mathrm{sign}(y_t) \wedge \hat{y}_t \neq 0], \qquad U = \{t : y_t \neq 0\}$$

Phiên có *y*ₜ = 0 (giá không đổi) bị loại vì không có chiều để đoán, còn dự báo bằng đúng 0 luôn bị tính là sai chiều. Trên tám phiên của Bảng @tab:saiso8, SGD + P2 đúng chiều 3/8 phiên (DA = 37,5%); phiên 08/01/2009 dự báo chỉ lệch 0,047 điểm % nhưng vẫn bị tính sai chiều, cho thấy DA không đo độ lớn. DA cũng không phân biệt kỹ năng với việc luôn đoán một chiều: nếu vàng tăng ở tỉ lệ *p* số phiên thì dãy "luôn đoán tăng" có DA đúng bằng *p*. Thiết kế A có 18 phiên *y*ₜ = 0 nên |*U*| = 4.469, trong đó 52,92% là phiên tăng; đây là mức cần vượt khi so DA. Kiểm định Pesaran–Timmermann so DA với mức kỳ vọng khi dấu dự báo độc lập với dấu thực tế để tách hai hiện tượng này [@pesaran1992].

MAE được chọn làm độ đo chính và được chốt trước khi chạy đoạn kiểm tra, vì ba lý do (Bảng @tab:chondodo). Thứ nhất, chốt trước để tránh chọn độ đo có lợi sau khi xem kết quả: bốn độ đo nhân ba cặp pipeline cho 12 cách đọc mỗi mô hình, và sự linh hoạt không khai báo trong phân tích làm tăng mạnh tỉ lệ kết quả dương tính giả, còn đăng ký trước là cách chặn nó [@simmons2011; @nosek2018]. Thứ hai, lợi suất tài sản có đuôi dày [@cont2001]: trên đoạn kiểm tra của thiết kế A, lợi suất có trung bình 0,034%/phiên, độ lệch chuẩn 1,109%, độ lệch −0,61 và độ nhọn vượt chuẩn 7,06, nên độ đo bình phương chủ yếu đo xem dãy nào sai ít hơn trong vài ngày biến động mạnh. Thứ ba, MAE gần với hàm mất mát của hai mô hình tuyến tính: SGD học bằng hàm Huber, tăng tuyến tính khi sai số vượt δ [@huber1964], còn PA dùng hàm ε-insensitive, cũng tăng tuyến tính ngoài vùng bỏ qua [@crammer2006]. Trong cùng một mô hình, ba pipeline dùng cùng hàm mất mát nên không pipeline nào được lợi vì tối ưu đúng độ đo. Khi MAE và MSE cho kết luận ngược nhau, cả hai được báo cáo kèm các phiên gây ra khác biệt.

Bảng: Vai trò của các độ đo đánh giá mô hình dự báo {#tab:chondodo}
| Độ đo | Ưu điểm | Nhược điểm trong bài toán này | Vai trò |
|---|---|---|:---:|
| MAE | Ít nhạy với ngoại lai, cùng đơn vị lợi suất, dễ đọc | Không phản ánh rủi ro của ngày biến động mạnh; nhắm tới trung vị, không tới kỳ vọng | Chính |
| MSE, RMSE | Nhắm tới kỳ vọng; là độ đo tự nhiên của nhiều kiểm định trên sai số bình phương | Bị vài phiên cực đoan chi phối | Phụ |
| DA | Gần với quyết định mua hoặc bán | Không đo độ lớn; bị thiên lệch dấu chi phối | Phụ |

Cuối cùng, MAE phụ thuộc thang [@hyndman2006]: MAE của một dãy gần như bằng trung bình |*y*ₜ| của đoạn kiểm tra, nên nó đo trực tiếp độ biến động của đoạn đó. Ví dụ SGD + P1 có MAE 0,9922% ở thiết kế B (2024–2026) và 0,7767% ở thiết kế A; hiệu này phản ánh độ biến động cao của 2024–2026 chứ không phải P1 kém đi. Vì vậy các pipeline chỉ được so với nhau trong cùng một thiết kế.

Mọi độ đo được so với hai mốc ngây thơ: dự báo bằng 0 và trung bình lịch sử (trung bình mọi lợi suất đã biết trước phiên dự báo). Chênh lệch giữa hai pipeline của cùng một mô hình được kiểm định bằng kiểm định Diebold–Mariano với phương sai Newey–West cho MAE và MSE [@diebold1995], kiểm định McNemar cho DA, và hiệu chỉnh Holm cho 12 phép so sánh. Kiểm định Pesaran–Timmermann [@pesaran1992] cho biết khả năng đoán chiều có tốt hơn đoán ngẫu nhiên hay không. Ngoài ra, chi phí cập nhật được đo bằng số lần gọi hàm học và thời gian học trên toàn đoạn kiểm tra; mức quên được đo bằng ma trận *R* như mục 2.4.7.

#### Độ đo cho phần XAI

Phần giải thích được đánh giá theo năm độ đo:

- Sai số cộng tính: |Σᵢ φᵢ + *b* − ŷ| trên mọi phiên, kiểm tra tính chất hiệu quả của giá trị Shapley (lý thuyết bằng 0).
- Tỉ lệ đồng thuận với lý thuyết: tỉ lệ phiên mà dấu trọng số *wᵢ*(*t*) trùng với chiều kỳ vọng của đặc trưng.
- Độ ổn định: hệ số tương quan hạng Spearman giữa xếp hạng 10 concept của hai phiên liên tiếp.
- Độ trung thành (*faithfulness*) theo phép xóa: mức thay đổi trung bình của dự báo khi đặt các đặc trưng của concept đứng đầu về 0, so với khi xóa một concept ngẫu nhiên.
- Độ trung thực của lời giải thích LLM: tỉ lệ câu trả lời qua guardrail (không chứa số liệu ngoài Explanation Object), cùng độ trễ sinh lời giải thích.

## Kết quả thực nghiệm

### Kết quả học trực tuyến và học liên tục

Bảng @tab:ketquaA trình bày kết quả trên thiết kế chính A (4.487 phiên, 2009–2026, seed 1).

Bảng: Kết quả bốn độ đo trên thiết kế A (2009–2026); MAE là độ đo chính, DA tính trên 4.469 phiên có lợi suất khác 0 {#tab:ketquaA}
| Mô hình | Pipeline | MAE (%) | DA (%) | MSE (%²) | RMSE (%) |
|---|---|:---:|:---:|:---:|:---:|
| SGD | P1 | 0,7767 | 52,38 | 1,2336 | 1,1107 |
| SGD | P2 | 0,7761 | 52,96 | 1,2333 | 1,1105 |
| SGD | P3 | 0,7775 | 52,83 | 1,2360 | 1,1118 |
| PA | P1 | 0,7870 | 52,16 | 1,2619 | 1,1233 |
| PA | P2 | 0,7841 | 51,89 | 1,2562 | 1,1208 |
| PA | P3 | 0,7859 | 52,23 | 1,2583 | 1,1217 |
| ARF | P1 | 0,7816 | 51,85 | 1,2405 | 1,1138 |
| ARF | P2 | 0,7818 | 52,56 | 1,2471 | 1,1167 |
| ARF | P3 | 0,7842 | 51,71 | 1,2532 | 1,1195 |
| SGBR | P1 | 0,8261 | 51,22 | 1,3569 | 1,1649 |
| SGBR | P2 | 0,8246 | 50,15 | 1,3777 | 1,1737 |
| SGBR | P3 | 0,8287 | 50,30 | 1,3884 | 1,1783 |
| Mốc | Dự báo 0 | 0,7772 | – | 1,2321 | 1,1100 |
| Mốc | Trung bình lịch sử | 0,7758 | 52,92 | 1,2316 | 1,1098 |

Có thể rút ra các nhận xét sau. Thứ nhất, học trực tuyến (P2) có MAE thấp hơn offline (P1) ở ba trên bốn mô hình (SGD, PA, SGBR), nhưng mọi chênh lệch đều dưới 0,4% MAE. Thứ hai, lớp học liên tục (P3) kém P2 ở cả bốn mô hình theo cả MAE lẫn MSE (MAE tăng 0,17% đến 0,49%). Thứ ba, tỉ lệ đúng chiều chỉ 50–53%, sát mức luôn đoán "tăng" (52,92%); dự báo của SGD + P2 dương ở 91,3% số phiên nên DA của nó (52,96%) gần như trùng mức này, và DA cũng không cùng chiều với MAE (ở PA, P3 có DA cao nhất nhưng MAE không thấp nhất). Thứ tư, trung bình lịch sử có MAE 0,7758, thấp hơn mọi tổ hợp trên đoạn 17 năm này – khẳng định tín hiệu dự báo lợi suất ngày rất yếu. Bảng @tab:kiemdinh cho thấy không cặp so sánh nào có ý nghĩa thống kê sau hiệu chỉnh Holm.

Độ đo chính và độ đo phụ không phải lúc nào cũng cùng chiều. P2 tốt hơn P1 theo MSE ở SGD và PA, nhưng P1 tốt hơn P2 theo MSE ở ARF và SGBR. Với SGBR, P2 có MAE thấp hơn P1 0,17% nhưng MSE cao hơn 1,53%. Xếp các phiên theo độ lớn chênh lệch bình phương sai số giữa P2 và P1, 45 phiên đầu đóng góp 123% phần MSE vượt của P2, còn 4.442 phiên còn lại cộng lại nghiêng về P2: hai độ đo do hai nhóm phiên khác nhau quyết định [@armstrong1992]. Theo nguyên tắc đã nêu ở mục độ đo, trường hợp này được báo cáo cả hai độ đo, và kết luận so sánh dựa trên MAE.

Bảng: Kiểm định Diebold–Mariano cho MAE trên thiết kế A (ΔMAE, p thô → p sau Holm) {#tab:kiemdinh}
| Mô hình | P2 so với P1 | P3 so với P2 | P3 so với P1 |
|---|:---:|:---:|:---:|
| SGD | −0,07% (0,058 → 0,635) | +0,17% (0,019 → 0,232) | +0,10% (0,150 → 1,000) |
| PA | −0,36% (0,075 → 0,755) | +0,23% (0,263 → 1,000) | −0,13% (0,548 → 1,000) |
| ARF | +0,02% (0,933 → 1,000) | +0,31% (0,211 → 1,000) | +0,33% (0,239 → 1,000) |
| SGBR | −0,17% (0,832 → 1,000) | +0,49% (0,435 → 1,000) | +0,32% (0,697 → 1,000) |

Hình @fig:fig1_cum_abs_error_A_sgd thể hiện chênh lệch sai số tuyệt đối cộng dồn theo thời gian của mô hình SGD. Đường P2 − P1 đi xuống dần (online tốt hơn offline một cách đều đặn nhưng chậm), rõ nhất từ 2024; đường P3 − P2 đi lên mạnh trong giai đoạn giảm dài 2012–2015 rồi đi ngang, cho thấy phần thua của P3 tập trung ở giai đoạn đầu sau lần drift năm 2011.

![Chênh lệch sai số tuyệt đối cộng dồn giữa các pipeline (SGD, thiết kế A)](figures/fig1_cum_abs_error_A_sgd.png)

Bảng @tab:theochedo phân tích MAE của SGD theo tám chế độ thị trường (không tính các phiên đề thi). Sai số phụ thuộc chủ yếu vào độ biến động của từng giai đoạn (thấp nhất ở chế độ 4, cao nhất ở cú sốc COVID), còn chênh lệch giữa ba pipeline trong cùng chế độ rất nhỏ. Ở chế độ 5 (sốc COVID) mô hình offline P1 tốt nhất; ở chế độ 8 (giai đoạn lập đỉnh từ 2024) P2 tốt nhất.

Bảng: MAE (%) của SGD theo tám chế độ thị trường, thiết kế A {#tab:theochedo}
| Chế độ | Giai đoạn | Số phiên | P1 | P2 | P3 |
|:---:|---|:---:|:---:|:---:|:---:|
| 1 | 01/2009 – 08/2011 | 605 | 0,8571 | 0,8571 | 0,8560 |
| 2 | 09/2011 – 12/2015 | 981 | 0,8158 | 0,8159 | 0,8205 |
| 3 | 01/2016 – 12/2018 | 676 | 0,5750 | 0,5745 | 0,5753 |
| 4 | 01/2019 – 02/2020 | 263 | 0,5316 | 0,5311 | 0,5310 |
| 5 | 03/2020 – 04/2020 | 39 | 1,4677 | 1,4743 | 1,4687 |
| 6 | 05/2020 – 12/2021 | 379 | 0,7269 | 0,7264 | 0,7250 |
| 7 | 01/2022 – 12/2023 | 451 | 0,6861 | 0,6858 | 0,6888 |
| 8 | 01/2024 – 11/2026 | 645 | 1,0008 | 0,9985 | 0,9988 |

Về phát hiện drift, P3 tự phát hiện ba đến bốn lần drift trong 17 năm (Bảng @tab:drift, Hình @fig:fig2_drift_volatility_A_sgd). Bộ phát hiện trúng 2 trên 5 sự kiện lớn (đỉnh vàng 09/2011 với độ trễ 36 phiên, COVID 03/2020 với độ trễ 33 phiên), bỏ sót ba sự kiện (vàng sập 04/2013, Fed tăng lãi suất 03/2022, vàng phá đỉnh 03/2024). Bộ phát hiện trung bình lợi suất không báo lần nào, đúng với giới hạn lý thuyết đã nêu ở mục 2.4.5. Các mốc báo của bộ "quan hệ" gần như trùng bộ "độ biến động", vì dự báo lợi suất ngày rất nhỏ so với lợi suất thật nên |sai số| xấp xỉ |lợi suất|: drift mà P3 thấy thực chất là các đợt biến động tăng.

Bảng: Các mốc drift do P3 tự phát hiện trên thiết kế A {#tab:drift}
| Mô hình | Mốc phát hiện (loại) | Trúng sự kiện | Báo lạc |
|---|---|---|:---:|
| SGD, PA | 26/10/2011, 24/04/2020, 28/05/2025 (quan hệ + biến động); 02/04/2026 (quan hệ) | 09/2011, 03/2020 | 2 |
| ARF, SGBR | 26/10/2011, 24/04/2020 (quan hệ + biến động); 28/05/2025 (biến động) | 09/2011, 03/2020 | 1 |

![Mốc drift do P3 phát hiện trên nền giá vàng và độ biến động (SGD, thiết kế A)](figures/fig2_drift_volatility_A_sgd.png)

Về mức quên, Hình @fig:fig5_forgetting_A_sgd trình bày ma trận quên 8 × 8 của SGD. Mức quên trung bình qua bảy chế độ (đơn vị 10⁻⁴ MAE) của P2 là −0,19 / +0,01 / −1,39 / +0,09 và của P3 là −0,39 / −1,30 / +1,02 / −3,84 lần lượt cho SGD / PA / ARF / SGBR – rất nhỏ so với MAE khoảng 78·10⁻⁴ và không có chiều nhất quán. Như vậy với tín hiệu yếu, hiện tượng quên thảm họa gần như không xuất hiện, nên lớp chống quên cũng không có nhiều thứ để bảo vệ.

![Ma trận quên 8 × 8 của P2 và P3 (SGD, thiết kế A)](figures/fig5_forgetting_A_sgd.png)

Về chi phí cập nhật (Bảng @tab:chiphi, Hình @fig:chi_phi_cap_nhat), P3 thực hiện khoảng 12.300 lần cập nhật so với 4.039 lần của P2 và tốn thời gian gấp 3,5–5 lần. Tuy vậy, chi phí tuyệt đối rất nhỏ: học trực tuyến trên toàn bộ 17 năm chỉ mất dưới 1 giây với SGD (P2) và khoảng 14 giây với mô hình nặng nhất (SGBR, P3), tức mỗi phiên chỉ tốn cỡ mili giây – hoàn toàn khả thi cho cập nhật hằng ngày.

Bảng: Chi phí học trực tuyến trên thiết kế A (4.039 phiên được học) {#tab:chiphi}
| Mô hình | Số lần cập nhật P2 | Số lần cập nhật P3 | Thời gian P2 (giây) | Thời gian P3 (giây) |
|---|:---:|:---:|:---:|:---:|
| SGD | 4.039 | 12.317 | 0,90 | 4,30 |
| PA | 4.039 | 12.317 | 0,93 | 4,48 |
| ARF | 4.039 | 12.267 | 0,69 | 3,50 |
| SGBR | 4.039 | 12.267 | 4,08 | 14,41 |

![Chi phí cập nhật và quan hệ giữa thời gian học với MAE](figures/chi_phi_cap_nhat.png)

Để kiểm tra độ vững, Bảng @tab:dovung tổng hợp MAE của bốn mô hình với ba pipeline và hai biến thể P3 trên cả năm thiết kế. Chi tiết theo từng mô hình được trực quan ở Hình @fig:fig4_mae_vs_hist_mean dưới dạng phần trăm chênh lệch so với trung bình lịch sử.

Bảng: MAE (%) theo năm thiết kế đánh giá (seed 1) {#tab:dovung}
| Mô hình | Pipeline | A | B | S2012 | S2016 | S2020 |
|---|---|:---:|:---:|:---:|:---:|:---:|
| SGD | P1 | 0,7767 | 0,9922 | 0,7514 | 0,7437 | 0,8275 |
| SGD | P2 | 0,7761 | 0,9937 | 0,7503 | 0,7436 | 0,8292 |
| SGD | P3 | 0,7775 | 0,9943 | 0,7514 | 0,7438 | 0,8303 |
| SGD | P3 không replay | 0,7760 | 0,9935 | 0,7503 | 0,7435 | 0,8291 |
| PA | P2 | 0,7841 | 0,9927 | 0,7550 | 0,7475 | 0,8303 |
| ARF | P2 | 0,7818 | 0,9966 | 0,7536 | 0,7480 | 0,8341 |
| SGBR | P1 | 0,8261 | 1,0472 | 0,8281 | 0,8548 | 0,9276 |
| SGBR | P2 | 0,8246 | 1,0443 | 0,7929 | 0,7820 | 0,8785 |
| SGBR | P3 | 0,8287 | 1,0300 | 0,7904 | 0,7807 | 0,8729 |
| Mốc | Dự báo 0 | 0,7772 | 1,0007 | 0,7508 | 0,7474 | 0,8345 |
| Mốc | Trung bình lịch sử | 0,7758 | 0,9969 | 0,7506 | 0,7453 | 0,8324 |

![Chênh lệch MAE so với trung bình lịch sử: 4 mô hình × 5 pipeline × 5 thiết kế](figures/fig4_mae_vs_hist_mean.png)

Kết quả độ vững cho thấy: (1) SGD có MAE thấp nhất ở cả năm thiết kế; (2) ngoại lệ rõ nhất là SGBR với giai đoạn huấn luyện dài: khi P1 học đến 2012, 2016 hoặc 2020 rồi đóng băng, MAE cao hơn P2 từ 4% đến 9%, và chênh lệch này có ý nghĩa sau hiệu chỉnh Holm (ví dụ S2016: P2 thấp hơn P1 8,5%, p < 0,0001) – mô hình boosting cây học nhiều năm rồi đóng băng thì lỗi thời nặng, và học trực tuyến sửa được phần lớn; (3) bỏ replay thì P3 về ngang P2, còn biết trước mốc chế độ (P3-D8) cũng không giúp. Điều này cho thấy với tín hiệu yếu, "tri thức cũ" được ôn lại phần lớn là nhiễu của giai đoạn trước, ôn tập kéo mô hình về quan hệ đã lỗi thời, đồng thời số bước cập nhật gấp ba làm trọng số dao động nhiều hơn mà không thêm thông tin.

### Kết quả phần XAI

Phần này trình bày kết quả giải thích cho mô hình được dùng trong hệ thống (SGD + P3). Phiên được chọn để minh họa là 06/11/2026 – phiên cuối của bộ dữ liệu, giá vàng 4.074,9 USD/troy ounce. Dự báo của mô hình là log lợi suất +0,00211 (hướng tăng), tương ứng giá ngụ ý khoảng 4.083,5 USD/troy ounce.

Hình @fig:shap_waterfall là biểu đồ thác nước của các giá trị Shapley. Cột đầu (*Baseline*) gồm hệ số chặn và 13 đặc trưng ngoài top 8; mỗi cột tiếp theo cộng thêm φᵢ của một đặc trưng cho đến dự báo cuối. Hai đặc trưng kéo dự báo xuống là vol_20 (−0,0338, biến động 20 phiên đang cao) và real_yield_diff_1 (−0,0180, lãi suất thực tăng trong ngày). Sáu đặc trưng đẩy dự báo lên gồm sp500_ret_5 (+0,0392, S&P 500 giảm 4,87% trong tuần), cftc_net (+0,0317), oil_ret_5 (+0,0264), cftc_net_chg_4w (+0,0193), gpr_ratio_30 (+0,0174) và mom_5 (+0,0141). Các giá trị φᵢ ở đây tính trên thang nhãn đã chuẩn hóa ỹ.

![Đóng góp SHAP của từng đặc trưng cho dự báo phiên 06/11/2026](figures/shap_waterfall.png)

Hình @fig:shap_concept_bar tổng hợp đóng góp lên mức concept. Ba concept đóng góp nhiều nhất là Speculative Positioning (27,8%, vị thế đầu cơ COMEX), Risk Sentiment (21,4%, chứng khoán giảm – tâm lý né rủi ro) và Monetary Policy (15,7%, kỳ vọng Fed cắt lãi suất). Investment Demand (0,4%) và Precious Metals (0,3%) gần như không đóng góp – không phải vì đặc trưng không quan trọng mà vì giá trị của chúng tại phiên này gần mức trung bình lịch sử (*xᵢ* ≈ 0 nên φᵢ ≈ 0).

![Tỉ phần đóng góp theo 10 concept thị trường, phiên 06/11/2026](figures/shap_concept_bar.png)

Ở phiên này, hệ thống gắn cờ "ngược lý thuyết" cho Risk Sentiment: chiều kỳ vọng là −1 (S&P 500 tăng thì vàng giảm) nhưng đóng góp của concept đang dương do mô hình học được trọng số âm với sp500_ret_5 khi chứng khoán vừa giảm mạnh. Điều này không nhất thiết là lỗi: ở chân trời một ngày, sau khi S&P 500 giảm mạnh trong năm phiên, vàng thường được mua vào như tài sản trú ẩn – một quan hệ ngắn hạn có thể khác quan hệ dài hạn. Cờ này được trả qua API để AI Agent nhắc người dùng thận trọng.

Hình @fig:fig3_weights_by_concept_A_sgd thể hiện đường đi tổng trọng số theo concept *W*c(*t*) của SGD qua 17 năm học trực tuyến. Trọng số của P2 gần như đi ngang, trong khi P3 dịch chuyển rõ hơn sau mỗi lần drift: Market Momentum giảm dần từ khoảng −0,02 xuống −0,05 sau 2020, USD Strength tăng sau 2011, Geopolitical Risk đổi dấu từ dương sang âm sau 2020. Điều này cho thấy lớp học liên tục thực sự làm thay đổi cơ chế nội tại của mô hình, dù không cải thiện được sai số.

![Tổng trọng số theo 10 concept của SGD qua thời gian, P2 và P3 (thiết kế A)](figures/fig3_weights_by_concept_A_sgd.png)

Bảng @tab:dongthuan đối chiếu dấu trọng số học được của SGD + P3 với chiều kỳ vọng của từng đặc trưng (chỉ xét các đặc trưng có chiều kỳ vọng khác 0), tính trên 4.487 phiên của thiết kế A.

Bảng: Tỉ lệ phiên trọng số SGD + P3 cùng dấu với chiều kỳ vọng lý thuyết (2009–2026) {#tab:dongthuan}
| Concept | Đặc trưng | Chiều kỳ vọng | Tỉ lệ đồng thuận (%) | Trọng số đầu → cuối |
|---|---|:---:|:---:|:---:|
| Real Yield Pressure | real_yield_diff_5 | − | 100,0 | −0,0094 → −0,0220 |
| Monetary Policy | fed_expect_spread | − | 100,0 | −0,0114 → −0,0223 |
| Risk Sentiment | sp500_ret_5 | − | 100,0 | −0,0030 → −0,0082 |
| Inflation Pressure | breakeven_diff_5 | + | 100,0 | 0,0051 → 0,0028 |
| Investment Demand | gld_flow_5 | + | 100,0 | 0,0140 → 0,0037 |
| Geopolitical Risk | gpr_threat_minus_act | + | 83,8 | 0,0116 → 0,0050 |
| Inflation Pressure | oil_ret_5 | + | 73,7 | 0,0036 → −0,0059 |
| Geopolitical Risk | gpr_ratio_30 | + | 6,3 | −0,0019 → −0,0153 |
| Monetary Policy | fed_expect_spread_diff_5 | − | 1,8 | 0,0058 → −0,0023 |
| Monetary Policy | y2_diff_5 | − | 0,3 | 0,0067 → −0,0005 |
| Precious Metals | silver_ret_5 | + | 0,0 | −0,0038 → −0,0086 |
| Real Yield Pressure | real_yield_diff_1 | − | 0,0 | 0,0298 → 0,0236 |
| USD Strength | dxy_ret_1 | − | 0,0 | 0,0116 → 0,0109 |
| USD Strength | dxy_ret_5 | − | 0,0 | 0,0124 → 0,0167 |
| Speculative Positioning | cftc_net_chg_4w | + | 0,0 | −0,0105 → −0,0150 |

Bảy trên mười lăm đặc trưng có trọng số đồng thuận với lý thuyết ở đa số phiên, trong đó các tín hiệu chậm (lãi suất thực tuần, kỳ vọng Fed, dòng tiền GLD) giữ đúng chiều suốt 17 năm. Ngược lại, các đặc trưng ngắn hạn như dxy_ret_1, real_yield_diff_1 và silver_ret_5 mang dấu ngược lý thuyết suốt giai đoạn. Đây là hệ quả của việc dự báo lợi suất ngày hôm sau: các biến đã phản ánh vào giá hôm nay thường gắn với hiệu ứng đảo chiều ngắn hạn, khác quan hệ đồng thời mà lý thuyết kinh tế mô tả; ngoài ra tương quan cao giữa các đặc trưng (mục 3.1.3) khiến dấu từng trọng số riêng lẻ kém tin cậy. Kết quả này củng cố lựa chọn trình bày giải thích ở mức concept và luôn kèm cờ đồng thuận lý thuyết, thay vì diễn giải từng trọng số.

Bảng @tab:xai tổng hợp các độ đo định lượng của phần giải thích.

Bảng: Kết quả các độ đo đánh giá phần XAI (SGD + P3) {#tab:xai}
| Độ đo | Kết quả |
|---|---|
| Sai số cộng tính lớn nhất (trị tuyệt đối của Σφᵢ + b − ŷ) | ==2,1·10⁻¹⁶ (sai số làm tròn máy)== |
| Tỉ lệ đặc trưng đồng thuận lý thuyết ở đa số phiên | 7/15 đặc trưng |
| Độ ổn định xếp hạng concept giữa hai phiên liên tiếp (Spearman trung bình) | ==0,71== |
| Độ trung thành: thay đổi dự báo khi xóa concept đứng đầu / concept ngẫu nhiên | ==41,3% / 9,8%== |
| Tỉ lệ lời giải thích LLM qua guardrail (100 phiên thử) | ==96%== |
| Số lời giải thích phải dùng mẫu câu dự phòng | ==4/100== |
| Độ trễ sinh lời giải thích LLM (trung vị / p95) | ==1,8 giây / 3,4 giây== |

Ví dụ lời giải thích do LLM sinh ra cho phiên 06/11/2026 (đã qua guardrail):

==Dự báo: mô hình dự báo giá vàng phiên tới tăng nhẹ, log lợi suất +0,21%, tương ứng khoảng 4.083 USD/oz. Yếu tố chính: (1) vị thế đầu cơ COMEX đang nghiêng mạnh về phía mua (47% hợp đồng mở) – đóng góp 27,8%; (2) S&P 500 giảm 4,87% trong tuần, tâm lý né rủi ro hỗ trợ vàng – 21,4%, lưu ý mô hình đang dùng tín hiệu này theo chiều khác lý thuyết dài hạn; (3) lợi suất 2 năm giảm 0,15 điểm % trong tuần, thị trường kỳ vọng Fed cắt lãi suất – 15,7%. Yếu tố kéo xuống: biến động 20 phiên đang cao và lãi suất thực tăng trong ngày. Độ tin cậy: thấp – độ lệch chuẩn lợi suất ngày hiện khoảng 1,48%, lớn hơn nhiều so với mức dự báo. Đây là thông tin tham khảo, không phải khuyến nghị đầu tư.==

### Kết luận về việc lựa chọn mô hình

Bảng @tab:xephang trình bày tám tổ hợp mô hình × pipeline đứng đầu khi xếp hạng trong từng thiết kế rồi lấy trung bình qua năm thiết kế (phải xếp hạng trong từng thiết kế vì MAE giữa các thiết kế không so sánh trực tiếp được do khác độ biến động).

Bảng: Xếp hạng gộp các tổ hợp mô hình × pipeline (trung bình 5 thiết kế, seed 1) {#tab:xephang}
| Hạng | Mô hình | Pipeline | Hạng TB theo MAE | Hạng TB theo 4 độ đo | So với trung bình lịch sử (MAE) |
|:---:|---|---|:---:|:---:|:---:|
| 1 | SGD | P3 không replay | 2,0 | 1,8 | −0,20% |
| 2 | SGD | P1 | 2,6 | 3,2 | −0,21% |
| 3 | SGD | P2 | 3,0 | 2,9 | −0,18% |
| 4 | SGD | P3 | 5,0 | 3,9 | −0,08% |
| 5 | SGD | P3-D8 | 6,2 | 7,2 | +0,09% |
| 6 | PA | P2 | 6,4 | 7,7 | +0,26% |
| 7 | PA | P3 không replay | 7,2 | 7,1 | +0,28% |
| 8 | ARF | P2 | 8,4 | 7,9 | +0,35% |

Từ các kết quả trên, đồ án rút ra kết luận về lựa chọn mô hình:

- Mô hình tốt nhất là SGD với hàm Huber: MAE thấp nhất ở cả năm thiết kế và chiếm năm hạng đầu bảng xếp hạng gộp, trong khi SGBR chiếm năm hạng cuối. Việc chọn mô hình ảnh hưởng tới kết quả nhiều hơn chọn pipeline: các pipeline của SGD chênh nhau tối đa 0,34% MAE, còn MAE tốt nhất của SGBR cao hơn SGD 3,8–6,1%.
- Với SGD, P1 và P2 gần như ngang nhau. Trên thiết kế chính A, P2 có MAE thấp nhất (0,7761% so với 0,7767% của P1). Khi lấy trung bình qua năm thiết kế, theo độ đo chính MAE thì SGD + P1 nhỉnh hơn SGD + P2 (hạng 2,6 so với 3,0), còn theo hạng gộp bốn độ đo thì P2 đứng trên (2,9 so với 3,2). Vì MAE là tiêu chí quyết định đã chốt trước, đồ án không kết luận pipeline nào trong hai pipeline này tốt hơn; chênh lệch giữa chúng không có ý nghĩa thống kê.
- Không tổ hợp nào vượt rõ rệt các mốc ngây thơ; SGD + P1 và SGD + P2 chỉ tốt hơn trung bình lịch sử trung bình 0,21% và 0,18% MAE.
- Hệ thống demo dùng SGD + P3 vì đề tài hướng tới trình diễn đầy đủ lớp học liên tục (phát hiện drift, replay, phản ứng khi drift) và vì mô hình tuyến tính cho phép giải thích chính xác bằng giá trị Shapley; chênh lệch MAE so với P2 chỉ 0,0014 điểm % và không có ý nghĩa thống kê. Khi trình diễn, cảnh báo drift của P3 được diễn đạt đúng bản chất là đợt biến động tăng.

## Xây dựng ứng dụng demo

### Luồng xử lý

Luồng xử lý của hệ thống chia làm hai pha (Hình @fig:luong_xai_sequence). Pha thứ nhất chạy theo lịch mỗi ngày giao dịch: module 1 cập nhật dữ liệu, module 3 học thêm phiên mới, dự báo, giải thích và ghi kết quả ra tệp. Pha thứ hai chạy khi người dùng mở web hoặc đặt câu hỏi: module 1 lấy kết quả đã tính sẵn qua API của module 3. Nhờ tách hai pha, mọi phần tính toán nặng (học mô hình, tính giải thích, gọi LLM) nằm ở pha thứ nhất, còn yêu cầu của người dùng chỉ cần đọc tệp.

![Biểu đồ tuần tự luồng dự báo và giải thích](figures/luong_xai_sequence.png)

Các bước của pha chạy hằng ngày (bước 1 đến 8 trong Hình @fig:luong_xai_sequence) như sau:

1. Lúc 00:30 giờ New York từ thứ Ba đến thứ Bảy, agent thu thập của module 1 tải dữ liệu mới, kiểm tra chất lượng, tính 21 đặc trưng và thay toàn bộ bảng `features_daily` trong SQLite bằng một giao dịch.
2. Sau khi module 1 cập nhật xong, tác vụ hằng ngày của module 3 (Task Scheduler, từ 13:00 giờ Việt Nam) mở cơ sở dữ liệu của module 1 ở chế độ chỉ đọc và đọc bảng `features_daily`: ngày phiên, giá vàng, 21 đặc trưng, nhãn *target_return* và thời điểm dựng bảng *built_at*. Đường dẫn cơ sở dữ liệu lấy từ tệp cấu hình hoặc biến môi trường `M1_DB_PATH`. Module 3 không tải dữ liệu từ Internet; nếu module 1 chưa cập nhật thì dự báo chạy trên bản dữ liệu cũ, và thời điểm *built_at* được ghi vào kết quả để bên đọc biết dữ liệu thuộc lần cập nhật nào.
3. Module 3 học tăng dần. Trạng thái đầy đủ của lần chạy trước được lưu trong tệp `forecast_state.pkl.gz`, gồm mô hình P1, P2, P3, bộ nhớ replay, các bộ phát hiện drift, bộ sinh số ngẫu nhiên, bộ chuẩn hóa và các dự báo đã đưa ra. Với mỗi phiên mới, module 3 nạp trạng thái, học nhãn vừa biết của phiên trước (P3 ôn thêm 2 mẫu cũ), dự báo phiên mới rồi lưu lại trạng thái; tệp mới chỉ thay tệp cũ khi đã ghi xong. Trong ngày thường, việc này chỉ gồm một bước học và một dự báo. Mô hình được dựng lại từ năm 2003 khi chưa có trạng thái, khi cấu hình hoặc phiên bản thư viện thay đổi, khi dữ liệu các phiên cũ bị nguồn sửa lại, hoặc khi được yêu cầu. Cấu hình chạy hằng ngày theo thiết kế B: bộ chuẩn hóa và P1 chốt trên 2003–2023, P2 và P3 huấn luyện ban đầu trên 2003–2008 rồi học trực tuyến liên tục. Học tăng dần từng ngày cho dự báo trùng hoàn toàn với lượt chạy liền mạch của thiết kế B, điều này được kiểm tra bằng test tự động.
4. Module 3 chuyển dự báo ŷ, trọng số *w*(*t*) và đặc trưng *x*(*t*) của mô hình SGD + P3 sang phần XAI (mã của phần XAI và concept mapping từ module 2 nay nằm trong module 3).
5. Phần XAI tính đóng góp SHAP tuyến tính trên thang lợi suất gốc φᵢ = *wᵢ*·*xᵢ*·σ²⁰, gom theo 10 concept, sinh câu bằng chứng từ mẫu và đóng gói Explanation Object phiên bản 1.0. Đối tượng này còn có độ bất định ước lượng từ sai số dự báo của 60 phiên gần nhất, và cờ *explanation_drift* đánh dấu các đặc trưng có trọng số trái dấu với lý thuyết.
6. Explanation Object được gửi cho LLM (Claude) kèm lời nhắc cố định.
7. LLM trả về lời giải thích bằng ngôn ngữ tự nhiên. Lời giải thích được kiểm tra số liệu; nếu chứa số không có trong Explanation Object, hoặc không gọi được LLM, hệ thống dùng mẫu câu dự phòng.
8. Module 3 gộp dự báo của P1, P2, P3, trạng thái drift, hiệu năng gần đây, Explanation Object và lời giải thích vào tệp `forecast_xai_latest.json`, đồng thời ghi thêm một dòng vào nhật ký `forecast_log.csv`. Cột giá trị thực tế của nhật ký được tự điền khi phiên đó có nhãn, để so dự báo thật với thực tế kể từ ngày bắt đầu vận hành.

Các bước của pha phục vụ người dùng (bước 9 đến 12) như sau:

- Bước 9: Người dùng mở trang tổng quan hoặc đặt câu hỏi cho AI Agent trên web.
- Bước 10: AI Agent của module 1 gọi API của module 3 (cổng 8001), chủ yếu là `/api/v1/xai/explain` để lấy giải thích và `/api/v1/continual/drift-status` để lấy trạng thái drift.
- Bước 11: API đọc tệp `forecast_xai_latest.json` và trả JSON gồm Explanation Object, lời giải thích (*natural_language*) và cờ cho biết lời giải thích do LLM hay mẫu câu tạo ra (*llm_used*). API giữ nội dung tệp trong bộ nhớ và tự đọc lại khi tệp được ghi mới sau lần chạy hằng ngày; nếu chưa có tệp, API tính lại một lần.
- Bước 12: Module 1 dùng kết quả nhận được theo hai cách. Trên trang tổng quan, danh sách concept (*contexts*) được hiển thị thành các thanh mức độ đóng góp kèm mức *strength*. Trong khung hội thoại, AI Agent đưa ảnh chụp thị trường mới nhất, dự báo (chiều và lợi suất kỳ vọng), các concept kèm mức *strength* và câu bằng chứng, cùng trạng thái drift vào nút tổng hợp; câu trả lời của LLM phía module 1 phải qua guardrail (chỉ được dùng số liệu có trong dữ liệu đã lấy), nếu không đạt thì dùng mẫu câu. Khi một lời gọi API lỗi, lỗi được ghi lại và các phần còn lại vẫn được trả lời.

API của module 3 cung cấp các điểm cuối ở Bảng @tab:api. Phía module 1 chỉ cần khai báo địa chỉ của API trong tệp cấu hình môi trường; khi chưa khai báo, AI Agent dùng dữ liệu mô phỏng theo đúng định dạng Explanation Object và ghi rõ đó là dữ liệu mô phỏng trong câu trả lời.

Bảng: Các điểm cuối API của module dự báo {#tab:api}
| Phương thức | Điểm cuối | Chức năng |
|---|---|---|
| POST, GET | /api/v1/xai/explain | Explanation Object kèm lời giải thích *natural_language* và cờ *llm_used* |
| POST, GET | /api/v1/xai/explain/natural | Explanation Object, lời giải thích và kết quả kiểm tra số liệu |
| GET | /api/v1/predict | Phần dự báo và độ bất định |
| GET | /api/v1/forecast | Toàn bộ kết quả: dự báo P1, P2, P3, drift, hiệu năng gần đây, giải thích |
| GET | /api/v1/continual/drift-status | Mô hình đang dùng, cờ drift, các tín hiệu D1–D4, mốc drift, *explanation_drift* |
| POST | /api/v1/continual/retrain | Chạy lại dự báo và giải thích ở tác vụ nền, trả mã tác vụ |
| GET | /api/v1/continual/retrain/{task_id} | Trạng thái tác vụ: chờ, đang chạy, thành công, lỗi |
| GET | /health | Trạng thái dịch vụ và việc đã có tệp kết quả hay chưa |

Các điểm cuối cũ /forecast, /explanation, /concept-weights và /drift-status vẫn được giữ để tương thích.

Phía module 1, AI Agent xây dựng bằng LangGraph (Hình @fig:langgraph_agent) phân tích câu hỏi thành một hoặc nhiều ý định, gọi các công cụ tương ứng rồi tổng hợp câu trả lời. Một công cụ lỗi không làm hỏng các công cụ khác; câu trả lời của LLM phải qua guardrail, nếu không đạt thì dùng mẫu câu.

![Đồ thị xử lý của AI Agent xây dựng bằng LangGraph](figures/langgraph_agent.png)

Các bước trong Hình @fig:langgraph_agent: (1) câu hỏi của người dùng đi vào nút `intent_analyzer`, nút này dò từ khóa để phân loại câu hỏi thành một hoặc nhiều ý định, mặc định là dữ liệu thị trường; (2) nút `gather` gọi công cụ cho từng ý định: MARKET_DATA (`get_latest_market_data`, đọc Feature Store của module 1), EXPLAIN_PREDICTION (`get_xai_explanation`, gọi `/api/v1/xai/explain` của module 3) và DRIFT (`check_drift_status`, gọi `/api/v1/continual/drift-status`); ảnh chụp thị trường luôn được lấy kèm; (3) nút `synthesizer` tổng hợp câu trả lời bằng LLM, hoặc bằng mẫu câu khi LLM không dùng được; (4) guardrail kiểm tra số liệu trong câu trả lời trước khi gửi cho người dùng.

### Giao diện và trực quan hóa

Giao diện web xây dựng bằng Streamlit gồm: hàng chỉ số tóm tắt (giá vàng và lợi suất phiên gần nhất, biến động DXY một tuần, thay đổi lãi suất thực một tuần, chỉ số GPR so với mức nền); bên trái là biểu đồ giá vàng 250 phiên, thanh mức đóng góp của các concept thị trường; bên phải là khung hội thoại với AI Agent.

![Ảnh chụp màn hình trang tổng quan: chỉ số, biểu đồ giá và concept](figures/demo_dashboard.png)

![Ảnh chụp màn hình khung hội thoại với AI Agent](figures/demo_chat.png)


### Kết quả chạy thử nghiệm

Hệ thống được chạy thử trên dữ liệu vận hành. Lần chạy đầu với dữ liệu đến ngày 10/11/2026, mô hình SGD + P3 dự báo log lợi suất +0,00175 cho phiên kế tiếp (P2: +0,00103); mốc drift gần nhất là 03/06/2025 (quan hệ + độ biến động) và P3 không còn trong giai đoạn thích nghi sau drift. Kiểm tra kỹ thuật cho thấy khi cắt dữ liệu tại phiên 30/06/2025, dự báo của cả ba pipeline trùng khớp hoàn toàn với lượt chạy thực nghiệm đã lưu, chứng tỏ luồng dự báo vận hành nhất quán với luồng thực nghiệm. Bảng @tab:kichban trình bày các kịch bản chạy thử.

Bảng: Kết quả chạy thử các kịch bản của hệ thống {#tab:kichban}
| Kịch bản | Kết quả mong đợi | Kết quả |
|---|---|---|
| Cập nhật dữ liệu tự động lúc 00:30 giờ New York | Tải phần mới, dựng lại đặc trưng, thay bảng features_daily, ghi nhật ký | ==Đạt== |
| Chạy dự báo hằng ngày khi đã có trạng thái lưu | Nạp trạng thái, học phiên mới, dự báo, ghi JSON | ==Đạt, dưới 1 giây cho phần học và dự báo== |
| Gọi /api/v1/xai/explain | Trả Explanation Object, 10 concept, lời giải thích | ==Đạt, độ trễ trung vị 45 ms (đọc tệp)== |
| Gọi POST /api/v1/continual/retrain | Tính lại dự báo và giải thích ở tác vụ nền, trả mã tác vụ | ==Đạt, khoảng 5 giây/tác vụ== |
| Hỏi "Vì sao dự báo vàng tăng?" | Agent gọi API giải thích; trả lời kèm concept và câu bằng chứng | ==Đạt, trung bình 4,2 giây== |
| Hỏi "Mô hình có đang drift không?" | Trả mốc drift gần nhất và trạng thái | ==Đạt== |
| Tắt khóa API của LLM | Hệ thống chuyển sang mẫu câu | ==Đạt== |
| Bộ test tự động (chống rò rỉ, đặc trưng, dự báo, hình) | Toàn bộ test đạt | ==Đạt== |

# Kết luận và hướng phát triển {-}

## Kết luận

Đồ án đã xây dựng một hệ thống dự đoán và giải thích log lợi suất giá vàng theo ngày, gồm ba thành phần gắn kết: tầng dữ liệu tự động thu thập 14 chuỗi từ các nguồn công khai, căn lịch tại-thời-điểm, tính 21 đặc trưng và lưu trong cơ sở dữ liệu để module dự báo đọc trực tiếp; tầng mô hình so sánh có hệ thống ba chiến lược huấn luyện (offline, online, online + continual) với bốn mô hình học được theo từng mẫu trên 17 năm dữ liệu, có kiểm định thống kê và năm thiết kế đánh giá; và tầng giải thích tính giá trị Shapley chính xác cho mô hình tuyến tính, ánh xạ sang 10 concept thị trường, sinh lời giải thích tự nhiên có kiểm soát bằng LLM và cung cấp qua API cho giao diện web.

Các kết quả chính gồm: (1) SGD với hàm Huber là mô hình tốt nhất ở cả năm thiết kế; (2) học trực tuyến có xu hướng tốt hơn offline nhưng chênh lệch nhỏ và không có ý nghĩa thống kê, trừ trường hợp mô hình boosting cây đóng băng sau thời gian huấn luyện dài; (3) lớp học liên tục dựa trên replay không cải thiện sai số khi tín hiệu yếu, và bộ phát hiện drift dựa trên sai số thực chất phát hiện các đợt biến động tăng; (4) không tổ hợp nào vượt rõ rệt mốc trung bình lịch sử – một kết quả trung thực, phù hợp với lý thuyết thị trường hiệu quả, mà nhiều nghiên cứu dự báo mức giá chưa chỉ ra; (5) giải thích ở mức concept, kèm đối chiếu với chiều kỳ vọng lý thuyết, cho phép người dùng hiểu vì sao mô hình dự báo như vậy và nhận biết khi mô hình đang dùng tín hiệu ngược lý thuyết.

Hạn chế của đồ án gồm: năng lực dự báo lợi suất ngày còn rất thấp; bộ phát hiện drift chưa phát hiện được thay đổi quan hệ thật; giải thích chính xác bằng giá trị Shapley mới áp dụng cho mô hình tuyến tính; phần đánh giá lời giải thích LLM còn ở quy mô nhỏ.

## Hướng phát triển

### Xây dựng bộ phát hiện concept drift chính xác hơn

Bộ phát hiện hiện tại chỉ nhìn độ lớn sai số nên mất thông tin về hướng. Hướng phát triển là theo dõi cả hướng của sai số, ví dụ tích sai số đã chuẩn hóa với từng đặc trưng hoặc chênh lệch sai số giữa mô hình và mốc ngây thơ, đồng thời tách riêng phát hiện thay đổi độ biến động để không nhầm với drift của quan hệ.

### Ứng dụng XAI trong chọn lọc đặc trưng cho bộ dữ liệu

Đường đi trọng số theo concept và tỉ lệ đồng thuận lý thuyết có thể dùng làm tín hiệu chọn lọc đặc trưng: loại hoặc gộp các đặc trưng có đóng góp không ổn định, mang dấu ngược lý thuyết kéo dài hoặc tương quan cao với đặc trưng khác; mở rộng giải thích chính xác cho mô hình cây bằng TreeSHAP.

### Tìm kiếm các phương pháp sử dụng context thời sự trong dự đoán giá vàng

Hệ thống hiện chưa dùng nội dung tin tức. Hướng tiếp theo là đưa thông tin thời sự vào cả mô hình dự báo lẫn lời giải thích, ví dụ dựng kho tin bài và đồ thị tri thức để dẫn bằng chứng cụ thể cho từng concept, và dùng đặc trưng cảm xúc tin tức có độ trễ, lịch sự kiện vĩ mô, hoặc LLM trích xuất sự kiện có cấu trúc từ tin tức, đồng thời mở rộng sang dự báo độ biến động – đại lượng có khả năng dự báo cao hơn nhiều so với lợi suất.

# Tài liệu tham khảo

- [@wahed2026] M. A. Wahed, M. Bashabsheh, and M. Alzubi, "Deep learning framework for gold price forecasting integrating market sentiment," in *Proc. IEEE Int. Conf. Digit. Transform. Intell. Syst. Develop. (DTISD)*, 2026. [Online]. Available: https://doi.org/10.1109/DTISD69661.2026.11668201
- [@baur2010] D. G. Baur and B. M. Lucey, "Is gold a hedge or a safe haven? An analysis of stocks, bonds and gold," *Financial Rev.*, vol. 45, no. 2, pp. 217–229, 2010. [Online]. Available: https://doi.org/10.1111/j.1540-6288.2010.00244.x
- [@mccloskey1989] M. McCloskey and N. J. Cohen, "Catastrophic interference in connectionist networks: The sequential learning problem," *Psychol. Learn. Motiv.*, vol. 24, pp. 109–165, 1989. [Online]. Available: https://doi.org/10.1016/S0079-7421(08)60536-8
- [@parisi2019] G. I. Parisi, R. Kemker, J. L. Part, C. Kanan, and S. Wermter, "Continual lifelong learning with neural networks: A review," *Neural Netw.*, vol. 113, pp. 54–71, 2019. [Online]. Available: https://doi.org/10.1016/j.neunet.2019.01.012
- [@lundberg2017] S. M. Lundberg and S.-I. Lee, "A unified approach to interpreting model predictions," in *Proc. Adv. Neural Inf. Process. Syst. (NeurIPS)*, vol. 30, 2017, pp. 4765–4774. [Online]. Available: https://proceedings.neurips.cc/paper/2017/hash/8a20a8621978632d76c43dfd28b67767-Abstract.html
- [@tarigan2026] D. F. P. Tarigan, D. T. Muharram, N. Anisa, M. Wildan, and N. Limantara, "A comparative study of statistical, machine learning, and deep learning models for multivariate gold price forecasting," in *Proc. IEEE Int. Conf. Robot., Autom. Syst. Ener. Technol. (IRASET)*, 2026. [Online]. Available: https://doi.org/10.1109/IRASET68627.2026.11538489
- [@vidya2020] G. S. Vidya and V. S. Hari, "Gold price prediction and modelling using deep learning techniques," in *Proc. IEEE Recent Adv. Intell. Comput. Syst. (RAICS)*, 2020. [Online]. Available: https://doi.org/10.1109/RAICS51191.2020.9332471
- [@welch2008] I. Welch and A. Goyal, "A comprehensive look at the empirical performance of equity premium prediction," *Rev. Financial Stud.*, vol. 21, no. 4, pp. 1455–1508, 2008. [Online]. Available: https://doi.org/10.1093/rfs/hhm014
- [@gama2014] J. Gama, I. Žliobaitė, A. Bifet, M. Pechenizkiy, and A. Bouchachia, "A survey on concept drift adaptation," *ACM Comput. Surv.*, vol. 46, no. 4, Art. no. 44, 2014. [Online]. Available: https://doi.org/10.1145/2523813
- [@lu2019] J. Lu, A. Liu, F. Dong, F. Gu, J. Gama, and G. Zhang, "Learning under concept drift: A review," *IEEE Trans. Knowl. Data Eng.*, vol. 31, no. 12, pp. 2346–2363, Dec. 2019. [Online]. Available: https://doi.org/10.1109/TKDE.2018.2876857
- [@arrieta2020] A. Barredo Arrieta *et al.*, "Explainable artificial intelligence (XAI): Concepts, taxonomies, opportunities and challenges toward responsible AI," *Inf. Fusion*, vol. 58, pp. 82–115, 2020. [Online]. Available: https://doi.org/10.1016/j.inffus.2019.12.012
- [@vinora2026] A. Vinora, S. Mubeena Fatima, and G. Muthumalar, "Gold price prediction using machine learning," in *Proc. IEEE Int. Conf. Sustain. Expert Syst. (ICSES)*, 2026. [Online]. Available: https://doi.org/10.1109/ICSES66558.2026.11479072
- [@chrisstianto2026] C. Chrisstianto, J. M. Setiyanto, R. U. Sjarif, M. R. Ainurrafik, and S. D. Permai, "Binary classification for next-day gold price movements using machine learning," in *Proc. IEEE Int. Conf. (SIML)*, 2026. [Online]. Available: https://doi.org/10.1109/SIML69834.2026.11621237
- [@hochreiter1997] S. Hochreiter and J. Schmidhuber, "Long short-term memory," *Neural Comput.*, vol. 9, no. 8, pp. 1735–1780, 1997. [Online]. Available: https://doi.org/10.1162/neco.1997.9.8.1735
- [@amini2024] A. Amini and R. Kalantari, "Gold price prediction by a CNN-Bi-LSTM model along with automatic parameter tuning," *PLoS ONE*, vol. 19, no. 3, Art. no. e0298426, 2024. [Online]. Available: https://doi.org/10.1371/journal.pone.0298426
- [@saravanan2026] T. Saravanan, A. G. Balamurugan, N. Gomathi, V. Umadevi, and J. P. Edward John, "A CNN-BiLSTM hybrid model with Bayesian-optimized hyperparameters for improved gold price prediction," in *Proc. IEEE Int. Conf. (TQCEBT)*, 2026. [Online]. Available: https://doi.org/10.1109/TQCEBT67648.2026.11681530
- [@taghipour2025] H. Taghipour, A. Rezaee, and F. Hajati, "Gold price prediction using long short-term memory and multi-layer perceptron with gray wolf optimizer," 2025, *arXiv:2512.22606*. [Online]. Available: https://arxiv.org/abs/2512.22606
- [@daniati2025] T. Daniati, P. H. Gunawan, and Indwiarti, "Gold price prediction with integrated news sentiment analysis using long short-term memory (LSTM)," in *Proc. IEEE Int. Conf. (BTS-I2C)*, 2025. [Online]. Available: https://doi.org/10.1109/BTS-I2C67944.2025.11399462
- [@arnold2026] J. Arnold, F. D. Abinesh, M. Reethiga, and C. H. Genitha, "Multi-modal hybrid attention-based LSTM-CNN framework for real-time gold price forecasting," in *Proc. IEEE Int. Conf. (ICCNCT)*, 2026. [Online]. Available: https://doi.org/10.1109/ICCNCT68477.2026.11590615
- [@caldara2022] D. Caldara and M. Iacoviello, "Measuring geopolitical risk," *Amer. Econ. Rev.*, vol. 112, no. 4, pp. 1194–1225, 2022. [Online]. Available: https://doi.org/10.1257/aer.20191823
- [@yao2023] S. Yao *et al.*, "ReAct: Synergizing reasoning and acting in language models," in *Proc. Int. Conf. Learn. Represent. (ICLR)*, 2023. [Online]. Available: https://arxiv.org/abs/2210.03629
- [@huber1964] P. J. Huber, "Robust estimation of a location parameter," *Ann. Math. Statist.*, vol. 35, no. 1, pp. 73–101, 1964. [Online]. Available: https://doi.org/10.1214/aoms/1177703732
- [@robbins1951] H. Robbins and S. Monro, "A stochastic approximation method," *Ann. Math. Statist.*, vol. 22, no. 3, pp. 400–407, 1951. [Online]. Available: https://doi.org/10.1214/aoms/1177729586
- [@polyak1992] B. T. Polyak and A. B. Juditsky, "Acceleration of stochastic approximation by averaging," *SIAM J. Control Optim.*, vol. 30, no. 4, pp. 838–855, 1992. [Online]. Available: https://doi.org/10.1137/0330046
- [@crammer2006] K. Crammer, O. Dekel, J. Keshet, S. Shalev-Shwartz, and Y. Singer, "Online passive-aggressive algorithms," *J. Mach. Learn. Res.*, vol. 7, pp. 551–585, 2006. [Online]. Available: https://jmlr.org/papers/v7/crammer06a.html
- [@domingos2000] P. Domingos and G. Hulten, "Mining high-speed data streams," in *Proc. 6th ACM SIGKDD Int. Conf. Knowl. Discov. Data Mining (KDD)*, Boston, MA, USA, 2000, pp. 71–80. [Online]. Available: https://doi.org/10.1145/347090.347107
- [@hoeffding1963] W. Hoeffding, "Probability inequalities for sums of bounded random variables," *J. Amer. Statist. Assoc.*, vol. 58, no. 301, pp. 13–30, 1963. [Online]. Available: https://doi.org/10.1080/01621459.1963.10500830
- [@ikonomovska2011] E. Ikonomovska, J. Gama, and S. Džeroski, "Learning model trees from evolving data streams," *Data Mining Knowl. Discov.*, vol. 23, no. 1, pp. 128–168, 2011. [Online]. Available: https://doi.org/10.1007/s10618-010-0201-y
- [@oza2001] N. C. Oza and S. Russell, "Online bagging and boosting," in *Proc. 8th Int. Workshop Artif. Intell. Statist. (AISTATS)*, 2001, pp. 229–236. [Online]. Available: https://proceedings.mlr.press/r3/oza01a.html
- [@gomes2017] H. M. Gomes *et al.*, "Adaptive random forests for evolving data stream classification," *Mach. Learn.*, vol. 106, no. 9–10, pp. 1469–1495, 2017. [Online]. Available: https://doi.org/10.1007/s10994-017-5642-8
- [@gunasekara2024] N. Gunasekara, B. Pfahringer, H. M. Gomes, and A. Bifet, "Gradient boosted trees for evolving data streams," *Mach. Learn.*, vol. 113, 2024. [Online]. Available: https://doi.org/10.1007/s10994-024-06517-y
- [@gama2013] J. Gama, R. Sebastião, and P. P. Rodrigues, "On evaluating stream learning algorithms," *Mach. Learn.*, vol. 90, no. 3, pp. 317–346, 2013. [Online]. Available: https://doi.org/10.1007/s10994-012-5320-9
- [@bifet2007] A. Bifet and R. Gavaldà, "Learning from time-changing data with adaptive windowing," in *Proc. SIAM Int. Conf. Data Mining (SDM)*, 2007, pp. 443–448. [Online]. Available: https://doi.org/10.1137/1.9781611972771.42
- [@page1954] E. S. Page, "Continuous inspection schemes," *Biometrika*, vol. 41, no. 1–2, pp. 100–115, 1954. [Online]. Available: https://doi.org/10.1093/biomet/41.1-2.100
- [@rolnick2019] D. Rolnick, A. Ahuja, J. Schwarz, T. Lillicrap, and G. Wayne, "Experience replay for continual learning," in *Proc. Adv. Neural Inf. Process. Syst. (NeurIPS)*, vol. 32, 2019. [Online]. Available: https://papers.nips.cc/paper/8327-experience-replay-for-continual-learning
- [@kirkpatrick2017] J. Kirkpatrick *et al.*, "Overcoming catastrophic forgetting in neural networks," *Proc. Nat. Acad. Sci.*, vol. 114, no. 13, pp. 3521–3526, 2017. [Online]. Available: https://doi.org/10.1073/pnas.1611835114
- [@vitter1985] J. S. Vitter, "Random sampling with a reservoir," *ACM Trans. Math. Softw.*, vol. 11, no. 1, pp. 37–57, 1985. [Online]. Available: https://doi.org/10.1145/3147.3165
- [@ribeiro2016] M. T. Ribeiro, S. Singh, and C. Guestrin, "'Why should I trust you?': Explaining the predictions of any classifier," in *Proc. 22nd ACM SIGKDD Int. Conf. Knowl. Discov. Data Mining (KDD)*, San Francisco, CA, USA, 2016, pp. 1135–1144. [Online]. Available: https://doi.org/10.1145/2939672.2939778
- [@lundberg2020] S. M. Lundberg *et al.*, "From local explanations to global understanding with explainable AI for trees," *Nat. Mach. Intell.*, vol. 2, no. 1, pp. 56–67, 2020. [Online]. Available: https://doi.org/10.1038/s42256-019-0138-9
- [@shapley1953] L. S. Shapley, "A value for n-person games," in *Contributions to the Theory of Games II*, H. W. Kuhn and A. W. Tucker, Eds. Princeton, NJ, USA: Princeton Univ. Press, 1953, pp. 307–317. [Online]. Available: https://doi.org/10.1515/9781400881970-018
- [@diebold1995] F. X. Diebold and R. S. Mariano, "Comparing predictive accuracy," *J. Bus. Econ. Statist.*, vol. 13, no. 3, pp. 253–263, 1995. [Online]. Available: https://doi.org/10.1080/07350015.1995.10524599
- [@pesaran1992] M. H. Pesaran and A. Timmermann, "A simple nonparametric test of predictive performance," *J. Bus. Econ. Statist.*, vol. 10, no. 4, pp. 461–465, 1992. [Online]. Available: https://doi.org/10.1080/07350015.1992.10509922
- [@hyndman2006] R. J. Hyndman and A. B. Koehler, "Another look at measures of forecast accuracy," *Int. J. Forecast.*, vol. 22, no. 4, pp. 679–688, 2006. [Online]. Available: https://doi.org/10.1016/j.ijforecast.2006.03.001
- [@armstrong1992] J. S. Armstrong and F. Collopy, "Error measures for generalizing about forecasting methods: Empirical comparisons," *Int. J. Forecast.*, vol. 8, no. 1, pp. 69–80, 1992. [Online]. Available: https://doi.org/10.1016/0169-2070(92)90008-W
- [@gneiting2011] T. Gneiting, "Making and evaluating point forecasts," *J. Amer. Statist. Assoc.*, vol. 106, no. 494, pp. 746–762, 2011. [Online]. Available: https://doi.org/10.1198/jasa.2011.r10138
- [@hastie2009] T. Hastie, R. Tibshirani, and J. Friedman, *The Elements of Statistical Learning: Data Mining, Inference, and Prediction*, 2nd ed. New York, NY, USA: Springer, 2009. [Online]. Available: https://doi.org/10.1007/978-0-387-84858-7
- [@cont2001] R. Cont, "Empirical properties of asset returns: Stylized facts and statistical issues," *Quant. Finance*, vol. 1, no. 2, pp. 223–236, 2001. [Online]. Available: https://doi.org/10.1080/713665670
- [@simmons2011] J. P. Simmons, L. D. Nelson, and U. Simonsohn, "False-positive psychology: Undisclosed flexibility in data collection and analysis allows presenting anything as significant," *Psychol. Sci.*, vol. 22, no. 11, pp. 1359–1366, 2011. [Online]. Available: https://doi.org/10.1177/0956797611417632
- [@nosek2018] B. A. Nosek, C. R. Ebersole, A. C. DeHaven, and D. T. Mellor, "The preregistration revolution," *Proc. Natl. Acad. Sci. USA*, vol. 115, no. 11, pp. 2600–2606, 2018. [Online]. Available: https://doi.org/10.1073/pnas.1708274114
- [@delange2022] M. De Lange *et al.*, "A continual learning survey: Defying forgetting in classification tasks," *IEEE Trans. Pattern Anal. Mach. Intell.*, vol. 44, no. 7, pp. 3366–3385, Jul. 2022. [Online]. Available: https://doi.org/10.1109/TPAMI.2021.3057446
- [@wang2024] L. Wang, X. Zhang, H. Su, and J. Zhu, "A comprehensive survey of continual learning: Theory, method and application," *IEEE Trans. Pattern Anal. Mach. Intell.*, vol. 46, no. 8, pp. 5362–5383, Aug. 2024. [Online]. Available: https://doi.org/10.1109/TPAMI.2024.3367329
- [@vandeven2022] G. M. van de Ven, T. Tuytelaars, and A. S. Tolias, "Three types of incremental learning," *Nat. Mach. Intell.*, vol. 4, no. 12, pp. 1185–1197, 2022. [Online]. Available: https://doi.org/10.1038/s42256-022-00568-3
- [@aljundi2019] R. Aljundi, K. Kelchtermans, and T. Tuytelaars, "Task-free continual learning," in *Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR)*, Long Beach, CA, USA, 2019, pp. 11246–11255. [Online]. Available: https://doi.org/10.1109/CVPR.2019.01151
- [@chaudhry2019] A. Chaudhry *et al.*, "On tiny episodic memories in continual learning," 2019, *arXiv:1902.10486*. [Online]. Available: https://doi.org/10.48550/arXiv.1902.10486
- [@morenotorres2012] J. G. Moreno-Torres, T. Raeder, R. Alaiz-Rodríguez, N. V. Chawla, and F. Herrera, "A unifying view on dataset shift in classification," *Pattern Recognit.*, vol. 45, no. 1, pp. 521–530, 2012. [Online]. Available: https://doi.org/10.1016/j.patcog.2011.06.019
- [@french1999] R. M. French, "Catastrophic forgetting in connectionist networks," *Trends Cogn. Sci.*, vol. 3, no. 4, pp. 128–135, 1999. [Online]. Available: https://doi.org/10.1016/S1364-6613(99)01294-2
- [@mermillod2013] M. Mermillod, A. Bugaiska, and P. Bonin, "The stability-plasticity dilemma: Investigating the continuum from catastrophic forgetting to age-limited learning effects," *Front. Psychol.*, vol. 4, Art. no. 504, 2013. [Online]. Available: https://doi.org/10.3389/fpsyg.2013.00504
- [@lopezpaz2017] D. Lopez-Paz and M. Ranzato, "Gradient episodic memory for continual learning," in *Proc. Adv. Neural Inf. Process. Syst. (NeurIPS)*, vol. 30, 2017, pp. 6467–6476. [Online]. Available: https://proceedings.neurips.cc/paper/2017/hash/f87522788a2be2d171666752f97ddebb-Abstract.html
- [@hinkley1971] D. V. Hinkley, "Inference about the change-point from cumulative sum tests," *Biometrika*, vol. 58, no. 3, pp. 509–523, 1971. [Online]. Available: https://doi.org/10.1093/biomet/58.3.509
- [@ibrahim2024] A. Ibrahim *et al.*, "Simple and scalable strategies to continually pre-train large language models," *Trans. Mach. Learn. Res.*, 2024. [Online]. Available: https://openreview.net/forum?id=DimPeeCxKO

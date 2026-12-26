# ĐỀ CƯƠNG TỔNG QUAN DỰ ÁN TỐT NGHIỆP

**Tên đề tài:** Xây dựng hệ thống AI Agent dự đoán biến động giá vàng, ứng dụng Continual Learning và Context-Level Explainable AI (XAI).

---

## 1. Lý do chọn đề tài / Đặt vấn đề

Các mô hình học máy (ML) truyền thống dự đoán trong lĩnh vực tài chính thường mang tính chất "hộp đen" (black-box), khó giải thích nguyên nhân ra quyết định cho người dùng. Mặc dù đã có các phương pháp giải thích theo mức độ đặc trưng (Feature-level XAI như SHAP), người dùng phổ thông vẫn khó nắm bắt được bối cảnh tổng thể (Ví dụ: thay vì biết tham số `DXY` đóng góp -0.31, người dùng muốn biết *"Thị trường đang ở trạng thái nào? Có phải do USD suy yếu?"*). 

Bên cạnh đó, thị trường tài chính luôn biến động (concept drift), khiến các mô hình tĩnh nhanh chóng bị giảm hiệu suất theo thời gian.

Dự án này được đề xuất nhằm giải quyết các vấn đề trên bằng cách: 
- Bổ sung một lớp **Context Engine** nhằm dịch các con số kỹ thuật khô khan thành các khái niệm kinh tế vĩ mô dễ hiểu (Market Concepts).
- Áp dụng cơ chế **Continual Learning** để mô hình tự động thích nghi với dữ liệu mới.
- Sử dụng **AI Agent** kết hợp LLM để giao tiếp và giải thích kết quả dự đoán bằng ngôn ngữ tự nhiên.

---

## 2. Mục tiêu nghiên cứu

1. **Xây dựng mô hình Machine Learning** (XGBoost/LightGBM) dự đoán biến động tỷ suất sinh lời của giá vàng trong ngắn hạn.
2. **Đề xuất và cài đặt kiến trúc Context-Level XAI:** Gom nhóm và chuyển đổi mức độ đóng góp của các đặc trưng (từ SHAP) thành các khái niệm thị trường có ý nghĩa với con người (như: Áp lực lạm phát, Nhu cầu trú ẩn an toàn, v.v.).
3. **Tích hợp luồng Continual Learning:** Tự động phát hiện sự thay đổi trong phân phối dữ liệu (Data Drift / Explanation Drift) để kích hoạt quá trình huấn luyện lại (Retraining) và cập nhật phiên bản mô hình mới.
4. **Phát triển AI Agent:** Đóng vai trò điều phối (Orchestrator), sử dụng LLM để diễn dịch kết quả dự đoán và XAI thành câu trả lời tự nhiên có căn cứ (evidence-grounded), giúp loại bỏ rủi ro mô hình tự bịa số liệu (hallucination).

---

## 3. Phạm vi và Giới hạn đề tài

- **Dữ liệu:** Tập trung vào các chỉ số tài chính, vĩ mô cơ bản có ảnh hưởng đến giá vàng (Gold, DXY, US10Y Yield, VIX, Oil...). Giới hạn ở việc dự đoán biến động thay vì dự đoán chính xác giá trị tuyệt đối.
- **Mô hình dự đoán:** Ưu tiên sử dụng các mô hình học máy dạng cây (Tree-based) do tính tương thích cao với dữ liệu bảng (Tabular data) và dễ dàng tích hợp với TreeSHAP để giải thích. Không tập trung vào các cấu trúc Deep Learning quá phức tạp.
- **Quy mô thực hiện:** Hệ thống dạng nguyên mẫu (Prototype/MVP) hoàn chỉnh, thực hiện trong 8 tuần với nhóm 3 sinh viên.

---

## 4. Kiến trúc hệ thống tổng quan

Hệ thống được thiết kế gồm 4 khối chính:

1. **Tầng Dữ liệu & Huấn luyện (Data & Prediction):** Pipeline thu thập dữ liệu tự động, trích xuất đặc trưng và đưa vào huấn luyện mô hình dự đoán.
2. **Tầng Giải thích (Context XAI):** Luồng xử lý từ: *Raw Data → Prediction Model → SHAP → Context Engine → Context Score*.
3. **Tầng Học liên tục (Continual Learning):** Module giám sát dữ liệu mới (New data), kiểm tra Drift và tự động đánh giá mô hình ứng viên (Candidate Model) so với mô hình hiện tại (Champion Model).
4. **Tầng Tương tác (AI Agent / Frontend):** Giao diện Chatbot/Dashboard nơi người dùng đặt câu hỏi. Agent sẽ gọi các API nội bộ (Prediction, XAI, News) để tạo Object giải thích, sau đó dùng LLM chuyển đổi thành văn bản.

---

## 5. Kế hoạch triển khai dự kiến (Phân công nhóm 3 người)

- **Sinh viên 1 (Data + Prediction):** Xây dựng Data Pipeline, Feature Engineering, huấn luyện các mô hình Baseline và mô hình chính (XGBoost/LightGBM), thực hiện Backtesting.
- **Sinh viên 2 (XAI + Continual Learning):** Cài đặt SHAP, thiết kế Context Engine (ánh xạ Feature → Concept), xây dựng luồng phát hiện Drift và Continual Learning pipeline (Đóng vai trò nghiên cứu chính).
- **Sinh viên 3 (AI Agent + Application):** Xây dựng kiến trúc Agent (LangGraph), tích hợp LLM, xử lý RAG/News retrieval và thiết kế giao diện Frontend (Streamlit) cho người dùng cuối.

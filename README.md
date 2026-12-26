# Dự báo biến động giá vàng với Continual Learning và Explainable AI

Đồ án tốt nghiệp: hệ thống AI Agent dự báo giá vàng cho phiên giao dịch kế tiếp, tự học thêm sau mỗi phiên, giải thích vì sao dự báo như vậy và trả lời câu hỏi bằng số liệu thật.

![Trang tổng quan](docs/bao_cao/demo/demo_web_dashboard.png)

## Tính năng

- **Dữ liệu tự động:** thu thập từ các nguồn công khai, miễn phí; tính 21 feature theo ngày, có kiểm tra chống rò rỉ dữ liệu tương lai.
- **Học liên tục:** mô hình học thêm sau mỗi phiên, phát hiện khi thị trường đổi quy luật (drift) và ôn lại mẫu cũ.
- **Giải thích dự báo:** gộp đóng góp của 21 feature thành 10 nhóm yếu tố thị trường, kèm bằng chứng.
- **Hỏi đáp:** Agent trả lời bằng tiếng Việt; số liệu trong câu trả lời được đối chiếu với dữ liệu trước khi hiển thị.

## Chạy nhanh (Windows)

Cần Python 3.11+ và JDK 11+. Chạy trong PowerShell, từ thư mục gốc của dự án:

```powershell
python -m venv data-pipeline\.venv
data-pipeline\.venv\Scripts\python.exe -m pip install -r data-pipeline\requirements.txt
python -m venv ocl-xai\.venv
ocl-xai\.venv\Scripts\python.exe -m pip install -r ocl-xai\requirements.txt
Copy-Item data-pipeline\.env.example data-pipeline\.env
```

Mở `data-pipeline\.env`, xoá giá trị mẫu của `FRED_API_KEY` (hoặc điền khóa thật), rồi chạy:

```powershell
data-pipeline\.venv\Scripts\python.exe run_project.py
```

Lần đầu mất vài phút để tải dữ liệu từ 2003. Trang web tự mở tại <http://127.0.0.1:3333/>. Hướng dẫn đầy đủ: [docs/GUIDELINE.md](docs/GUIDELINE.md).

## Cấu trúc

| Thư mục, file | Nội dung |
|---|---|
| `data-pipeline/` | Thu thập dữ liệu, feature, database, Agent, trang web |
| `ocl-xai/` | Học online + continual, phát hiện drift, dự báo, XAI |
| `run_project.py` | Chạy cả hệ thống bằng một lệnh |
| `scripts/`, `schedule.json` | Tự chạy hằng ngày |
| `docs/` | Tài liệu, quyển đồ án, hình |

## Công nghệ

Python, FastAPI, LangGraph, PostgreSQL hoặc SQLite, scikit-learn, CapyMOA, Claude hoặc Gemini (tuỳ chọn).

## Tài liệu

| Tài liệu | Nội dung |
|---|---|
| [GUIDELINE.md](docs/GUIDELINE.md) | Cài đặt, chạy, tự chạy hằng ngày, xử lý lỗi |
| [HE_THONG.md](docs/HE_THONG.md) | Kiến trúc và luồng của toàn bộ hệ thống |
| [DATA_PIPELINE.md](docs/DATA_PIPELINE.md) | Nguồn dữ liệu, 21 feature, database, API |
| [OCL_XAI.md](docs/OCL_XAI.md) | Mô hình, continual learning, kết quả, XAI |
| [AGENT.md](docs/AGENT.md) | Agent hỏi đáp và guardrail |

## Lưu ý

Hệ thống phục vụ nghiên cứu, không phải lời khuyên đầu tư. Trong thực nghiệm, không mô hình nào hơn rõ rệt cách dự báo ngây thơ; số liệu ở [OCL_XAI.md](docs/OCL_XAI.md).

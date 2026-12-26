# Toàn bộ hệ thống

Hệ thống AI Agent dự báo biến động giá vàng theo ngày: mô hình học tăng dần sau mỗi phiên (online + continual learning), giải thích dự báo theo 10 nhóm yếu tố thị trường (XAI), và trả lời câu hỏi bằng số liệu thật.

Chi tiết từng phần: [DATA_PIPELINE.md](DATA_PIPELINE.md), [OCL_XAI.md](OCL_XAI.md), [AGENT.md](AGENT.md).

## 1. Kiến trúc

```mermaid
flowchart LR
    SRC["Nguồn công khai<br/>Yahoo, FRED, Treasury, NY Fed,<br/>GPR, SPDR, CFTC"] --> DP["data-pipeline<br/>thu thập, làm sạch,<br/>21 feature"]
    DP --> DB[("PostgreSQL / SQLite<br/>features_daily")]
    DB -->|chỉ đọc| ML["ocl-xai<br/>SGD + P3, drift, XAI"]
    ML --> API["API mô hình :3334"]
    API --> WEB["Web + Agent :3333"]
    DB --> WEB
    API -->|lịch sử dự báo| DB
```

| Thư mục | Nhiệm vụ |
|---|---|
| `data-pipeline/` | Dữ liệu, feature, database, Agent, web và API cổng 3333 |
| `ocl-xai/` | Học online + continual, phát hiện drift, dự báo, XAI, API cổng 3334 |
| `run_project.py` | Chạy cả hệ thống bằng một lệnh |
| `scripts/`, `schedule.json` | Tự chạy hằng ngày |
| `docs/` | 4 tài liệu này; quyển đồ án, hình và slide ở `docs/bao_cao/` |

`data-pipeline` trước đây là `module-1`, `ocl-xai` là `module-3`. `module-2` đã bỏ, phần XAI của nó nay nằm trong `ocl-xai`; bản cũ ở git tag `archive/module-2`.

## 2. Luồng chạy mỗi ngày

1. `data-pipeline` tải phiên mới, kiểm tra chất lượng, tính 21 feature rồi thay bảng `features_daily`.
2. `ocl-xai` đọc bảng đó, học phiên vừa có kết quả, dự báo phiên kế tiếp và giải thích.
3. Dự báo được lưu vào bảng `forecast_history`. Kết quả thật tự điền khi phiên kế tiếp có giá.
4. Web hiển thị nến, dự báo, lịch sử và giải thích; Agent trả lời câu hỏi.

## 3. Cài đặt (Windows, PowerShell)

Cần Git, Python 3.11 trở lên, JDK 11 trở lên (cho CapyMOA). PostgreSQL là tuỳ chọn. Mọi lệnh chạy từ thư mục gốc.

```powershell
python -m venv data-pipeline\.venv
data-pipeline\.venv\Scripts\python.exe -m pip install -r data-pipeline\requirements.txt
python -m venv ocl-xai\.venv
ocl-xai\.venv\Scripts\python.exe -m pip install -r ocl-xai\requirements.txt
Copy-Item data-pipeline\.env.example data-pipeline\.env
```

Điền `data-pipeline\.env` (không commit file này):

| Biến | Ý nghĩa |
|---|---|
| `FRED_API_KEY` | Xoá giá trị mẫu; để trống thì dùng nguồn dự phòng U.S. Treasury |
| `M2_XAI_URL`, `M3_CONTINUAL_URL` | `http://127.0.0.1:3334`. Để trống thì Agent trả **số mô phỏng** khi không chạy qua `run_project.py` |
| `DATABASE_URL` | Trống = SQLite; hoặc `postgresql://goldai:<mật khẩu>@localhost:5432/goldai` |
| `ANTHROPIC_API_KEY`, `GEMINI_API_KEY` | Tuỳ chọn; không có thì câu trả lời dùng mẫu câu |

**PostgreSQL.** Tạo role `goldai` và database `goldai`. Bản portable đặt ở `%LOCALAPPDATA%\PostgreSQL-portable` và không tự bật sau khi khởi động máy:

```powershell
powershell -ExecutionPolicy Bypass -File data-pipeline\scripts\postgres.ps1 start
```

Chuyển dữ liệu SQLite cũ sang (một lần), chạy trong `data-pipeline`: `.venv\Scripts\python.exe -m scripts.migrate_to_postgres`.

## 4. Chạy

```powershell
data-pipeline\.venv\Scripts\python.exe run_project.py
```

Lần đầu tải lịch sử từ 2003, mất vài phút. Web ở <http://127.0.0.1:3333/>, tài liệu API mô hình ở <http://127.0.0.1:3334/docs>. `Ctrl+C` để dừng.

| Tuỳ chọn | Ý nghĩa |
|---|---|
| `--serve-only` | Chỉ mở web trên kết quả đã có |
| `--skip-data` | Không tải dữ liệu |
| `--no-serve` | Chỉ cập nhật và dự báo |
| `--rebuild` | Học lại mô hình từ 2003 |
| `--no-llm` | Không gọi LLM khi giải thích dự báo |
| `--port`, `--model-port` | Đổi cổng web, cổng mô hình |

## 5. Tự chạy hằng ngày

`schedule.json` chọn cách hẹn giờ: `windows` (Task Scheduler, đang dùng, 13:00 thứ Ba đến thứ Bảy), `python` (giữ một terminal mở) hoặc `off`. Sửa file này, hoặc đổi chỗ thư mục dự án, thì chạy lại:

```powershell
data-pipeline\.venv\Scripts\python.exe scripts\daily.py apply
```

Lệnh khác: `daily.py run` (chạy ngay một lần), `daily.py status` (lần chạy trước và kế tiếp). Log ở `data-pipeline\logs\`.

## 6. Kiểm thử

```powershell
cd data-pipeline; .venv\Scripts\python.exe -m pytest -q; cd ..
cd ocl-xai; .venv\Scripts\python.exe -m pytest final\tests -q -p no:faulthandler; cd ..
```

Test không đụng database thật.

## 7. Lỗi thường gặp

| Hiện tượng | Cách xử lý |
|---|---|
| Không mở được database | Bật PostgreSQL, kiểm tra `DATABASE_URL` |
| Lỗi CapyMOA hoặc JVM | Cài JDK 11+, thử `java -version` trong terminal mới |
| Agent trả số mô phỏng | Điền `M2_XAI_URL`, `M3_CONTINUAL_URL`, khởi động lại |
| Quality Gate FAIL | Một nguồn lỗi hoặc quá hạn; dữ liệu cũ được giữ nguyên, chạy lại sau |
| Cổng đã bị dùng | Thêm `--port 3343 --model-port 3344` |

## 8. Giới hạn

- Dữ liệu theo ngày, không phải thời gian thực.
- Dự báo giá vàng theo ngày rất khó: không mô hình nào hơn rõ rệt cách dự báo ngây thơ (số liệu ở [OCL_XAI.md](OCL_XAI.md)). Kết quả không phải lời khuyên đầu tư.
- API chưa có xác thực, chỉ nghe trên `127.0.0.1`. Chưa chạy thử trên Linux.

# Hướng dẫn chạy hệ thống

Viết cho Windows và PowerShell. Mọi lệnh chạy từ **thư mục gốc** của dự án, trừ khi ghi khác.

## 1. Cần có trước

| Phần mềm | Ghi chú |
|---|---|
| Git | Lấy mã nguồn |
| Python 3.11 trở lên | Đã chạy với 3.14 |
| JDK 11 trở lên | Cho CapyMOA; lệnh `java -version` phải chạy được |
| PostgreSQL | Tuỳ chọn; không có thì dùng SQLite |

Cần Internet để tải dữ liệu.

## 2. Cài đặt (một lần)

**Bước 1. Lấy mã nguồn**

```powershell
git clone https://github.com/khoivux/DATN.git
cd DATN
```

**Bước 2. Cài thư viện.** Mỗi module có môi trường riêng:

```powershell
python -m venv data-pipeline\.venv
data-pipeline\.venv\Scripts\python.exe -m pip install -r data-pipeline\requirements.txt
python -m venv ocl-xai\.venv
ocl-xai\.venv\Scripts\python.exe -m pip install -r ocl-xai\requirements.txt
```

**Bước 3. Tạo file cấu hình**

```powershell
Copy-Item data-pipeline\.env.example data-pipeline\.env
```

Mở `data-pipeline\.env` và sửa (không đưa file này lên git):

| Biến | Giá trị |
|---|---|
| `FRED_API_KEY` | Khóa FRED; không có thì **xoá giá trị mẫu**, hệ thống dùng U.S. Treasury |
| `M2_XAI_URL`, `M3_CONTINUAL_URL` | `http://127.0.0.1:3334` |
| `DATABASE_URL` | Để trống = SQLite; PostgreSQL xem mục 3 |
| `ANTHROPIC_API_KEY` hoặc `GEMINI_API_KEY` | Tuỳ chọn, có thể tốn phí; không có thì câu trả lời dùng mẫu câu |

## 3. PostgreSQL (tuỳ chọn)

1. Cài PostgreSQL, rồi tạo tài khoản và database bằng `psql`:

   ```sql
   CREATE ROLE goldai LOGIN PASSWORD 'mat-khau-cua-ban';
   CREATE DATABASE goldai OWNER goldai;
   ```

2. Điền vào `data-pipeline\.env`:

   ```
   DATABASE_URL=postgresql://goldai:mat-khau-cua-ban@localhost:5432/goldai
   ```

   Mật khẩu nên chỉ gồm chữ và số.

3. Bản portable (đặt ở `%LOCALAPPDATA%\PostgreSQL-portable`) không tự bật. Sau mỗi lần khởi động máy, chạy:

   ```powershell
   powershell -ExecutionPolicy Bypass -File data-pipeline\scripts\postgres.ps1 start
   ```

4. Đã có dữ liệu trong SQLite thì chuyển sang (một lần):

   ```powershell
   cd data-pipeline; .venv\Scripts\python.exe -m scripts.migrate_to_postgres; cd ..
   ```

## 4. Chạy

**Chạy đầy đủ:** cập nhật dữ liệu, học, dự báo, rồi mở web.

```powershell
data-pipeline\.venv\Scripts\python.exe run_project.py
```

**Chỉ mở web** trên kết quả đã có (nhanh, hợp khi demo):

```powershell
data-pipeline\.venv\Scripts\python.exe run_project.py --serve-only
```

Lần đầu phải chạy đầy đủ; bước tải dữ liệu từ 2003 mất vài phút. Giữ cửa sổ PowerShell mở, bấm `Ctrl+C` để dừng.

| Địa chỉ | Nội dung |
|---|---|
| <http://127.0.0.1:3333/> | Trang web và khung hỏi Agent |
| <http://127.0.0.1:3333/docs> | API của web |
| <http://127.0.0.1:3334/docs> | API mô hình |

| Tuỳ chọn | Ý nghĩa |
|---|---|
| `--serve-only` | Chỉ mở web |
| `--skip-data` | Không tải dữ liệu, vẫn dự báo và mở web |
| `--no-serve` | Cập nhật và dự báo, không mở web |
| `--rebuild` | Học lại mô hình từ 2003 |
| `--no-llm` | Không gọi LLM khi giải thích dự báo |
| `--no-browser` | Không tự mở trình duyệt |
| `--port`, `--model-port` | Đổi cổng web, cổng mô hình |

## 5. Demo việc học khi có phiên mới

```powershell
ocl-xai\.venv\Scripts\python.exe scripts\gia_lap_phien_moi.py --sessions 3 --pause
```

Lệnh này giả lập từng phiên mới từ dữ liệu đã có và dừng chờ Enter trước mỗi phiên. Nó chỉ đọc database, không ảnh hưởng dự báo thật.

## 6. Tự chạy hằng ngày

Chọn cách hẹn giờ ở `method` trong `schedule.json`:

| `method` | Cách chạy |
|---|---|
| `windows` | Task Scheduler, 13:00 thứ Ba đến thứ Bảy; phải đang đăng nhập Windows |
| `python` | Một cửa sổ PowerShell luôn mở, chạy `scripts\daily.py serve` |
| `off` | Không tự chạy |

Sau khi sửa `schedule.json` hoặc đổi chỗ thư mục dự án:

```powershell
data-pipeline\.venv\Scripts\python.exe scripts\daily.py apply
```

Xem lần chạy trước và lần kế tiếp (kết quả 0 là tốt):

```powershell
data-pipeline\.venv\Scripts\python.exe scripts\daily.py status
```

Log nằm ở `data-pipeline\logs\daily_<ngày>.log`.

## 7. Kiểm thử

```powershell
cd data-pipeline; .venv\Scripts\python.exe -m pytest -q; cd ..
cd ocl-xai; .venv\Scripts\python.exe -m pytest final\tests -q -p no:faulthandler; cd ..
```

Mặc định test không đụng database thật.

## 8. Lỗi thường gặp

| Hiện tượng | Cách xử lý |
|---|---|
| Không mở được database | Bật PostgreSQL (mục 3), kiểm tra `DATABASE_URL` |
| Lỗi CapyMOA hoặc JVM | Cài JDK 11+, mở cửa sổ mới, thử `java -version` |
| Thiếu `torch` | `ocl-xai\.venv\Scripts\python.exe -m pip install torch torchvision` |
| Web báo không gọi được `ocl-xai` | API cổng 3334 chưa chạy; dừng rồi chạy lại `run_project.py` |
| Agent trả số mô phỏng | Điền `M2_XAI_URL`, `M3_CONTINUAL_URL`, khởi động lại |
| Quality Gate FAIL | Một nguồn lỗi hoặc quá hạn; dữ liệu cũ được giữ nguyên, chạy lại sau |
| Cổng đã bị dùng | Thêm `--port 3343 --model-port 3344` |
| Chữ tiếng Việt lỗi trong PowerShell | Chạy `$env:PYTHONIOENCODING = "utf-8"` trước |

## 9. Cập nhật từ bản cũ (`module-1`, `module-3`)

Hai thư mục đã đổi tên thành `data-pipeline` và `ocl-xai`. Sau khi kéo mã mới, git không tự chuyển các file nằm ngoài git. Hãy tự chuyển:

- `module-1\.env` và `module-1\data\` sang `data-pipeline\`
- `module-3\final\data\processed\` sang `ocl-xai\final\data\processed\`

Sau đó tạo lại hai `.venv` (mục 2) và chạy lại `daily.py apply` (mục 6).

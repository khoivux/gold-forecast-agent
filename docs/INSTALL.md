# Hướng dẫn cài đặt và chạy project

Viết cho Windows + PowerShell. Mọi lệnh chạy từ **thư mục gốc** của repo, trừ khi ghi khác.

## 1. Cần có trước

| Phần mềm | Dùng cho | Ghi chú |
|---|---|---|
| Git | lấy mã nguồn | |
| Python 3.11 trở lên | cả hai module | đã chạy thử với 3.14.7 |
| JDK 11 trở lên | CapyMOA (ocl-xai) | đã chạy thử với JDK 22; `java -version` phải chạy được |
| PostgreSQL | database (tuỳ chọn) | không cài thì project dùng SQLite, bỏ qua mục 3 |

Cần mạng để tải dữ liệu (Yahoo Finance, FRED, U.S. Treasury, NY Fed, GPR, SPDR, CFTC).

## 2. Tải mã nguồn và cài thư viện

```powershell
git clone <địa chỉ repo> DATN
cd DATN

python -m venv data-pipeline\.venv
data-pipeline\.venv\Scripts\python.exe -m pip install -r data-pipeline\requirements.txt

python -m venv ocl-xai\.venv
ocl-xai\.venv\Scripts\python.exe -m pip install -r ocl-xai\requirements.txt

Copy-Item data-pipeline\.env.example data-pipeline\.env
```

Mỗi module có `.venv` riêng. Thư mục `module-2` đã bỏ (lưu ở tag `archive/module-2`).

Mở `data-pipeline\.env` và điền:

```
FRED_API_KEY=            # xoá giá trị mẫu; để trống thì dùng nguồn dự phòng U.S. Treasury
M2_XAI_URL=http://127.0.0.1:3334
M3_CONTINUAL_URL=http://127.0.0.1:3334
DATABASE_URL=            # để trống = SQLite; PostgreSQL xem mục 3
```

Hai URL để trống thì chat Agent trả **số giả (mock)**. Không commit file `.env`.

## 3. PostgreSQL (tuỳ chọn)

Chọn một trong hai cách cài.

### Cách A — bộ cài Windows

Tải từ <https://www.postgresql.org/download/windows/> và cài (server tự bật cùng Windows). Sau đó mở **SQL Shell (psql)**, đăng nhập bằng `postgres`:

```sql
CREATE ROLE goldai LOGIN PASSWORD 'doi-mat-khau-nay';
CREATE DATABASE goldai OWNER goldai;
CREATE DATABASE goldai_test OWNER goldai;   -- chỉ cần nếu chạy test trên PostgreSQL
```

### Cách B — bản portable (không cần quyền admin)

Tải file zip binary từ <https://www.enterprisedb.com/download-postgresql-binaries> (đã chạy thử 18.6), giải nén để có `%LOCALAPPDATA%\PostgreSQL-portable\pgsql\bin`, rồi:

```powershell
$pg = "$env:LOCALAPPDATA\PostgreSQL-portable"
& "$pg\pgsql\bin\initdb.exe" -D "$pg\data" -U postgres -E UTF8 --locale=C --auth=scram-sha-256 -W   # hỏi mật khẩu postgres
powershell -ExecutionPolicy Bypass -File data-pipeline\scripts\postgres.ps1 start
& "$pg\pgsql\bin\psql.exe" -h localhost -U postgres -c "CREATE ROLE goldai LOGIN PASSWORD 'doi-mat-khau-nay'" -c "CREATE DATABASE goldai OWNER goldai" -c "CREATE DATABASE goldai_test OWNER goldai"
```

Bản portable **không tự bật** sau khi khởi động máy: chạy lại lệnh `postgres.ps1` (`start`, `stop`, `status`).

### Khai báo cho project

Trong `data-pipeline\.env` (ocl-xai đọc cùng chỗ này):

```
DATABASE_URL=postgresql://goldai:doi-mat-khau-nay@localhost:5432/goldai
```

Mật khẩu có ký tự đặc biệt (`@ : / # %`) thì phải mã hoá kiểu URL; đơn giản nhất là chỉ dùng chữ và số.

Đã có dữ liệu trong SQLite từ trước thì chép sang (một lần, file SQLite không bị sửa):

```powershell
cd data-pipeline
.venv\Scripts\python.exe -m scripts.migrate_to_postgres
cd ..
```

## 4. Chạy

```powershell
data-pipeline\.venv\Scripts\python.exe run_project.py
```

1. data-pipeline: lần đầu tải lịch sử từ 2003 (vài phút), các lần sau chỉ cập nhật phiên mới.
2. ocl-xai: học online + continual, dự báo phiên kế tiếp, giải thích (XAI).
3. Mở web tại <http://127.0.0.1:3333/> (data-pipeline). API mô hình của ocl-xai ở <http://127.0.0.1:3334/docs>. `Ctrl+C` dừng cả hai.

| Tuỳ chọn | Ý nghĩa |
|---|---|
| `--skip-data` | không tải dữ liệu |
| `--serve-only` | chỉ mở web trên kết quả đã có |
| `--no-serve` | chỉ cập nhật và dự báo (chạy theo lịch) |
| `--rebuild` | học lại mô hình từ 2003 |
| `--no-llm` | không gọi Claude |

### Giao diện chat của data-pipeline (tuỳ chọn)

Giữ web ở trên đang chạy, mở thêm terminal:

```powershell
cd data-pipeline
.venv\Scripts\python.exe -m streamlit run frontend\app.py --server.port 3335   # http://localhost:3335
.venv\Scripts\python.exe -m uvicorn api.main:app --port 3333                    # API, chạy ở terminal khác nếu cần
```

### Lời giải thích bằng Claude (tuỳ chọn, tốn phí API)

Không có key thì giải thích được dựng theo mẫu cố định. ocl-xai chỉ đọc key từ biến môi trường:

```powershell
$env:ANTHROPIC_API_KEY = "<key>"
data-pipeline\.venv\Scripts\python.exe run_project.py
```

Chat Agent của data-pipeline đọc `ANTHROPIC_API_KEY` trong `data-pipeline\.env`.

## 5. Kiểm tra sau khi cài

```powershell
cd data-pipeline; .venv\Scripts\python.exe -m pytest -q; cd ..
cd ocl-xai; .venv\Scripts\python.exe -m pytest final\tests -q -p no:faulthandler; cd ..   # khoảng 15 phút
```

- Test mặc định không đụng vào database thật. Muốn chạy trên PostgreSQL: `$env:TEST_DATABASE_URL="postgresql://goldai:...@localhost:5432/goldai_test"`.
- `final\tests\test_features.py` bị bỏ qua nếu chưa dựng dữ liệu riêng của ocl-xai; đó là bình thường.

## 6. Lỗi thường gặp

| Hiện tượng | Cách xử lý |
|---|---|
| "Không mở được database của data-pipeline" | Server PostgreSQL chưa bật, hoặc `DATABASE_URL` sai |
| Lỗi CapyMOA / JVM | Cài JDK 11+, mở terminal mới, thử `java -version` |
| Lỗi thiếu `torch` | `pip install torch torchvision` trong `ocl-xai\.venv` |
| Cổng 3333 / 3334 đã dùng | `run_project.py --port 3343 --model-port 3344` (nếu dùng chat Agent, đổi cả hai URL trong `.env` sang cổng mô hình) |
| Chat trả số giả | Điền `M2_XAI_URL`, `M3_CONTINUAL_URL`, khởi động lại |
| Quality Gate FAIL | Một nguồn dữ liệu lỗi hoặc quá hạn; Feature Store cũ được giữ nguyên, chạy lại sau |
| Chữ tiếng Việt lỗi trong terminal | `$env:PYTHONIOENCODING = "utf-8"` |

## 7. Tự chạy hằng ngày

Mỗi lần chạy: bật PostgreSQL portable (nếu dùng) → cập nhật dữ liệu → học và dự báo. Log ở `data-pipeline\logs\daily_<ngày>.log`.

Chọn cách hẹn giờ trong **`schedule.json`** (thư mục gốc):

```json
{ "method": "windows", ... }
```

| `method` | Ai canh giờ | Giờ tính theo | Cần giữ terminal mở |
|---|---|---|---|
| `windows` | Windows Task Scheduler | đồng hồ máy (`windows.time`) | không |
| `python` | tiến trình Python | `python.timezone` (mặc định New York) | có |
| `off` | không tự chạy | | |

Sau **mỗi lần sửa** `schedule.json`:

```powershell
data-pipeline\.venv\Scripts\python.exe scripts\daily.py apply     # cài hoặc gỡ tác vụ Windows
data-pipeline\.venv\Scripts\python.exe scripts\daily.py serve     # chỉ khi method = python; để cửa sổ này mở
```

Lệnh khác: `daily.py run` (chạy ngay một lần), `daily.py status` (lần chạy kế và kết quả lần trước, 0 = tốt).

- `windows`: chỉ chạy khi bạn **đã đăng nhập Windows**; lỡ giờ thì chạy bù; lỗi thì thử lại 3 lần, cách 30 phút.
- `python`: đóng terminal hoặc khởi động lại máy thì phải chạy `serve` lại; máy ngủ qua giờ hẹn thì chạy bù nếu trễ không quá 6 tiếng; không tự thử lại khi lỗi.
- Đổi giờ trong `schedule.json` khi đang `serve` thì dừng rồi chạy lại.
- Đổi chỗ thư mục repo thì `apply` lại.
- Không cần `python -m data_agent.scheduler` (lệnh đó chỉ chạy data-pipeline).

Tài liệu chi tiết: `docs/data-pipeline/README.md`, `docs/data-pipeline/data_catalog.md`, `docs/ocl-xai/README.md`.

# Project Rules — Bắt buộc cho AI Code Generation

## Quy tắc số 1: ĐỌC CONCEPT.md TRƯỚC KHI LÀM BẤT CỨ ĐIỀU GÌ

Trước khi viết bất kỳ dòng code nào, bạn **BẮT BUỘC** phải:

1. Đọc file `CONCEPT.md` tại root của project
2. Hiểu kiến trúc tổng thể
3. Biết các thành viên khác đã làm gì
4. Biết các quy ước (naming, data format, API contract)

**KHÔNG ĐƯỢC** bỏ qua bước này. Nếu không đọc, bạn có thể:
- Tạo code trùng lặp với người khác
- Đặt tên không đúng quy ước
- Phá vỡ API contract giữa các thành phần
- Tạo ra bugs do không hiểu data flow

## Quy tắc số 2: CẬP NHẬT CONCEPT.md SAU KHI HOÀN THÀNH

Sau khi hoàn thành code, bạn **BẮT BUỘC** phải cập nhật `CONCEPT.md`:

1. Thêm file mới vào bảng tương ứng (models, xai, db, api, scripts...)
2. Cập nhật changelog ở cuối file
3. Nếu thêm feature mới: cập nhật `config/concepts.yaml`
4. Nếu thay đổi data format hoặc API: cập nhật mục Quy ước chung

## Quy tắc số 3: ĐỌC config/concepts.yaml

Nếu công việc liên quan đến features, concepts, hoặc XAI:
- Đọc `config/concepts.yaml` để biết concept mapping hiện tại
- Khi thêm feature mới: thêm vào concept phù hợp trong YAML
- Khi thêm concept mới: tạo block mới theo format có sẵn

## Quy tắc số 4: TUÂN THỦ QUY ƯỚC ĐÃ CÓ

- **Feature naming:** snake_case, tiếng Anh (vd: `gpr_index`, `us_10y_yield`)
- **Data format:** CSV/Parquet, cột `timestamp` kiểu datetime, hourly
- **Target:** `target_return` = % thay đổi giá vàng sau 24h
- **TimeSeriesSplit:** KHÔNG dùng random k-fold cho time series data
- **DB:** Dùng SQLAlchemy ORM, models tại `db/models.py`
- **API:** FastAPI, endpoints tại `api/`

## Quy tắc số 5: KHÔNG HARDCODE

- Concept mapping: dùng `config/concepts.yaml`, KHÔNG hardcode trong Python
- Database URL: dùng config, KHÔNG hardcode path
- Model params: cho phép truyền qua parameter, KHÔNG fix cứng

## Quy tắc số 6: GIỮ TƯƠNG THÍCH

Khi sửa code:
- KHÔNG thay đổi function signature mà không cập nhật tất cả caller
- KHÔNG đổi tên cột data mà không cập nhật `concepts.yaml` và `evidence.py`
- KHÔNG xóa endpoint API mà không thông báo M1

# AI Assistant Rules — Dự án DATN Gold Prediction + XAI

## ⚠️ QUY TẮC BẮT BUỘC

### TRƯỚC khi viết code:
1. **ĐỌC `CONCEPT.md`** tại root — hiểu kiến trúc, biết ai đã làm gì
2. **ĐỌC `config/concepts.yaml`** — nếu liên quan đến features/concepts

### SAU khi viết code:
1. **CẬP NHẬT `CONCEPT.md`** — thêm file mới, cập nhật changelog
2. **CẬP NHẬT `config/concepts.yaml`** — nếu thêm/sửa features

### Quy ước:
- Feature names: `snake_case`, tiếng Anh
- Data: CSV, cột `timestamp` (hourly), target = `target_return`
- TimeSeriesSplit only — **KHÔNG random k-fold**
- Concept mapping: từ YAML, **KHÔNG hardcode**
- DB: SQLAlchemy ORM (`db/models.py`)
- API: FastAPI (`api/`)

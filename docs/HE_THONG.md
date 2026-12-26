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
| `docs/` | Tài liệu; quyển đồ án, hình và slide ở `docs/bao_cao/` |

`data-pipeline` trước đây là `module-1`, `ocl-xai` là `module-3`. `module-2` đã bỏ, phần XAI của nó nay nằm trong `ocl-xai`; bản cũ ở git tag `archive/module-2`.

## 2. Luồng chạy mỗi ngày

1. `data-pipeline` tải phiên mới, kiểm tra chất lượng, tính 21 feature rồi thay bảng `features_daily`.
2. `ocl-xai` đọc bảng đó, học phiên vừa có kết quả, dự báo phiên kế tiếp và giải thích.
3. Dự báo được lưu vào bảng `forecast_history`. Kết quả thật tự điền khi phiên kế tiếp có giá.
4. Web hiển thị nến, dự báo, lịch sử và giải thích; Agent trả lời câu hỏi.

## 3. Cài đặt và chạy

Xem [GUIDELINE.md](GUIDELINE.md).

## 4. Giới hạn

- Dữ liệu theo ngày, không phải thời gian thực.
- Dự báo giá vàng theo ngày rất khó: không mô hình nào hơn rõ rệt cách dự báo ngây thơ (số liệu ở [OCL_XAI.md](OCL_XAI.md)). Kết quả không phải lời khuyên đầu tư.
- API chưa có xác thực, chỉ nghe trên `127.0.0.1`. Chưa chạy thử trên Linux.

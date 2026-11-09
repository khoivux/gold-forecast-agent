# Module 3 — Online + Continual Learning

Phần Member 3 của đề tài: so sánh **học online** với **mô hình offline** trên lợi suất log của giá vàng theo ngày.

```
module-3/
├── final/          code cuối cùng
│   ├── config/         data.yaml (14 chuỗi dữ liệu, độ trễ công bố), concepts.yaml (21 feature → 10 concept)
│   ├── data_pipeline/  tải dữ liệu thô, căn lịch phiên vàng, cập nhật hằng ngày, chốt snapshot
│   ├── features/       build_features.py — 21 feature + target_return
│   ├── tests/          chống rò rỉ, canh giữ bộ feature đã chốt
│   └── data/           feature_shortlist.md (ghi chép đầy đủ), snapshot_2026-11-06/ (dữ liệu chốt cho luận văn)
└── experiments/    code cũ (vòng 1–38) — lưu để tham khảo, xem experiments/README.md và experiments/EXPERIMENTS.md
```

## final/ — chạy từ thư mục `module-3/`

```bash
pip install pandas numpy pyyaml xlrd openpyxl pytest
python -m final.data_pipeline.update_daily     # tải phần mới + dựng gold_daily.csv và features_daily.csv
python -m pytest final/tests -q                 # test chống rò rỉ và canh giữ
```

- **Dữ liệu cho luận văn:** `final/data/snapshot_2026-11-06/` — chốt đến phiên 06/11/2026, đọc qua
  `final.data_pipeline.snapshot.load_snapshot()` (có kiểm tra SHA-256). Không tải thêm vào snapshot.
- **Dữ liệu "sống":** `final/data/processed/` — cập nhật mỗi sáng 07:00 (Task Scheduler gọi
  `final/data_pipeline/run_daily_update.bat`), dùng cho dự báo thực tế, không vào git.
- **Bộ 21 feature đã chốt 09/11/2026** (quy tắc L10): danh sách ở `final/config/concepts.yaml`, công thức ở
  `final/features/build_features.py`, lý do và giới hạn dữ liệu ở `final/data/feature_shortlist.md`.

## experiments/ — code cũ

Toàn bộ code của các vòng thí nghiệm 1–38 (CapyMOA, B0/B1/B2, STATIC, M1a/M1b/M2/M3, kết quả, hình). Cấu trúc bên
trong giữ nguyên nên vẫn chạy được: `cd module-3/experiments` rồi chạy theo `experiments/README.md` (cần JDK 11+ cho
CapyMOA).

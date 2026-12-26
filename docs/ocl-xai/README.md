# Module 3 (`ocl-xai/`) — Online + Continual Learning

Phần Member 3 của đề tài: so sánh **học online** với **mô hình offline** trên lợi suất log của giá vàng theo ngày.

```
ocl-xai/
├── final/          code cuối cùng
│   ├── config/         data.yaml (ngày đầu, snapshot, database M1), concepts.yaml (21 feature → 10 concept),
│   │                   experiment.yaml, detectors.yaml + tuned.yaml (sinh tự động)
│   ├── features/       schema.py — danh sách 21 feature + nhãn (dữ liệu và công thức do data-pipeline làm)
│   ├── experiment/     thử nghiệm 4 pipeline × 4 model;
│   │                   forecast.py: dự báo hằng ngày SGD + P3 → JSON cho M1 (bàn giao)
│   ├── results/        ngưỡng drift (giả lập), kết quả tune 2003–2008, kết quả chạy, hình (figures/)
│   ├── tests/          chống rò rỉ, canh giữ bộ feature đã chốt, kiểm tra trước khi chạy thử nghiệm
│   └── data/           snapshot_2026-11-06/ (dữ liệu chốt cho luận văn),
│                       processed/ (đầu ra dự báo hằng ngày, không vào git)
└── experiments/    code cũ (vòng 1–38) — lưu để tham khảo, xem docs/luu_tru/experiments/
```

## final/ — chạy từ thư mục `ocl-xai/`

```bash
pip install pandas numpy pyyaml pytest scikit-learn==1.9.1 capymoa==0.15.1   # CapyMOA cần JDK 11+
python -m pytest final/tests -q -p no:faulthandler   # chống rò rỉ, canh giữ, kiểm tra trước khi chạy, dự báo, hình
```

- **Thử nghiệm** (thứ tự chạy):
  `calibrate_detectors` → `tune` → test → `run --design A` (rồi B),
  đều chạy bằng `python -m final.experiment.<tên>`.

- **P3 không replay** (P3-NR, `p3_k0`; bổ sung sau khi đã có kết quả): chạy chung
  lượt với P1, P2, P3 trong `run`, nằm ở cột `p3_k0` của `predictions.csv`.

- **Kiểm tra tái lập:** `python -m final.experiment.reproduce` chạy lại mọi lượt, bảng, hình và `min_storage` rồi so
  từng byte với `final/results/` (không ghi đè; `--only runs|tables|storage|figures`).

- **Bảng tổng hợp** 4 thước đo × 4 model × 4 pipeline (P1, P2, P3, P3-NR) × 2 thiết kế (A, B), kèm dự báo 0
  và trung bình lịch sử: `python -m final.experiment.tables` → `final/results/metrics_all_pipelines.md`.

- **Dataset thử nghiệm phụ** (so MAE, DA, MSE, RMSE trên bộ feature khác; dự báo hằng ngày, web, XAI vẫn dùng
  snapshot): `python -m final.experiment.datasets add <file.csv> --name <tên> [--features ...]` rồi
  `run --data <tên> --design A`, `tables --data <tên> --designs A` (tuỳ chọn `tune --data <tên>`,
  `reproduce --data <tên>`). Dữ liệu ở `final/data/datasets/<tên>/`, kết quả ở `final/results/data_<tên>/`; CSV cần
  cột ngày, các feature, và `target_return` + `vol_20` hoặc `gold_price` để tự tính. Xem `experiment/datasets.py`.

- **Hình cho chương kết quả** (vẽ lại từ file kết quả đã có, không chạy lại thí nghiệm):
  `python -m final.experiment.figures` → hình 6 (thiết kế A so với trung bình lịch sử);
  `python -m final.experiment.drift_figure` → hình 8 (mốc drift P3 tự phát hiện); hình 7 do
  `final/results/cost/fig7_pipeline_cost.py` vẽ. `--bare` bỏ tiêu đề và ghi chú để chèn vào luận văn.

- **Dự báo + giải thích cho web** (XAI + concept chuyển từ module-2 vào `final/xai/`, LLM Claude):
  `python -m final.experiment.forecast_xai` rồi `python -m final.experiment.api` (cổng 8001). Xem
  [`XAI_INTEGRATION.md`](XAI_INTEGRATION.md).

- **Dự báo hằng ngày cho demo** (SGD + P3, bàn giao cho M1):
  `python -m final.experiment.forecast` → `final/data/processed/forecast_latest.json` (+ `forecast_log.csv`);
  `--snapshot` để thử trên snapshot. Model được lưu (`forecast_state.pkl.gz`): mỗi lần chạy nạp lại, học các
  phiên mới rồi dự báo; `--rebuild` để học lại từ 2003. Cần `.venv` (CapyMOA + Java); chạy hằng ngày bằng
  `run_project.py` ở thư mục gốc (data-pipeline cập nhật dữ liệu trước). Các trường JSON và đề xuất endpoint cho M1: mục M3 trong [`CONCEPT_module2.md`](../luu_tru/experiments/CONCEPT_module2.md).

- **Dữ liệu cho luận văn:** `final/data/snapshot_2026-11-06/` — chốt đến phiên 06/11/2026, đọc qua
  `final.snapshot.load_snapshot()` (có kiểm tra SHA-256). Không tải thêm vào snapshot.
- **Dữ liệu "sống":** bảng `features_daily` trong database của data-pipeline
  (`data-pipeline/data/raw/market_quotes_raw.sqlite`; đổi bằng `data.live_db` trong `data.yaml` hoặc biến `M1_DB_PATH`).
  M3 chỉ đọc. ocl-xai không tải hay tính feature; lịch hằng ngày do data-pipeline giữ (`scripts/daily.py`). Kết quả dự báo ghi vào
  `final/data/processed/`, không vào git.
- **Bộ 21 feature đã chốt 09/11/2026** (quy tắc L10): danh sách ở `final/config/concepts.yaml`, công thức ở
  `data-pipeline/features/formulas.py` (ocl-xai chỉ giữ danh sách và nhãn ở `final/features/schema.py`), lý do và giới hạn dữ liệu ở [`feature_shortlist.md`](feature_shortlist.md).

## experiments/ — code cũ

Toàn bộ code của các vòng thí nghiệm 1–38 (CapyMOA, B0/B1/B2, STATIC, M1a/M1b/M2/M3, kết quả, hình). Cấu trúc bên
trong giữ nguyên nên vẫn chạy được: `cd ocl-xai/experiments` rồi chạy theo [`docs/luu_tru/experiments/README.md`](../luu_tru/experiments/README.md) (cần JDK 11+ cho
CapyMOA).

## Đọc từ PostgreSQL

Nếu data-pipeline dùng `DATABASE_URL`, ocl-xai đọc `features_daily` và `raw_market_quotes` từ PostgreSQL (chỉ đọc, xem `final/m1_db.py`); cần `pip install "psycopg[binary]"`. `M1_DB_PATH` vẫn ép đọc một file SQLite cụ thể.

# Module 3 — Online + Continual Learning

Phần Member 3 của đề tài: so sánh **học online** với **mô hình offline** trên lợi suất log của giá vàng theo ngày.

```
module-3/
├── final/          code cuối cùng; experiment_protocol.md (yêu cầu, chốt trước), experiment_log.md (nhật ký + kết quả)
│   ├── config/         data.yaml (14 chuỗi), concepts.yaml (21 feature → 10 concept), experiment.yaml,
│   │                   detectors.yaml + tuned.yaml (sinh tự động)
│   ├── data_pipeline/  tải dữ liệu thô, căn lịch phiên vàng, cập nhật hằng ngày, chốt snapshot
│   ├── features/       build_features.py — 21 feature + target_return
│   ├── experiment/     thử nghiệm 3 pipeline × 4 model (xem experiment_protocol.md mục 8);
│   │                   forecast.py: dự báo hằng ngày SGD + P3 → JSON cho M1 (bàn giao)
│   ├── results/        ngưỡng drift (giả lập), kết quả tune 2003–2008, kết quả chạy, hình (figures/)
│   ├── tests/          chống rò rỉ, canh giữ bộ feature đã chốt, kiểm tra trước khi chạy thử nghiệm
│   └── data/           feature_shortlist.md (ghi chép đầy đủ), snapshot_2026-11-06/ (dữ liệu chốt cho luận văn)
└── experiments/    code cũ (vòng 1–38) — lưu để tham khảo, xem experiments/README.md và experiments/EXPERIMENTS.md
```

## final/ — chạy từ thư mục `module-3/`

- **Lý thuyết nền tảng:** `final/THEORY.md` — bài toán, dữ liệu, 4 model, học online và trí nhớ mờ dần, concept
  drift, bộ phát hiện drift, continual learning, thước đo, kiểm định, thiết kế thí nghiệm, thuật ngữ, tài liệu.

```bash
pip install pandas numpy pyyaml xlrd openpyxl pytest scikit-learn==1.9.1 capymoa==0.15.1   # CapyMOA cần JDK 11+
python -m final.data_pipeline.update_daily     # chỉ cần khi dựng lại dữ liệu của M3 (chốt snapshot, test_features)
python -m pytest final/tests -q -p no:faulthandler   # chống rò rỉ, canh giữ, kiểm tra trước khi chạy, dự báo, hình
```

- **Thử nghiệm** (protocol: `final/experiment_protocol.md`; thứ tự chạy ở mục 8):
  `calibrate_detectors` → `tune` → test → `run --design A --retrain` (rồi B, S2012/2016/2020, thêm seed) → `evaluate`,
  đều chạy bằng `python -m final.experiment.<tên>`.

- **Đối chiếu các biến thể của P3** (bổ sung sau kết quả, không thuộc protocol; nhật ký mục 9–10): P3-D8 (biết
  trước 8 chế độ D8) và P3 không replay:
  `python -m final.experiment.variants --variant <p3_d8 | p3_k0> --design A --seeds 1 2 3 4 5`, rồi `--summary`.

- **Bảng tổng hợp** 4 thước đo × 4 model × 5 pipeline (P1, P2, P3 và hai biến thể) × 5 thiết kế, kèm dự báo 0
  và trung bình lịch sử: `python -m final.experiment.tables` → `final/results/metrics_all_pipelines.md`.

- **Hình cho chương kết quả** (vẽ lại từ file kết quả đã có, không chạy lại thí nghiệm):
  `python -m final.experiment.figures` → 5 PNG trong `final/results/figures/` (chênh sai số cộng dồn, mốc drift và
  độ biến động, trọng số SGD theo concept, MAE so với trung bình lịch sử, ma trận quên); `--bare` bỏ tiêu đề và ghi
  chú để chèn vào luận văn.

- **Dự báo + giải thích cho web** (XAI + concept chuyển từ module-2 vào `final/xai/`, LLM Claude):
  `python -m final.experiment.forecast_xai` rồi `python -m final.experiment.api` (cổng 8001). Xem
  `final/XAI_INTEGRATION.md`.

- **Dự báo hằng ngày cho demo** (SGD + P3, bàn giao cho M1; không thuộc protocol, nhật ký mục 13):
  `python -m final.experiment.forecast` → `final/data/processed/forecast_latest.json` (+ `forecast_log.csv`);
  `--snapshot` để thử trên snapshot. Model được lưu (`forecast_state.pkl.gz`): mỗi lần chạy nạp lại, học các
  phiên mới rồi dự báo; `--rebuild` để học lại từ 2003. Cần `.venv` (CapyMOA + Java); `run_daily_update.bat` chạy
  bước này và `forecast_xai`. Các trường JSON và đề xuất endpoint cho M1: mục M3 trong `experiments/docs/CONCEPT_module2.md`.

- **Dữ liệu cho luận văn:** `final/data/snapshot_2026-11-06/` — chốt đến phiên 06/11/2026, đọc qua
  `final.data_pipeline.snapshot.load_snapshot()` (có kiểm tra SHA-256). Không tải thêm vào snapshot.
- **Dữ liệu "sống":** bảng `features_daily` trong database của module-1
  (`module-1/data/raw/market_quotes_raw.sqlite`; đổi bằng `data.live_db` trong `data.yaml` hoặc biến `M1_DB_PATH`).
  M3 chỉ đọc. M1 cập nhật lúc 00:30 New York, thứ Ba–thứ Bảy, nên hẹn Task Scheduler gọi
  `final/data_pipeline/run_daily_update.bat` sau mốc đó (từ 13:00 giờ Việt Nam). Kết quả dự báo ghi vào
  `final/data/processed/`, không vào git.
- **Bộ 21 feature đã chốt 09/11/2026** (quy tắc L10): danh sách ở `final/config/concepts.yaml`, công thức ở
  `final/features/build_features.py`, lý do và giới hạn dữ liệu ở `final/data/feature_shortlist.md`.

## experiments/ — code cũ

Toàn bộ code của các vòng thí nghiệm 1–38 (CapyMOA, B0/B1/B2, STATIC, M1a/M1b/M2/M3, kết quả, hình). Cấu trúc bên
trong giữ nguyên nên vẫn chạy được: `cd module-3/experiments` rồi chạy theo `experiments/README.md` (cần JDK 11+ cho
CapyMOA).

## Đọc từ PostgreSQL

Nếu module-1 dùng `DATABASE_URL`, module-3 đọc `features_daily` và `raw_market_quotes` từ PostgreSQL (chỉ đọc, xem `final/m1_db.py`); cần `pip install "psycopg[binary]"`. `M1_DB_PATH` vẫn ép đọc một file SQLite cụ thể.

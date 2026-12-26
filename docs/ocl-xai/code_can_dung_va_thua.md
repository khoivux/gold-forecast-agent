# Code phần mô hình: cái nào báo cáo đang dùng, cái nào thừa

Đối chiếu `docs/luu_tru/QUYEN DO AN (1).docx` (bản 07/12/2026) với code trên nhánh `feat/module-3` ngày 08/12/2026.
**Cập nhật 08/12/2026: đã làm bước 1–2 và bỏ toàn bộ kiểm định thống kê** (mục 3.1). Các mục còn lại ở 3.2 chưa
làm.

**Phạm vi.** Chỉ xét **phần mô hình**: học online, học liên tục (P1, P2, P3, replay, bộ phát hiện drift), thực
nghiệm và kết quả, tức là `ocl-xai/final/experiment/` cùng cấu hình và kết quả của nó. Hai phần dưới đây do thành
viên khác phụ trách, nên chỉ ghi chỗ phần mô hình phụ thuộc vào, không phân loại thừa/thiếu:

| Phần | Người làm (theo git) | File |
|---|---|---|
| XAI và giải thích | Xuân (Xuanuio) | `ocl-xai/final/xai/`; `experiment/forecast_xai.py`, `experiment/api.py`; `tests/test_xai.py` |
| Dữ liệu, feature, Agent, web | Khôi (khoivux) và module‑1 | toàn bộ `data-pipeline/`; ở module‑3: `m1_db.py`, `snapshot.py`, `data_config.py`, `features/schema.py`, `config/data.yaml`, `tests/test_features.py`, `tests/test_live_data.py` |

**Cách xác định.** Lần ngược từ mọi số liệu và hình sinh từ code trong báo cáo, rồi theo từng lệnh `import` trong
`final/experiment/` để biết file nào bỏ được mà không làm hỏng file khác.

- Bảng 3‑2 (siêu tham số), Bảng 3‑4 (kết quả 4 mô hình), Bảng 3‑5 (thời gian và bộ nhớ).
- Hình 3‑2, 3‑3, 3‑4: lần lượt là `fig6`, `fig7`, `fig8` trong `results/figures/`.
- Các thuật toán chương 2 mô tả.

Mỗi phần được xếp vào một trong bốn nhóm:

- **Dùng trực tiếp:** sinh ra số hoặc hình có trong báo cáo.
- **Dùng gián tiếp:** không hiện trong báo cáo, nhưng bỏ đi thì số trong bảng đổi, hoặc script sinh bảng bị lỗi
  `import`.
- **Hệ thống chạy thật:** dự báo hằng ngày; mục "Xây dựng ứng dụng demo" (đang trống) sẽ cần.
- **Thừa với báo cáo:** bỏ đi không đổi số hay hình nào trong báo cáo.

---

## 1. Báo cáo dùng gì, lấy từ đâu

| Trong báo cáo | File kết quả | Code sinh ra |
|---|---|---|
| Bảng 3‑2: siêu tham số | `config/experiment.yaml`, `config/tuned.yaml`, `config/detectors.yaml` | `tune.py`, `calibrate_detectors.py` |
| Bảng 3‑4: 4 mô hình × P1, P2, P3, P3‑NR + B1, B2 (thiết kế A, seed 1) | `results/A/<model>/seed1/predictions.csv` (cột `p1`, `p2`, `p3`, `p3_k0`) → `results/metrics_all_pipelines.{csv,md}` | `run.py` → `runner.py` + `continual.py` + `models.py` + `data.py`; `tables.py`; `metrics.point_metrics` |
| Hình 3‑2 (`fig6`): so với trung bình lịch sử | `results/figures/fig6_A_vs_hist_mean.png` | `figures.figure_hist_mean_A`, đọc `metrics_all_pipelines.csv` |
| Bảng 3‑5 và Hình 3‑3 (`fig7`): thời gian cập nhật, dữ liệu phải lưu | `results/cost/A/summary.csv`, `retrain.csv`, `min_storage.csv` | `cost.py`, `min_storage.py` (cả hai đo trên **thiết kế A** từ 08/12/2026), `results/cost/fig7_pipeline_cost.py` |
| Hình 3‑4 (`fig8`): mốc drift | `results/A/sgd/seed1/drift_events.csv` | `drift_figure.py` |

Đã kiểm tra: mọi số trong Bảng 3‑4 trùng `metrics_all_pipelines.csv` (thiết kế A, seed 1). Bảng 3‑5 trong quyển
**vẫn là số thiết kế B cũ**, cần thay bằng số A ở mục 5.

---

## 2. Code phần mô hình cần giữ

### 2.1. Dùng trực tiếp

Mọi file dưới đây nằm trong `ocl-xai/final/`.

- **Cấu hình:** `config/experiment.yaml` (thiết kế A), `config/tuned.yaml`, `config/detectors.yaml`.
- **Lõi (`experiment/`):** `config.py` (cả `MODELS`, `SEED`, `DESIGNS`), `data.py`, `models.py`, `continual.py`,
  `runner.py` (`Pipelines`, `run`, `pretrain`, `Setup`), `run.py`.
- **Kiểm tra tái lập:** `reproduce.py` chạy lại mọi lượt, bảng, hình, `min_storage` và so từng byte với `results/`.
- **Chọn tham số:** `tune.py`, `calibrate_detectors.py`.
- **P3‑NR (P3 không replay):** pipeline thứ tư `p3_k0` trong `runner.Pipelines`, chạy chung lượt với P1, P2, P3:
  giống hệt P3 (bộ phát hiện drift, tăng cường sau drift) nhưng k = 0, không ôn mẫu cũ. Model, bộ phát hiện và RNG
  riêng nên P3 không đổi. Kết quả ở cột `p3_k0` của `predictions.csv` và `drift_events_p3_k0.csv`. Trong
  `min_storage.py` pipeline này mang tên `P3-k0`.
- **Bảng và thước đo:** `metrics.py` (`point_metrics`, `direction_hits`), `tables.py` (bảng thiết kế A, `benchmarks`).
- **Hình:** `figures.py` (`figure_hist_mean_A` và các hàm trợ giúp vẽ mà `drift_figure.py` cũng dùng), `drift_figure.py`.
- **Chi phí:** `cost.py` (`online`, `retrain`, `summarize`), `min_storage.py`, `results/cost/fig7_pipeline_cost.py`.

### 2.2. Dùng gián tiếp: không hiện trong báo cáo nhưng không bỏ được

| Phần | Vì sao phải giữ |
|---|---|
| Phiên đề thi D5 (`exam_mask` trong `data.py`, `exams: true` của thiết kế A) | Cứ 10 phiên test có 1 phiên chỉ chấm, không ai học. Bỏ đi thì P2, P3 học thêm các phiên đó và **mọi số trong Bảng 3‑4 và 3‑5 đổi**. |
| `report.py` | Tên hiển thị (`MODEL`, `NAMES`, `POST_HOC`) và định dạng số (`number`, `signed`, `count`); `tables.py`, `figures.py`, `drift_figure.py` import. |
| `run.run_dir`, `run.drift_file` | `tables.py`, `figures.py`, `reproduce.py` import. |
| `results/tuning/`, `results/calibration/` | Bằng chứng cho cách chọn các giá trị trong Bảng 3‑2. |
| `results/A/<model>/seed1/predictions.csv` | `cost.check_same` so với nó để chắc vòng đo thời gian đúng là pipeline thật. |

### 2.3. Hệ thống chạy thật

| Phần | Vì sao giữ |
|---|---|
| `experiment/forecast.py` | Dự báo hằng ngày bằng SGD + P3 trên thiết kế B. `forecast_xai.py` và `api.py` (phần XAI) import `MODEL`, `PIPELINE`, `RECENT`, `forecast_live`, `payload`, `run_forecast`, `log_record`, `update_log`, `_json_safe`. **Đổi tên hay chữ ký các hàm này phải báo Xuân.** |
| Thiết kế B (`designs.B` trong `experiment.yaml`) | `forecast.py` chạy thiết kế này. |
| CSV kết quả của B (`results/B/<model>/seed*/`, trong git) | `tests/test_forecast.py` đối chiếu `sgd/seed1`; `tables.py` đọc để sinh các dòng B của `metrics_all_pipelines.csv`; `reproduce.py` chạy lại để kiểm. |
| `tests/test_experiment.py`, `tests/test_forecast.py`, `tests/test_figures.py` | Test phần mô hình. |

### 2.4. Chỗ phần mô hình phụ thuộc vào phần của thành viên khác

Không sửa các file này; nếu cần đổi thì báo người phụ trách.

| Phần mô hình | Dùng gì của người khác |
|---|---|
| `data.py` | `m1_db` (đọc `features_daily` của module‑1), `snapshot.load_snapshot`, `data_config.load_config`, `features.schema.feature_names`, `TARGET`; danh sách và thứ tự feature ở `config/concepts.yaml` |
| `min_storage.py` | `compute` trong `data-pipeline/features/formulas.py` (công thức 21 feature) |

---

## 3. Code phần mô hình thừa đối với báo cáo

### 3.1. Đã dọn (08/12/2026)

| Phần | Đã làm |
|---|---|
| Kiểm định thống kê (Diebold–Mariano, Newey–West, McNemar, Pesaran–Timmermann, Holm) | Bỏ khỏi `metrics.py`, `evaluate.py`, `report.py`, `variants.py`, test. Bảng so sánh theo cặp chỉ còn chênh lệch bốn thước đo; các file kết quả chỉ mất cột kiểm định. |
| Đối chiếu offline theo lô (`offline_batch.py`, `offline_refit.py`, test, `results/offline_*`) và OFF‑R trong `cost.py` | Đã xoá. `cost.py` chạy lại trên A vẫn trùng kết quả đã lưu; số Bảng 3‑5 giữ bản đo cũ. |
| Thiết kế B: model đã lưu (khoảng 180 MB, ngoài git), `results/cost/B/`, `fig7_pipeline_cost_B.png` | Đã xoá. CSV kết quả của B giữ lại (mục 2.3). |
| `drift_detector_proposal.md`, `drift_metrics.md` | Chuyển sang `docs/`. |
| Seed 2–5 của thiết kế A (`results/A/*/seed2..5`, `results/variants/A/p3_k0/*/seed2..5`), dòng `seeds:` trong `experiment.yaml`, `evaluate.seeds_table`, bảng trung bình 5 seed của `tables.py` | Đã xoá. Mọi bảng dùng seed 1. |
| Biến thể P3‑D8 (`RegimeDrift`, `regime_drift`, `p3_d8`, `results/variants/*/p3_d8`) | Đã xoá. Bảng tổng hợp còn 4 pipeline, xếp hạng gộp còn 16 tổ hợp (thứ tự không đổi). |
| Ma trận quên D5 (ảnh chụp model, `_forgetting_matrix`, `forgetting_summary`, `forgetting_*.csv`, `models/regime*`, `fig5`) | Đã xoá. Phiên đề thi D5 vẫn giữ (mục 2.2). |
| Thiết kế S2012, S2016, S2020 (`experiment.yaml`, `results/S20xx`, `results/variants/S20xx`, khoảng 515 MB) | Đã xoá. `tables.py`, `report.py`, `fig4` còn A và B; xếp hạng gộp lấy trung bình qua 2 thiết kế. |
| `variants.py`, `results/variants/`, `metrics.compare_pairs` | Đã xoá: P3‑NR thành pipeline thứ tư trong `runner.py` (nhật ký mục 26). Dự báo và mốc drift của P3‑NR trùng từng byte bản `variants` cũ. |
| Mốc sự kiện D9 (`drift_events`, `event_hit_window`; `metrics.drift_hits`, `event_damage`; `drift_hits.csv`) | Đã xoá. Số "trễ 36 và 33 phiên, bỏ sót 2013" trong quyển kiểm lại bằng tay được (xem `doi_chieu`, mục Phát hiện drift). |
| Phiên roll GC=F (`roll` trong yaml, `data.roll_mask`, cột `roll`, `metrics_no_roll.csv`) | Đã xoá; cột `roll` được cắt khỏi `predictions.csv` đã lưu. |
| Train lại offline mỗi 63 phiên (`runner.run_offline_retrain`, `run.py --retrain`, `offline_retrain_every`, `p1_retrain.csv`) | Đã xoá. P1‑R của Bảng 3‑5 do `cost.retrain` đo, không đổi. |
| `evaluate.py`, `results/<thiết kế>/summary/`, `report.main`, `summary_tables.md` | Đã xoá; `report.py` chỉ còn `MODEL`, `number`. |
| Hình 1–4 (`figures.py`) và test của chúng | Đã xoá; `figures.py` còn hình 6 và các hàm định dạng mà `drift_figure.py` dùng. |
| 8 chế độ D8 (`regimes` trong `experiment.yaml`, `data.regime_ids`, cột `regime` của `predictions.csv`, `by_regime.csv`, nền `fig1`) | Đã xoá; cột `regime` được cắt khỏi các `predictions.csv` đã lưu, các cột khác giữ nguyên. |

Sau đợt dọn thứ nhất (kiểm định, offline theo lô), `metrics_all_pipelines.{csv,md}`, `results/cost/A/summary.csv`,
`min_storage*`, `fig6`, `fig7`, `fig8` giống hệt từng byte bản trước. Sau đợt thứ hai (seed 2–5, D8), runner chạy
lại SGD trên A ra `predictions.csv` trùng từng byte; `metrics_all_pipelines.csv` chỉ mất dòng P3‑D8 và dòng trung bình
5 seed; `fig2`, `fig6`, `fig7`, `fig8` không đổi.

### 3.2. Chưa dọn

Cột cuối cho biết phải sửa gì trước khi bỏ. "Chỉ xoá file" nghĩa là không file code nào đọc tới. Lần rà trước ghi
nhầm một số mục là "bỏ được ngay"; bảng dưới đã sửa theo các lệnh `import` thật.

| Phần | Vì sao thừa | Phải sửa gì trước khi bỏ |
|---|---|---|
| `tables.py`: bảng thiết kế B, xếp hạng gộp, `metrics_all_pipelines_ranking.csv` | Báo cáo chỉ lấy bảng thiết kế A. | Chờ quyết định về thiết kế B; `figures.py` chỉ còn import `BEST`. |
| **`ocl-xai/experiments/`** (74 MB: vòng thử 1–38, `feature_trials/`, `p3_trials/`) | Thí nghiệm cũ; `final/` không import gì từ đây. | Chỉ xoá file, nhưng thư mục có `config/concepts_module2.yaml` và `docs/CONCEPT_module2.md` do Khôi chuyển từ module‑2 sang (phần XAI cũ): hỏi nhóm trước. Cách an toàn là gắn git tag lưu trữ như `archive/module-2`. |

---

## 4. Lưu ý khi dọn

1. **"Thừa với báo cáo" không có nghĩa là nên xoá ngay.** Seed 2–5, ma trận quên và S2012/S2016/S2020 đã xoá
   (08/12/2026) nhưng CSV kết quả vẫn còn trong commit `88b9078` nếu cần lấy lại.
2. **Diebold–Mariano** vẫn có trong danh mục từ viết tắt và tài liệu tham khảo [60] của quyển. Code đã bỏ kiểm định,
   nên cần xoá hai chỗ đó trong file docx.
3. **Còn lại, chờ nhóm quyết định:** thiết kế B hay A_noexam cho dự báo hằng ngày; `ocl-xai/experiments/`.

   Sau mỗi bước chạy lại `pytest` của module‑3 và `tables.py`, rồi so các dòng seed 1 của
   `metrics_all_pipelines.csv` với bản cũ (phải giống hệt).
4. Sau khi bỏ seed 2–5 và ảnh chụp model, `results/` còn 674 MB (trước 4,4 GB); `results/A/arf` 40 MB,
   `results/A/sgbr` 101 MB. Model đã lưu bị `.gitignore` loại khỏi git, chỉ chiếm chỗ trên máy.

---

## 5. Bảng 3‑5 đo lại trên thiết kế A (08/12/2026)

Chạy `cost.py` và `min_storage.py` (mặc định thiết kế A), dự báo của vòng đo trùng hệt kết quả đã lưu ở cả 4 model.

| Tiêu chí | P1 | P2 | P3 | P3‑NR | Trong quyển hiện tại (B) |
|---|---|---|---|---|---|
| Cập nhật SGD (ms) | 3,00 | 0,22 | 0,84 | 0,31 | 3,00 / 0,23 / 0,83 / 0,31 |
| Cập nhật PA (ms) | 2,20 | 0,22 | 0,85 | 0,32 | 2,30 / 0,22 / 0,83 / 0,31 |
| Cập nhật ARF (ms) | 626 | 0,16 | 0,60 | 0,26 | 675 / 0,15 / 0,57 / 0,26 |
| Cập nhật SGBR (ms) | 2.908 | 0,58 | 1,74 | 0,70 | 3.312 / 0,57 / 1,73 / 0,70 |
| Dữ liệu phải lưu (kB) | 719 | 2,2 | 505 | 77 | 719 / 2,2 / 518 / 84 |

Hai câu nhận xét dưới bảng trong quyển vẫn đúng với số A:

- "tiết kiệm hơn P1 khoảng 326 lần": 719 / 2,2 ≈ 327 theo số làm tròn, 323 theo số byte.
- "P3‑NR chỉ hơn P2 khoảng 1,5 lần": theo số A là 1,2–1,7 lần tuỳ model.

**Cấu hình máy:** Bảng 3‑1 ghi Intel Core i5‑12500H, RAM 16 GB, nhưng mọi số thời gian (cả A và B) đo trên Intel
Core i9‑14900, RAM 64 GB. Cần sửa Bảng 3‑1, hoặc chạy lại `cost.py` trên máy i5 rồi thay số.

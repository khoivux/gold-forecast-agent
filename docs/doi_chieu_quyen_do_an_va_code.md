# Đối chiếu quyển đồ án với code

Nguồn đối chiếu: `docs/QUYEN DO AN (1).docx` (bản ngày 07/12/2026) và code trên nhánh `feat/module-3` cùng ngày.
Đường dẫn trong file này tính từ thư mục gốc repo; số sau dấu `:` là số dòng bắt đầu của hàm hoặc lớp.

File gồm ba phần:

1. **Mỗi file code làm gì**, theo module.
2. **Từng mục trong quyển đồ án được thực hiện ở đâu trong code.**
3. **Những chỗ quyển đồ án và code chưa khớp**, cần sửa ở báo cáo hoặc ở code.

---

## Phần 1. Mỗi file code làm gì

### 1.1. Chạy cả hệ thống (thư mục gốc)

| File | Làm gì |
|---|---|
| `run_project.py` | Một lệnh chạy trọn vòng: module-1 cập nhật dữ liệu → module-3 học và dự báo → lưu lịch sử dự báo → bật web (cổng 8000) và API mô hình (cổng 8001). Tuỳ chọn `--skip-data`, `--serve-only`, `--no-serve`, `--rebuild`, `--no-llm`. |
| `scripts/daily.py` | Chạy hằng ngày theo `schedule.json` (Task Scheduler của Windows hoặc lịch Python): bật PostgreSQL nếu cần, gọi `run_project.py`, ghi log `module-1/logs/daily_<ngày>.log`. |
| `scripts/daily_task.ps1` | Script PowerShell mà tác vụ Windows gọi mỗi ngày. |

### 1.2. Module 1: dữ liệu, Feature Store, Agent, web

**Thu thập và lưu dữ liệu (`module-1/data_agent/`)**

| File | Làm gì |
|---|---|
| `config.py` | Cấu hình tập trung: danh sách nguồn, mã chuỗi, độ trễ công bố của từng chuỗi (`PANEL_SOURCES`), hạn tối đa một nguồn được cũ (`SOURCE_MAX_STALE_DAYS`), miền giá trị hợp lệ, `DATABASE_URL`, URL của module-3, mô hình LLM của Agent. |
| `collector.py` | Tải dữ liệu từ nguồn miễn phí: yfinance (vàng GC=F, bạc, DXY, dầu, S&P 500), FRED (dự phòng U.S. Treasury), NY Fed (EFFR), SPDR (số tấn vàng GLD), CFTC (vị thế đầu cơ), GPR (rủi ro địa chính trị), ALFRED (CPI theo bản công bố), lịch sự kiện CPI/NFP/FOMC. Có thử lại khi lỗi; lỗi một nguồn không chặn nguồn khác. |
| `cleaner.py` | Căn mọi chuỗi theo lịch phiên vàng, không để dữ liệu tương lai lọt vào: lùi mỗi chuỗi theo độ trễ công bố rồi chỉ điền tiến (`lag_ffill`), GPR lấy max cuối tuần (`lag_max`), không điền lùi. |
| `quality.py` | Quality Gate trước khi ghi Feature Store: đủ dữ liệu, giá trị trong miền hợp lệ, nguồn không quá cũ (7 ngày; GPR 14; CFTC 16), đối chiếu lợi suất GC=F với ETF GLD. |
| `storage.py` | Tầng lưu trữ PostgreSQL (khi có `DATABASE_URL`) hoặc SQLite, cùng tên bảng; ghi đè theo khoá chính; thay cả bảng `features_daily` trong một giao dịch. |
| `scheduler.py` | Lịch nạp 00:30 giờ New York, thứ Ba đến thứ Bảy; `--once` chạy một lần. |
| `candles.py` | Dữ liệu nến OHLC giá vàng cho trang web, đọc từ database. |
| `forecast_history.py` | Lưu mỗi lần dự báo của module-3 vào bảng `forecast_history` và tự điền lợi suất thật khi đã biết. |
| `labels.py` | Đối soát nhãn đáo hạn 24 giờ (hiện không được gọi, vì module-3 lấy nhãn thẳng từ database). |
| `gdelt_events.py` | Nạp và tổng hợp GDELT Events theo ngày; chỉ lưu thô, không dùng làm feature. |

**Tính feature (`module-1/features/`)**

| File | Làm gì |
|---|---|
| `formulas.py` | Công thức 21 feature (nơi duy nhất còn công thức) và nhãn `target_return = ln(P_{t+1}/P_t)` (`compute`, dòng 222). |
| `builder.py` | Dựng ma trận feature theo thời điểm (point-in-time), chạy Quality Gate, ghi bảng `features_daily`, file parquet và `features_manifest.json`. Gate không đạt thì không ghi đè bản cũ. |
| `export.py` | Xuất `features_daily.csv` và `gold_daily.csv` đúng định dạng snapshot của module-3. |
| `module-1/config/concepts.yaml` | Danh sách 21 feature xếp theo 10 concept thị trường; phải giống hệt bản của module-3. |

**Agent, API, giao diện**

| File | Làm gì |
|---|---|
| `agent/graph.py` | Đồ thị LangGraph: `intent_analyzer` (theo từ khoá) → `gather` (gọi tool) → `synthesizer` (mẫu câu hoặc LLM). |
| `agent/tools.py` | Năm tool; đồ thị chỉ gọi ba (`get_latest_market_data`, `get_xai_explanation`, `check_drift_status`). Chưa cấu hình URL module-3 thì trả số mock. |
| `agent/guardrails.py` | Chống bịa số: mọi con số và trích dẫn trong câu trả lời LLM phải có trong dữ liệu tool. |
| `agent/llm.py`, `prompts.py`, `state.py` | Gọi Claude qua HTTP, câu lệnh hệ thống, trạng thái đồ thị. |
| `api/main.py` | FastAPI cổng 8000: phục vụ trang web, nến (`/api/v1/candles`), chuyển tiếp `/api/v1/dashboard` sang module-3, chat Agent. |
| `frontend/web/index.html` | Trang web: biểu đồ nến, dự báo, giải thích theo concept. |
| `frontend/app.py` | Giao diện Streamlit (cổng 8501): biểu đồ Plotly và khung chat Agent. |

**Script và kiểm thử**

| File | Làm gì |
|---|---|
| `scripts/backfill.py` | Tải lịch sử từ 2003 và dựng Feature Store lần đầu. |
| `scripts/export_for_m3.py` | Chỉ xuất file cho module-3. |
| `scripts/migrate_to_postgres.py`, `scripts/postgres.ps1` | Chuyển SQLite sang PostgreSQL; bật/tắt PostgreSQL portable. |
| `scripts/ingest_gdelt_events.py` | Nạp lịch sử GDELT. |
| `tests/test_leakage.py`, `tests/test_features.py` | Kiểm tra không rò rỉ dữ liệu tương lai và công thức feature khớp snapshot của module-3. |

### 1.3. Module 3: học online, học liên tục, XAI, API (`module-3/final/`)

**Cấu hình**

| File | Làm gì |
|---|---|
| `config/experiment.yaml` | Viết tay, chốt theo protocol: mốc thời gian của 5 thiết kế đánh giá (A, B, S2012, S2016, S2020) và thiết kế tune, 8 chế độ thị trường (D8), mốc sự kiện drift (D9), lưới siêu tham số, khối `continual` (quota 500, decay 0,0005, sàn 0,05, warmup 200, cooldown 50, KS). |
| `config/tuned.yaml` | Do `tune.py` sinh ra: siêu tham số đã chọn của 4 model và k, m, N của P3. |
| `config/detectors.yaml` | Do `calibrate_detectors.py` sinh ra: tham số ADWIN và Page-Hinkley. |
| `config/concepts.yaml` | 21 feature, 10 concept, chiều tác động kỳ vọng, mẫu câu bằng chứng. |
| `config/data.yaml` | Mốc bắt đầu dữ liệu, snapshot chốt, nguồn dữ liệu sống. |

**Đọc dữ liệu**

| File | Làm gì |
|---|---|
| `data_config.py` | Đọc `data.yaml`. |
| `m1_db.py` | Đọc database của module-1 ở chế độ chỉ đọc (PostgreSQL hoặc SQLite). |
| `snapshot.py` | Đọc bản dữ liệu chốt cho luận văn (`data/snapshot_<ngày>/`), kiểm SHA-256 từng file. |
| `features/schema.py` | Danh sách và thứ tự feature, tên nhãn (không có công thức). |

**Lõi thực nghiệm (`experiment/`)**

| File | Làm gì |
|---|---|
| `config.py` | Đọc `experiment.yaml`, `tuned.yaml`, `detectors.yaml`. |
| `data.py` | Snapshot → mảng numpy cho từng thiết kế: chuẩn hoá z-score đóng băng trên đoạn trước test, kẹp ±3σ; nhãn học là `y / vol_20`; chia đoạn pretrain / online / test; đánh dấu phiên đề thi, chế độ D8, phiên roll hợp đồng. |
| `models.py` | Bốn model cùng một giao diện (`fit`, `train`, `predict`, `end_session`, `reset_average`, `clone`): SGD và PA (scikit-learn, có trung bình Polyak), ARF và SGBR (CapyMOA, đã tắt bộ phát hiện drift bên trong cây). |
| `continual.py` | Lớp học liên tục của P3: bộ nhớ replay chia đoạn (reservoir), ba nhóm bộ phát hiện drift (ADWIN, Page-Hinkley), cảnh báo KS trên phân phối feature, quy tắc xác nhận drift, phản ứng khi drift. |
| `runner.py` | Chạy P1, P2, P3 của một model trong cùng một lượt theo thời gian (prequential, test-then-train). |
| `run.py` | Chạy thực nghiệm chính 4 model × 3 pipeline cho một thiết kế, ghi `results/<thiết kế>/<model>/seed<k>/`, không ghi đè kết quả cũ. |
| `tune.py` | Chọn siêu tham số trên 2003–2008 (học 2003–2006, thi thử 2007–2008), ghi `tuned.yaml`. |
| `calibrate_detectors.py` | Chọn ngưỡng bộ phát hiện trên dữ liệu giả lập Student-t(4), ghi `detectors.yaml`. |
| `variants.py` | Biến thể đối chiếu của P3: `p3_k0` (không replay, tức P3-NR trong báo cáo) và `p3_d8` (biết trước 8 chế độ). |

**Đánh giá, bảng, hình**

| File | Làm gì |
|---|---|
| `metrics.py` | MAE, MSE, RMSE, DA; kiểm định Diebold–Mariano, McNemar, Pesaran–Timmermann, Holm; thiệt hại quanh sự kiện; trúng/trễ mốc drift. |
| `evaluate.py` | Tổng hợp kết quả một thiết kế thành bảng trong `results/<thiết kế>/summary/`. |
| `tables.py` | Bảng 4 thước đo × 4 model × 5 pipeline × 5 thiết kế, cộng hai mốc ngây thơ (dự báo 0, trung bình lịch sử) → `results/metrics_all_pipelines.md` và `.csv`. |
| `report.py` | Bảng Markdown kèm kiểm định cho nhật ký (`results/summary_tables.md`). |
| `figures.py` | Hình 1–6 cho chương kết quả, chỉ đọc kết quả đã lưu (`results/figures/`). |
| `drift_figure.py` | Hình 8: chạy lại P3 (thiết kế A, SGD, seed 1) để bộ phát hiện tự báo mốc drift, đối chiếu với `drift_events.csv` rồi vẽ. |

**Chi phí vận hành**

| File | Làm gì |
|---|---|
| `cost.py` | Đo thời gian cập nhật mỗi phiên của P2, P3, P3-NR (`p3_k0`) và thời gian một lần train lại từ đầu (P1-R, OFF-R); đo dung lượng lưu model. Đo trên thiết kế A (mặc định, số của báo cáo) hoặc B (`--design B`); kết quả ở `results/cost/A/`, `results/cost/B/`. |
| `min_storage.py` | Đo dung lượng dữ liệu tối thiểu mỗi pipeline phải lưu để cập nhật được một ngày (dùng công thức feature của module-1). |
| `results/cost/fig7_pipeline_cost.py` | Vẽ hình thời gian cập nhật và dữ liệu phải lưu (fig7). |
| `offline_batch.py`, `offline_refit.py` | Đối chiếu thêm với offline theo lô (huấn luyện một lần, hoặc huấn luyện lại mỗi phiên); không thuộc protocol. |

**Dự báo hằng ngày, XAI, API**

| File | Làm gì |
|---|---|
| `experiment/forecast.py` | Dự báo hằng ngày bằng SGD + P3 trên dữ liệu sống; lưu trạng thái để hôm sau học tiếp, không chạy lại từ đầu; ghi `forecast_log.csv`. |
| `experiment/forecast_xai.py` | Dự báo + XAI + lời giải thích của LLM → `data/processed/forecast_xai_latest.json`. |
| `experiment/api.py` | FastAPI cổng 8001: `/api/v1/dashboard`, `/api/v1/xai/explain`, `/api/v1/continual/drift-status`, `/api/v1/continual/retrain`. |
| `xai/attribution.py` | Đóng góp từng feature của mô hình tuyến tính: φᵢ = wᵢ·(xᵢ − 0); kiểm khớp với `shap.LinearExplainer`. |
| `xai/concepts.py` | Đọc `concepts.yaml`, ánh xạ feature → concept, kiểm tra mapping. |
| `xai/context_engine.py` | Cộng đóng góp có dấu theo concept, xếp hạng, phân loại mạnh/vừa/yếu; tổng trọng số theo concept theo thời gian. |
| `xai/evidence.py` | Giá trị feature → câu bằng chứng theo mẫu trong YAML. |
| `xai/explanation.py` | Explanation Object: dự báo, các concept, bằng chứng, độ bất định (từ sai số gần đây). |
| `xai/llm.py` | Gửi bản rút gọn cho Claude để viết thành lời; kiểm mọi con số trong câu trả lời phải có trong dữ liệu gửi đi, không đạt thì dùng mẫu câu. |
| `tests/` | `test_experiment.py` (runner, continual, models), `test_xai.py`, `test_forecast.py`, `test_live_data.py`, `test_features.py`, `test_figures.py`, `test_offline_*.py`. |

---

## Phần 2. Từng mục trong quyển đồ án được thực hiện ở đâu

### Chương 1. Tổng quan về bài toán

**Bảng các yêu cầu chính đối với hệ thống**

| Yêu cầu | Code thực hiện |
|---|---|
| Thích nghi theo thời gian | P2 và P3 học mỗi phiên một mẫu: hàm `learn` trong `run` ([runner.py:63](../module-3/final/experiment/runner.py#L63)); dự báo sống học tiếp từ trạng thái đã lưu: `step_forecast`, `forecast_live` ([forecast.py:207](../module-3/final/experiment/forecast.py#L207), [:240](../module-3/final/experiment/forecast.py#L240)). |
| Hạn chế quên tri thức | `ReplayMemory` ([continual.py:43](../module-3/final/experiment/continual.py#L43)); đo quên bằng ma trận 8 × 8: `_forgetting_matrix` ([runner.py:50](../module-3/final/experiment/runner.py#L50)), `forgetting_summary` ([metrics.py:125](../module-3/final/experiment/metrics.py#L125)). |
| Phát hiện thay đổi | `DriftDetectors` ([continual.py:115](../module-3/final/experiment/continual.py#L115)), `FeatureShiftWarning` ([continual.py:179](../module-3/final/experiment/continual.py#L179)). |
| Không rò rỉ dữ liệu | Lùi chuỗi theo độ trễ công bố và chỉ điền tiến: `lag_ffill`, `lag_max`, `align` ([cleaner.py:45](../module-1/data_agent/cleaner.py#L45)); chuẩn hoá chỉ tính trên đoạn trước test: `Scaler`, `prepare` ([data.py:117](../module-3/final/experiment/data.py#L117), [:200](../module-3/final/experiment/data.py#L200)); thứ tự dự báo trước, học sau trong `run`; test `module-1/tests/test_leakage.py`. |
| Giải thích được | `module-3/final/xai/` (attribution → concept → evidence → Explanation Object → lời giải thích). |
| Trung thực khi giải thích | `validate_output`, `ungrounded_numbers` ([xai/llm.py:130](../module-3/final/xai/llm.py#L130)); Agent: `verify_grounded` ([guardrails.py:65](../module-1/agent/guardrails.py#L65)). |
| Độ trễ thấp | Học tiếp từ trạng thái lưu (`forecast_live`); số đo thời gian ở `cost.py`. |
| Chi phí thấp | Chỉ nguồn miễn phí trong `collector.py`; chạy cục bộ bằng `run_project.py`. |

**Đề xuất bài toán: nhãn là log lợi suất phiên kế tiếp**

- Công thức `target_return = ln(P_{t+1}/P_t)`: [formulas.py:226](../module-1/features/formulas.py#L226).
- Mô hình học nhãn chia cho độ biến động 20 phiên (`y / vol_20`), dự báo nhân lại `vol_20` rồi chấm trên lợi suất gốc: `prepare` ([data.py:200](../module-3/final/experiment/data.py#L200)); phép nhân lại nằm trong vòng dự báo của `run`.
- Ba phần của phương pháp ứng với ba nhóm code: dữ liệu và web ở `module-1/`; học online/continual ở `module-3/final/experiment/`; giải thích ở `module-3/final/xai/`.

### Chương 2. Cơ sở lý thuyết và các thuật toán sử dụng

**Các mô hình học máy**

| Nội dung trong báo cáo | Code |
|---|---|
| Cùng một thuật toán từ pretrain đến online | Giao diện `Model` ([models.py:30](../module-3/final/experiment/models.py#L30)); `pretrain` gọi `fit`, online gọi `train` trên cùng đối tượng ([runner.py:43](../module-3/final/experiment/runner.py#L43)). |
| SGD Regressor, hàm Huber, bước hằng η, phạt L2 | `_linear` ([models.py:178](../module-3/final/experiment/models.py#L178)) dựng `SGDRegressor(loss="huber", learning_rate="constant", penalty="l2")`; giá trị ở `experiment.yaml` (`models.sgd`) và `tuned.yaml`. |
| Trung bình Polyak | `LinearModel.end_session` cập nhật w̄ = d·w̄ + (1 − d)·w mỗi phiên, `predict` dùng w̄ ([models.py:84](../module-3/final/experiment/models.py#L84), [:79](../module-3/final/experiment/models.py#L79)); d = 0,95 ở `tuned.yaml`. |
| Passive-Aggressive (PA-I), hàm không nhạy ε, trần C | Cũng `_linear`, với `loss="epsilon_insensitive"`, `learning_rate="pa1"`; C chính là `eta0`. |
| 22 tham số của mô hình tuyến tính | 21 trọng số + 1 hệ số chặn (`LinearModel._current`). |
| Cây Hoeffding, FIMT-DD, ARF | `_arf` ([models.py:188](../module-3/final/experiment/models.py#L188)): `AdaptiveRandomForestRegressor` + cây `ARFFIMTDD` của CapyMOA. |
| SGBR | `_sgbr` ([models.py:205](../module-3/final/experiment/models.py#L205)): `StreamingGradientBoostedRegression` trên OzaBag của FIMT-DD. |

**Học trực tuyến (Online learning)**

| Nội dung | Code |
|---|---|
| Prequential, test-then-train | Vòng lặp trong `run` ([runner.py:63](../module-3/final/experiment/runner.py#L63)). Mỗi phiên t: (1) học nhãn của phiên t − 1 vừa biết; (2) nếu vừa hết một chế độ D8 thì chụp model; (3) cả ba pipeline dự báo phiên t. |
| Cập nhật θ ← θ − η∇J trên một mẫu | `LinearModel.train` gọi `partial_fit` trên đúng một mẫu ([models.py:71](../module-3/final/experiment/models.py#L71)); với cây là `MoaModel.train`. |
| P2 chỉ học mẫu mới, 1 lần | Hàm `learn` trong `run`: `p2.train(X[t], ys[t])` rồi `p2.end_session()`. |
| So sánh với mô hình đóng băng (P1) | P1 tạo từ cùng ảnh chụp sau pretrain và không bao giờ gọi `train` (`run`). |

**Học liên tục: bài toán, concept drift**

| Nội dung | Code |
|---|---|
| Ba dạng dịch chuyển: P(X), P(Y), P(Y∣X) | Nhóm `relation` theo dõi \|sai số\| (đại diện P(Y∣X)); nhóm `mean` theo dõi trung bình lợi suất đã chia σ20 (P(Y)); nhóm `volatility` theo dõi \|lợi suất\|; P(X) chỉ cảnh báo bằng KS. Tất cả trong `DriftDetectors.update` ([continual.py:134](../module-3/final/experiment/continual.py#L134)) và `FeatureShiftWarning` ([continual.py:179](../module-3/final/experiment/continual.py#L179)). |
| Shewhart, CUSUM | Chỉ có ở phần lý thuyết, không có code. |
| Page-Hinkley (hai phía: chạy trên y và −y) | `PageHinkley` của CapyMOA. Nhóm `mean` dùng cặp `mean_up` / `mean_down` với z và −z; nhóm `relation` dùng một Page-Hinkley trên \|sai số\| (`DriftDetectors.reset`, `update`). |
| ADWIN | `ADWIN` của CapyMOA cho nhóm `relation` và `volatility`. |
| Kolmogorov–Smirnov cho P(X), chỉ cảnh báo | `FeatureShiftWarning.update`: KS từng feature giữa cửa sổ tham chiếu và 200 phiên gần nhất, mỗi 20 phiên, α = 0,05 có hiệu chỉnh Bonferroni, cần ≥ 30% số feature cùng lệch. |
| Ngưỡng bộ phát hiện (đánh đổi báo động lạc và độ trễ) | `calibrate_detectors.py`: chọn λ = 40 của nhóm `mean` trên dữ liệu giả lập; nhóm `relation` và `volatility` giữ tham số cũ và chỉ kiểm lại. Kết quả trong `results/calibration/`. |
| Phân biệt 2 drift gần nhau (W_warm = 200, C_cool = 50) | `ContinualLearner._confirm` ([continual.py:266](../module-3/final/experiment/continual.py#L266)); giá trị ở `experiment.yaml`, khối `continual`. |

**Catastrophic forgetting, replay, thích nghi khi có drift**

| Nội dung | Code |
|---|---|
| Đo hiện tượng quên | Ảnh chụp model cuối mỗi chế độ, chấm trên phiên đề thi của các chế độ khác: `_forgetting_matrix` ([runner.py:50](../module-3/final/experiment/runner.py#L50)); phiên đề thi (mỗi 10 phiên test, không ai được học): `exam_mask` ([data.py:172](../module-3/final/experiment/data.py#L172)). |
| Lấy mẫu theo prototype (Herding) | Chỉ có ở phần lý thuyết (nhóm không chọn), không có code. |
| Reservoir sampling, Q = 500 mẫu mỗi đoạn | `ReplayMemory.add` ([continual.py:55](../module-3/final/experiment/continual.py#L55)): 500 mẫu đầu giữ hết; mẫu thứ n được giữ với xác suất 500/n và thay một mẫu ngẫu nhiên. |
| Đóng đoạn cũ, mở đoạn mới khi có drift | `ReplayMemory.open_segment` ([continual.py:68](../module-3/final/experiment/continual.py#L68)); đoạn 0 là đoạn pretrain: `remember_pretrain` ([continual.py:256](../module-3/final/experiment/continual.py#L256)). |
| Rút k = 2 mẫu không lặp, trọng số max(f, e^(−decay·tuổi)) | `ReplayMemory.sample` ([continual.py:72](../module-3/final/experiment/continual.py#L72)); k ở `tuned.yaml`, decay và f ở `experiment.yaml`. |
| Tỉ lệ replay r = b_old / (b_old + b_new) | Với k = 2: bình thường r = 2/3, trong N phiên sau drift r = 2/4 (mẫu mới học 2 lần). Thể hiện qua thứ tự học trong `ContinualLearner.learn`. |
| Ba việc khi phát hiện drift | `ContinualLearner.learn` ([continual.py:276](../module-3/final/experiment/continual.py#L276)): `detectors.reset()` và `memory.open_segment()` (mở đoạn nhớ mới, khởi động lại bộ phát hiện); `model.reset_average()` (đặt lại Polyak θ̄ ← θ); `_boost_left = N` (N = 50 phiên tiếp theo, mẫu mới học m = 2 lần). |

**Trí tuệ nhân tạo có thể giải thích (XAI).** Mục này trong quyển đang trống; code tương ứng:

| Bước | Code |
|---|---|
| Đóng góp từng feature (SHAP cho mô hình tuyến tính) | `linear_shap` ([attribution.py:19](../module-3/final/xai/attribution.py#L19)): φᵢ = wᵢ·xᵢ vì feature đã chuẩn hoá z-score (nền 0); `check_with_shap` so với `shap.LinearExplainer`. |
| Ánh xạ sang concept thị trường | `concepts.py` + `config/concepts.yaml`; `ContextEngine.compute_contexts` ([context_engine.py:42](../module-3/final/xai/context_engine.py#L42)). |
| Bằng chứng bằng câu | `generate_evidence` ([evidence.py:11](../module-3/final/xai/evidence.py#L11)). |
| Gói thành Explanation Object | `build_explanation` ([explanation.py:53](../module-3/final/xai/explanation.py#L53)). |
| Lời giải thích tự nhiên có kiểm soát | `explain_in_words` ([xai/llm.py:216](../module-3/final/xai/llm.py#L216)); không có LLM hoặc câu trả lời có số lạ thì dùng `template_explanation`. |

### Chương 3. Xây dựng hệ thống và đánh giá thực nghiệm

**Phương pháp thực hiện: các bước thực hiện**

| Bước trong báo cáo | Code |
|---|---|
| Bước 1: thu thập, xử lý, lưu trữ | `collector.collect_all` → `cleaner.align` → `quality` → `storage` (module-1); lịch chạy `scheduler.py`, `scripts/daily.py`. |
| Bước 2: trích xuất đặc trưng | `formulas.compute` ([formulas.py:222](../module-1/features/formulas.py#L222)), `builder.rebuild_feature_store` ([builder.py:115](../module-1/features/builder.py#L115)) → bảng `features_daily`. |
| Bước 3: Online và Continual Learning | Thực nghiệm: `runner.run` + `continual.py`. Chạy hằng ngày: `forecast.forecast_live`. |
| Bước 4: XAI | `forecast_xai.compute_payload` ([forecast_xai.py:75](../module-3/final/experiment/forecast_xai.py#L75)) gọi các hàm trong `xai/`. |
| Kết quả đầu ra (log return dự báo, giá quy đổi, giải thích) | `forecast.payload` ([forecast.py:346](../module-3/final/experiment/forecast.py#L346)) và `forecast_xai.combine` → `forecast_xai_latest.json` → API 8001 → web 8000. |

**Xây dựng bộ dữ liệu.** Mục này trong quyển đang trống; code tương ứng:

- 14 chuỗi thô và độ trễ công bố: `PANEL_SOURCES` trong [config.py](../module-1/data_agent/config.py).
- 21 feature, 10 concept: [formulas.py](../module-1/features/formulas.py), [concepts.yaml](../module-3/final/config/concepts.yaml).
- Bản dữ liệu chốt cho luận văn (snapshot 06/11/2026, có SHA-256): [snapshot.py](../module-3/final/snapshot.py), `config/data.yaml`.
- Chuẩn hoá z-score đóng băng, kẹp ±3σ, nhãn chia `vol_20`: [data.py](../module-3/final/experiment/data.py).

**Cấu hình phần cứng và phần mềm**

- Phiên bản thư viện trong `.venv` của module-3 khớp bảng: Python 3.11.9, NumPy 2.4.6, pandas 2.3.3, SciPy 1.17.1, scikit-learn 1.9.1, CapyMOA 0.15.1.
- Phiên bản thư viện của mỗi lượt chạy được ghi trong `run_info.json` của lượt đó (`provenance`, [run.py:52](../module-3/final/experiment/run.py#L52)).

**Đánh giá các phương pháp huấn luyện: P1, P2, P3, B1, B2**

| Trong báo cáo | Code |
|---|---|
| P1: pretrain rồi đóng băng | `run`: `p1 = base.clone()`, chỉ `predict`. |
| P2: Online learning | `run`: `p2.train` + `p2.end_session` mỗi phiên. |
| P3: Online Continual learning | `run`: `ContinualLearner.learn` ([continual.py:276](../module-3/final/experiment/continual.py#L276)). |
| Pretrain trên giai đoạn ban đầu (thiết kế A: 2003–2008, test từ 2009) | `designs.A` trong `experiment.yaml`; `pretrain` ([runner.py:43](../module-3/final/experiment/runner.py#L43)). |
| B1 (dự báo 0), B2 (trung bình lịch sử) | `benchmarks` ([tables.py:59](../module-3/final/experiment/tables.py#L59)). |
| P3-NR (P3 không replay) | Biến thể `p3_k0` (k = 0) trong [variants.py](../module-3/final/experiment/variants.py); kết quả ở `results/variants/A/p3_k0/`. |

**Cấu hình các siêu tham số (bảng siêu tham số)**

| Dòng trong bảng | Nơi đặt giá trị | Cách chọn |
|---|---|---|
| SGD, PA, ARF, SGBR | `experiment.yaml` (tham số cố định, lưới) + `tuned.yaml` (giá trị chọn) | `tune.py`: học 2003–2006, thi thử MAE trên 2007–2008; chênh < 0,1% thì lấy giá trị đơn giản hơn. |
| Replay (k, Q, decay, f) | k ở `tuned.yaml`; Q, decay, f ở `experiment.yaml` | k tune cùng `tune.py`; còn lại cố định. |
| Phản ứng drift (m, N, warmup, cooldown) | m, N ở `tuned.yaml`; warmup, cooldown ở `experiment.yaml` | m, N tune cùng `tune.py`. |
| Bộ phát hiện | `detectors.yaml`; KS ở `experiment.yaml` (`feature_ks`) | `calibrate_detectors.py` trên dữ liệu giả lập. |
| Lưu ý: tắt phát hiện drift bên trong cây | `_arf`: `disable_drift_detection=True`, `disable_background_learner=True`, Page-Hinkley của cây đặt ngưỡng không bao giờ đạt; `_sgbr`: Page-Hinkley của FIMT-DD tắt (`-h NEVER`). |

**Thang đo đánh giá**

| Trong báo cáo | Code |
|---|---|
| e_t = y_t − ŷ_t; MAE, MSE, RMSE | `point_metrics` ([metrics.py:27](../module-3/final/experiment/metrics.py#L27)). |
| DA; dự báo bằng 0 tính là sai | `direction_hits` ([metrics.py:20](../module-3/final/experiment/metrics.py#L20)); phiên có y = 0 bị bỏ khỏi DA. |
| Thời gian cập nhật T | `cost.online` (P2, P3, P3-NR (`p3_k0`): bấm giờ từng lần học) và `cost.retrain` (P1-R: train lại từ đầu) ([cost.py:115](../module-3/final/experiment/cost.py#L115), [:218](../module-3/final/experiment/cost.py#L218)). |
| Dung lượng dữ liệu tối thiểu | [min_storage.py](../module-3/final/experiment/min_storage.py). |
| Đánh giá kết quả XAI | Mục trong quyển đang trống. Code có `check_with_shap` (attribution khớp SHAP), `validate_output` (lời giải thích không bịa số), test `tests/test_xai.py`. |

**Kết quả thử nghiệm: độ chính xác (bảng 4 mô hình trên các pipeline)**

- Lượt chạy: `python -m final.experiment.run --design A`, `python -m final.experiment.variants --variant p3_k0 --design A`.
- Dự báo từng phiên: `results/A/<model>/seed1/predictions.csv`; P3-NR: `results/variants/A/p3_k0/<model>/seed1/predictions.csv`.
- Bảng số: `tables.py` → `results/metrics_all_pipelines.md`, phần thiết kế A, seed 1. Số của SGD trong báo cáo khớp file này (ví dụ P2: MAE 0,7761, DA 52,96).
- Hình so sánh với B2: `figure_hist_mean_A` ([figures.py:497](../module-3/final/experiment/figures.py#L497)) → `results/figures/fig6_A_vs_hist_mean.png`.

**Kết quả thử nghiệm: hiệu năng và tài nguyên**

- Thời gian cập nhật (thiết kế A, cùng thiết kế với Bảng 3-4): `python -m final.experiment.cost` → `results/cost/A/summary.csv` (P2, P3, P3-NR) và `results/cost/A/retrain.csv` (P1).
- Dữ liệu phải lưu: `python -m final.experiment.min_storage` → `results/cost/A/min_storage.csv`.
- Hình cột: [fig7_pipeline_cost.py](../module-3/final/results/cost/fig7_pipeline_cost.py) → `results/figures/fig7_pipeline_cost.png`.
- Diễn giải: [pipeline_cost.md](../module-3/final/pipeline_cost.md).

**Phát hiện drift**

- Mốc drift của lượt chính: `results/A/sgd/seed1/drift_events.csv` (cột `timestamp`, `kinds`).
- Hình: [drift_figure.py](../module-3/final/experiment/drift_figure.py) → `results/figures/fig8_drift_detected_A_sgd.png`; script chạy lại bộ phát hiện và dừng nếu mốc lệch file CSV.
- Bốn mốc 26/10/2011, 24/04/2020, 28/05/2025, 02/04/2026 lấy từ file này.
- Độ trễ "khoảng 30 ngày" và việc bỏ sót đợt 2013: so mốc phát hiện với mốc sự kiện D9 bằng `drift_hits` ([metrics.py:151](../module-3/final/experiment/metrics.py#L151)), bảng `results/A/summary/drift_hits.csv` (trúng 2/5 sự kiện, trễ 36 và 33 phiên).

**Xây dựng ứng dụng demo.** Mục này trong quyển đang trống; code tương ứng:

| Thành phần | Code |
|---|---|
| Chạy cả hệ thống | `run_project.py`, `scripts/daily.py` |
| API mô hình (8001) | [experiment/api.py](../module-3/final/experiment/api.py) (`create_app`, dòng 152) |
| Web (8000) | [api/main.py](../module-1/api/main.py), [frontend/web/index.html](../module-1/frontend/web/index.html) |
| Streamlit + chat Agent (8501) | [frontend/app.py](../module-1/frontend/app.py), [agent/graph.py](../module-1/agent/graph.py) |
| Lịch sử dự báo | [forecast_history.py](../module-1/data_agent/forecast_history.py) |

**Hướng phát triển.** Ba hướng nêu trong quyển chưa có code; phần liên quan hiện có:

- Bộ phát hiện drift chính xác hơn: bộ hiện tại nằm ở `DriftDetectors` (nhóm `relation` chỉ nhìn \|sai số\|, đúng như báo cáo nói).
- Dùng XAI để chọn feature: đã có dữ liệu đầu vào là đường đi trọng số theo concept (`concept_weight_summary` trong [context_engine.py:110](../module-3/final/xai/context_engine.py#L110), hình fig3).
- Dùng tin tức: module-1 đã lưu thô GDELT Events (`gdelt_events.py`) nhưng chưa dùng làm feature.

---

## Phần 3. Chỗ quyển đồ án và code chưa khớp

1. **Công thức trọng số lấy mẫu replay thiếu dấu trừ.** Báo cáo viết `w(a) = max(f, e^{decay·a})`; code dùng `max(f, exp(−decay·tuổi))` ([continual.py:78](../module-3/final/experiment/continual.py#L78)). Viết như báo cáo thì mẫu càng cũ càng được ưu tiên, ngược với câu ngay sau ("các mẫu càng gần đây sẽ càng được ưu tiên").
2. **Cột "P1" trong bảng thời gian cập nhật không phải P1 của bảng độ chính xác.** P1 trong bảng độ chính xác là mô hình đóng băng, không bao giờ cập nhật. Thời gian 3,00 ms / 675 ms / 3.312 ms (số thiết kế B đang có trong báo cáo) là của P1-R (train lại từ đầu mỗi ngày trên mọi phiên đã có nhãn, `cost.retrain`). Nên ghi rõ là P1 khi train lại, hoặc đổi tên cột thành P1-R.
3. **Thứ tự các bước tại một phiên.** Báo cáo mô tả học nhãn yₜ ngay sau khi dự báo ŷₜ. Trong code, nhãn của phiên t chỉ biết ở phiên t + 1, nên tại phiên t mô hình học nhãn của t − 1 trước rồi mới dự báo t (`run`). Báo cáo có nói "nhãn trễ một phiên" ở chương 1, nhưng hình và các bước (1)–(4) ở chương 2 chưa thể hiện. Báo cáo cũng chưa nhắc phiên đề thi: cứ 10 phiên test có 1 phiên chỉ chấm, không ai được học (D5).
4. **Mô hình LLM** (phần XAI và Agent, của thành viên khác: báo họ). Bảng phần mềm ghi `claude-haiku-5-5`. Đó là mặc định của Agent module-1 (`LLM_MODEL` trong `data_agent/config.py`); phần giải thích XAI của module-3 mặc định `claude-opus-5-5` (`DEFAULT_MODEL` trong `xai/llm.py`).
5. **Giao diện** (phần ứng dụng, của thành viên khác: báo họ). Bảng phần mềm chỉ ghi Streamlit, Plotly. Trang web chính là FastAPI (cổng 8000) + `frontend/web/index.html`; Streamlit là giao diện phụ.
6. **Số phiên P2 phải lưu.** Báo cáo viết "khoảng 20 phiên gần nhất". `min_storage.py` đo được 22 phiên giá vàng, 32 phiên GPR, 22 phiên CFTC và 7 phiên các chuỗi khác.
7. **`module-3/requirements.txt` lệch môi trường thật.** File ghi Python 3.14, NumPy 2.5.5, SciPy 1.18.1; `.venv` thật (và bảng trong báo cáo) là Python 3.11.9, NumPy 2.4.6, SciPy 1.17.1. Chỗ cần sửa là `requirements.txt`, không phải báo cáo.
8. **Mục còn trống trong quyển** có code sẵn để viết: "Phần của Khôi" (chương 2), "Trí tuệ nhân tạo có thể giải thích" (chương 2), "Xây dựng bộ dữ liệu", "Đánh giá kết quả XAI", "Xây dựng ứng dụng demo", "Kết luận" (chương 3). Code tương ứng đã liệt kê ở Phần 2.
9. **Bảng 3-5 và Hình 3-3 cần thay bằng số thiết kế A.** Số trong báo cáo hiện là số đo trên thiết kế B, trong khi Bảng 3-4 dùng thiết kế A. Đã đo lại trên A (`results/cost/A/`, `fig7_pipeline_cost.png` đã vẽ lại). Thời gian (ms, P1 / P2 / P3 / P3-NR): SGD 3,00 / 0,22 / 0,84 / 0,31; PA 2,20 / 0,22 / 0,85 / 0,32; ARF 626 / 0,16 / 0,60 / 0,26; SGBR 2.908 / 0,58 / 1,74 / 0,70. Dữ liệu phải lưu (kB): 719 / 2,2 / 505 / 77. Hai câu nhận xét dưới bảng vẫn đúng: "tiết kiệm hơn P1 khoảng 326 lần" (719 / 2,2 ≈ 327 theo số làm tròn, 323 theo số byte) và "P3-NR chỉ hơn P2 khoảng 1,5 lần" (1,2–1,7 lần tuỳ model).
10. **Cấu hình máy trong Bảng 3-1 khác máy đã đo.** Bảng 3-1 ghi Intel Core i5-12500H, RAM 16 GB. Mọi số thời gian trong `results/cost/` (cả A và B) đo trên Intel Core i9-14900, RAM 64 GB (`run_info.json`: "Family 6 Model 183", Raptor Lake). Hoặc sửa Bảng 3-1 cho đúng máy đo, hoặc chạy lại `cost.py` trên máy i5 rồi thay số.

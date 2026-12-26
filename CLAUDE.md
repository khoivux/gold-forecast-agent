## graphify

Knowledge graph lives in `graphify-out/` (god nodes, communities, cross-file links).

- If `graphify-out/graph.json` exists, run `graphify query "<question>"` before any grep, search or source read. Include this rule in every code-exploring subagent prompt.
- Use `graphify path "<A>" "<B>"` for relationships and `graphify explain "<concept>"` for concepts. Open raw files only at locations the graph already found.
- For broad navigation, use `graphify-out/wiki/index.md` if it exists. Read `GRAPH_REPORT.md` only for architecture reviews or when the commands above aren't enough.
- After editing code, run `graphify update .` (AST-only, free).
- `graphify-out/` (and `.claude/`) is git-ignored: `graph.json` is rewritten in full on every build but never committed, so don't stage it or flag its size. Don't suggest skipping the rebuild or its hooks.

## Tổng quan dự án

**Đề tài (DATN, nhóm 3 người):** Hệ thống AI Agent dự đoán biến động giá vàng, ứng dụng Continual Learning và Context-Level XAI (đóng góp đặc trưng → Market Concepts → giải thích ngôn ngữ tự nhiên, có bằng chứng, chống hallucination).

| Thư mục | Người | Hiện trạng |
|---|---|---|
| `data-pipeline/` | **Member 1 (user)** | Data pipeline, Feature Store, database, LangGraph Agent, FastAPI, **trang web (cổng 3333)**, Streamlit |
| `ocl-xai/` | Member 3 | `final/`: online + continual learning (SGD, P3), drift, dự báo, XAI, API (cổng 3334). Không còn trang web, không tự tải dữ liệu hay tính feature (chỉ đọc `features_daily`; `final/features/schema.py` giữ danh sách feature + nhãn). `experiments/`: thí nghiệm cũ |

Tên cũ: `module-1/` → `data-pipeline/`, `module-3/` → `ocl-xai/` (đổi 2026-12-26). `module-2/` đã xoá (XAI + concept mapping nay ở `ocl-xai/final/xai/`; bản cũ lưu ở git tag `archive/module-2`).

Luồng đang chạy: `Nguồn dữ liệu → M1 (21 feature, bảng features_daily) → M3 (học tăng dần, dự báo, XAI) → forecast_xai_latest.json → API M3 (3334) → web + Agent M1 (3333)`. Vòng học khép trong M3 qua nhãn trong `features_daily`.

## Chạy hệ thống (từ thư mục gốc; chi tiết ở `docs/INSTALL.md`)

- `data-pipeline\.venv\Scripts\python.exe run_project.py` — M1 cập nhật → M3 dự báo → lưu lịch sử → web 3333 + API M3 3334 (`--skip-data`, `--serve-only`, `--no-serve`, `--rebuild`, `--no-llm`).
- PostgreSQL portable **không tự bật**: `powershell -ExecutionPolicy Bypass -File data-pipeline\scripts\postgres.ps1 [start|stop|status]`.
- Tự chạy hằng ngày: `schedule.json` (`method`: `windows` đang dùng / `python` / `off`) + `scripts/daily.py apply|run|serve|status`. Log: `data-pipeline/logs/daily_<ngày>.log`.
- Mỗi module có `.venv` riêng; M3 cần JDK 11+ (CapyMOA). Server chạy nền qua Claude Code có thể bị tắt khi máy thiếu RAM.

## Module 1 (trọng tâm)

Chạy lệnh từ `data-pipeline/` bằng `.venv\Scripts\python.exe` (`pytest.ini`: `testpaths=tests`, `pythonpath=.`). Test: `pytest` (mặc định SQLite tạm, không đụng database thật; đặt `TEST_DATABASE_URL` để chạy trên PostgreSQL). `tests/test_features.py` đối chiếu snapshot M3.

### Cấu trúc
- `data_agent/` — `collector.py` (yfinance, FRED + dự phòng U.S. Treasury, NY Fed EFFR, SPDR GLD, CFTC, GPR, CPI vintage, lịch sự kiện), `cleaner.py` (căn chỉnh giống M3), `quality.py`, `storage.py` (PostgreSQL/SQLite; câu lệnh dùng `?` cho cả hai), `scheduler.py` (`--once` trả mã 1 khi thất bại), `labels.py`, `config.py` (`PANEL_SOURCES` = lag từng chuỗi, `SOURCE_MAX_STALE_DAYS`, `DATABASE_URL`)
- `features/` — `formulas.py` (21 công thức, nguồn duy nhất sau khi M3 bỏ phần tính feature, chép nguyên bản của M3, **không sửa**; danh sách ở `config/concepts.yaml`), `builder.py`, `export.py`
- `agent/` — `graph.py` (`intent_analyzer` (từ khoá) → `gather` → `synthesizer`), `tools.py`, `guardrails.py`, `llm.py`
- `scripts/` — `backfill.py`, `export_for_m3.py`, `ingest_gdelt_events.py` (chỉ lưu thô), `migrate_to_postgres.py`, `postgres.ps1`
- `api/main.py` (FastAPI 3333), `frontend/app.py` (Streamlit 3335: biểu đồ đường + concept | chat Agent)

### Lưu trữ
- `data-pipeline/.env` có `DATABASE_URL` → PostgreSQL; để trống → SQLite `data/raw/market_quotes_raw.sqlite`. Cùng tên bảng. Khi dùng PostgreSQL, file SQLite cũ không còn được cập nhật. `.env` không commit.
- Bảng: `raw_market_quotes`, `raw_macro` (gồm `effr`/`gld_tonnes`/`cftc_net`), `raw_gpr`, `raw_macro_vintage`, `event_calendar`, `gdelt_events_daily`, `ingest_log`, `unmatured_predictions`, `forecast_history` (lịch sử dự báo: một dòng/phiên, `actual_return` tự điền), `features_daily` (thay cả bảng trong một giao dịch mỗi lần publish). Cột số trong PostgreSQL là `DOUBLE PRECISION`.
- File: `data/processed/features_point_in_time.{parquet,csv}`, `features_manifest.json`, `versions/`, `m3/*.csv` (M3 không đọc).

### Agent
`M2_XAI_URL` và `M3_CONTINUAL_URL` phải trỏ `http://127.0.0.1:3334` (tên `M2_*` là tên cũ); **để trống thì dự báo/giải thích/drift là số mock**. `tools.py` có 5 tool nhưng đồ thị chỉ gọi 3 (`get_latest_market_data`, `get_xai_explanation`, `check_drift_status`); `get_gold_prediction` và `trigger_retrain_task` chưa được gọi. LLM tuỳ chọn qua `ANTHROPIC_API_KEY`, câu trả lời phải qua guardrail (số + trích dẫn), không đạt thì dùng mẫu câu.

### Nguyên tắc dữ liệu (bắt buộc)
- **Zero data leakage / point-in-time**: mọi chuỗi trừ giá vàng lùi ≥ 1 ngày (CFTC 7), GPR gộp max cuối tuần; **chỉ ffill, KHÔNG bfill**; nguồn quá hạn bị Quality Gate chặn (7 ngày, GPR 14, CFTC 16); `test_leakage.py` và `test_features.py` phải pass 100%.
- Tần suất **daily** (1 dòng = 1 phiên, horizon ≈ 24h); hourly không khả thi do nguồn macro/GPR chỉ daily.
- Bộ feature **đóng băng theo Module 3**: không thêm/bớt/sửa công thức ở M1 khi M3 chưa đổi.
- Nguồn miễn phí: yfinance (GC=F, SI=F, DX-Y.NYB, CL=F, ^GSPC; VIX/GLD chỉ lưu thô), FRED, U.S. Treasury, NY Fed, GPR Index, SPDR GLD archive, CFTC COT. **Không kéo bài báo.**

### Feature Store
- **21 feature của Module 3** (10 concept, chốt 2026-11-27). Cột: `date`, `timestamp`, `gold_price`, 21 feature, `target_return` = ln(P_{t+1}/P_t); từ 18/02/2003. Danh sách cột train: `features_manifest.json` (`model_features`).
- Công thức chỉ còn ở M1 (M3 đã bỏ `build_features.py`); danh sách và thứ tự feature nằm ở `ocl-xai/final/config/concepts.yaml` và `config/concepts.yaml` của M1, hai file phải giống nhau.
- **Vấn đề đã biết (kế thừa từ M3):** `silver_ret_5` ~ `gold_silver_ratio_chg_5` |r| ≈ 0,87.

## Giao diện với Module 3
- M3 đọc **chỉ đọc** `features_daily` và `raw_market_quotes` qua `ocl-xai/final/m1_db.py` (`M1_DB_PATH` → `DATABASE_URL` → `data-pipeline/.env` → SQLite trong `data.yaml`).
- API `ocl-xai/final/experiment/api.py`: `/api/v1/xai/explain`, `/api/v1/continual/drift-status`, `/api/v1/continual/retrain`, `/api/v1/dashboard`. Trang web `data-pipeline/frontend/web/index.html` do `api/main.py` (3333) phục vụ, nến lấy từ database của M1 (`data_agent/candles.py`), `/api/v1/dashboard` chuyển tiếp tới M3 (`MODEL_API_URL`). **Chưa có xác thực**, chỉ nghe `127.0.0.1`.
- Sau khi publish `features_daily`, scheduler M1 gọi `POST /api/v1/continual/retrain` (`data_agent/model_client.py`, `M3_RETRAIN_ON_UPDATE=0` để tắt) rồi lưu `forecast_history`. M3 chỉ học các phiên mới và **bỏ qua** (`skipped: true`) khi chưa có; `?force=true` để ép. Lệnh `forecast_xai` cũng bỏ qua trừ khi `--force`/`--rebuild`.
- Đầu ra `ocl-xai/final/data/processed/` (không vào git): `forecast_xai_latest.json`, `forecast_state.pkl.gz`, `forecast_log.csv` (mỗi phiên một dòng, `actual` tự điền).
- M3 là phần của Member 3: báo họ khi sửa.

## Việc còn mở
- Báo M3 học phiên mới: `data_agent/model_client.py` gọi `POST /api/v1/continual/retrain` sau khi publish (xem mục Giao diện); cần server M3 đang chạy, không có thì chỉ cảnh báo.
- Vòng nhãn M1→M3 không hoạt động (`register_prediction` không được gọi, M3 không có `/api/v1/continual/labels`); thừa vì M3 lấy nhãn từ database.
- Bảng `forecast_history` đã lưu lịch sử (`data_agent/forecast_history.py`); web chưa hiển thị (đề xuất: `GET /api/v1/history`, dấu trên biểu đồ + bảng dưới biểu đồ).
- Câu trả lời Agent không nêu chiều tác động của concept; hai giao diện (Streamlit và trang web) chưa thống nhất; trang web chưa có khung chat Agent.
- Báo cáo `docs/bao_cao/input.md`: số trong `==...==` (đo XAI, guardrail, độ trễ) cần đo thật hoặc bỏ.
- Chưa từng chạy trên Linux; `docs/data-pipeline/README.md` nhắc CI nhưng repo không có workflow.

## Quy ước chung (AGENTS.md)
Feature `snake_case` tiếng Anh; **chỉ TimeSeriesSplit, không random k-fold**; concept mapping từ YAML, không hardcode; API FastAPI. Agent không được bịa số liệu — mọi con số/tin phải lấy từ tool.

## Tài liệu tham chiếu
**Mọi thay đổi của M1 phải ghi vào `docs/data-pipeline/CHANGELOG_M1.md`** (gì đổi → vì sao → ảnh hưởng M3).

Mọi tài liệu md nằm trong `docs/` (mục lục: `docs/README.md`); **không tạo thư mục docs hay README riêng trong module**. `docs/INSTALL.md` (cài đặt, chạy, tự chạy hằng ngày), `docs/data-pipeline/` (`README.md`, `data_catalog.md`, `m1_m2_collaboration_spec.md`, `CHANGELOG_M1.md`), `docs/ocl-xai/` (`README.md`, `XAI_INTEGRATION.md`, `feature_shortlist.md`), `docs/tong_quan/` (đề cương), `docs/kien_truc/` (kiến trúc, `sequence_*.puml`), `docs/bao_cao/` (quyển, hình, script vẽ), `docs/luu_tru/` (tài liệu cũ, chỉ để tra lịch sử).

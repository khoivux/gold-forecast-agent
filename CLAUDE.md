## graphify

Knowledge graph lives in `graphify-out/` (god nodes, communities, cross-file links).

- If `graphify-out/graph.json` exists, run `graphify query "<question>"` before any grep, search or source read. Include this rule in every code-exploring subagent prompt.
- Use `graphify path "<A>" "<B>"` for relationships and `graphify explain "<concept>"` for concepts. Open raw files only at locations the graph already found.
- For broad navigation, use `graphify-out/wiki/index.md` if it exists. Read `GRAPH_REPORT.md` only for architecture reviews or when the commands above aren't enough.
- After editing code, run `graphify update .` (AST-only, free).
- `graphify-out/` (and `.claude/`) is git-ignored: `graph.json` is rewritten in full on every build but never committed, so don't stage it or flag its size. Don't suggest skipping the rebuild or its hooks.

## Tổng quan dự án

**Đề tài (DATN, nhóm 3 người, MVP 8 tuần):** Hệ thống AI Agent dự đoán biến động giá vàng, ứng dụng Continual Learning và Context-Level XAI (SHAP → Market Concepts → giải thích ngôn ngữ tự nhiên, có bằng chứng, chống hallucination).

| Module | Người | Vai trò |
|---|---|---|
| `module-1/` | **Member 1 (user)** | Data pipeline, Feature Store, LangGraph Agent, FastAPI, Streamlit |
| `module-2/` | Member 2 | Model (XGBoost/LightGBM), TreeSHAP, Context Engine (`config/concepts.yaml`), Explanation Object |
| Member 3 | — | Drift monitoring, Continual Learning, Model Registry (chưa có code trong repo) |

Luồng: `Raw APIs → M1 Feature Store (parquet) → M2 model+SHAP+concepts → Explanation Object → M1 Agent → UI`; M1 đẩy nhãn đáo hạn 24h sang M3 (`POST /api/v1/continual/labels`).

## Module 1 (trọng tâm)

Chạy mọi lệnh từ `module-1/` bằng `.venv\Scripts\python.exe` (python hệ thống không có pandas) (`pytest.ini`: `testpaths=tests`, `pythonpath=.`). Test: `pytest` (`tests/test_features.py` đối chiếu snapshot M3, `test_leakage.py`, `test_pipeline_p0/p2.py`, `test_agent.py`).

### Cấu trúc
- `data_agent/` — `collector.py` (yfinance, FRED + dự phòng U.S. Treasury, NY Fed EFFR, SPDR GLD, CFTC, GPR, CPI vintage, lịch sự kiện), `cleaner.py` (căn chỉnh giống M3), `quality.py`, `storage.py` (SQLite), `scheduler.py` (00:30 NY, T3–T7), `labels.py` (nhãn log return → M3), `config.py` (`PANEL_SOURCES` = lag từng chuỗi, `SOURCE_MAX_STALE_DAYS`, `M3_EXPORT_DIR`)
- `features/` — `formulas.py` (21 công thức chép nguyên từ `module-3/final`, **không sửa**; danh sách ở `config/concepts.yaml`), `builder.py` (`build_feature_matrix`, `rebuild_feature_store`), `export.py` (`features_daily.csv` + `gold_daily.csv` cho M3)
- `agent/` — `graph.py` (StateGraph: `intent_analyzer` → `gather` (MARKET_DATA/EXPLAIN_PREDICTION/DRIFT) → `synthesizer`), `state.py` (`AgentState`), `tools.py`, `prompts.py` (guardrails)
- `scripts/` — `backfill.py` (tải lịch sử + dựng Feature Store + file M3), `export_for_m3.py`, `ingest_gdelt_events.py` (chỉ lưu thô)
- `api/main.py` (FastAPI), `frontend/app.py` (Streamlit 2 cột: nến + concept ranking | chat Agent)
- Dữ liệu: PostgreSQL khi `.env` có `DATABASE_URL` (server portable, bật bằng `module-1/scripts/postgres.ps1`), không thì SQLite `data/raw/market_quotes_raw.sqlite`; cùng tên bảng (raw_market_quotes, raw_macro gồm cả `effr`/`gld_tonnes`/`cftc_net`, raw_gpr, gdelt_events_daily; bảng `features_daily` = bản sao Feature Store, thay cả bảng mỗi lần publish; bảng `news_evidence`, `kg_nodes`, `kg_edges` cũ còn sót, không dùng), `data/processed/features_point_in_time.{parquet,csv}`, `data/processed/m3/`

### Agent (`agent/`: đa intent → gather → synthesizer; LLM tuỳ chọn qua `ANTHROPIC_API_KEY` + `guardrails.py` kiểm số/trích dẫn) — tools (`agent/tools.py`, hiện 5)
`get_latest_market_data`, `get_xai_explanation` (M2 `POST /api/v1/xai/explain`), `get_gold_prediction` (M2), `check_drift_status` (M3 `GET /api/v1/continual/drift-status`), `trigger_retrain_task` (M3 `POST /api/v1/continual/retrain`). (`get_top_news` và Knowledge Graph — `query_knowledge_graph`, `get_kg_visualization` — đã bỏ 2026-11-27.)

### Nguyên tắc dữ liệu (bắt buộc)
- **Zero data leakage / point-in-time**: mọi chuỗi trừ giá vàng lùi ≥ 1 ngày (CFTC 7), GPR gộp max cuối tuần; **chỉ ffill, KHÔNG bfill**; nguồn quá hạn bị Quality Gate chặn (7 ngày, GPR 14, CFTC 16); `test_leakage.py` và `test_features.py` phải pass 100%.
- Tần suất **daily** (1 dòng = 1 phiên, horizon ≈ 24h); hourly không khả thi do nguồn macro/GPR chỉ daily.
- Bộ feature **đóng băng theo Module 3**: không thêm/bớt/sửa công thức ở M1 khi M3 chưa đổi.
- Nguồn miễn phí: yfinance (GC=F, SI=F, DX-Y.NYB, CL=F, ^GSPC; VIX/GLD chỉ lưu thô), FRED, U.S. Treasury, NY Fed, GPR Index, SPDR GLD archive, CFTC COT. **Không kéo bài báo.**

### Feature Store
- **21 feature của Module 3** (10 concept, chốt 2026-11-27), thay bộ 39 cũ. Cột: `date`, `timestamp`, `gold_price`, 21 feature, `target_return` = ln(P_{t+1}/P_t); từ 18/02/2003. Danh sách cột train: `features_manifest.json` (`model_features`).
- Bàn giao M3: `module-3/final` đọc (chỉ đọc) bảng `features_daily` trong database của M1 (`final.experiment.data.read_live`); M1 vẫn xuất `data/processed/m3/*.csv` nhưng M3 không đọc nữa.
- **Vấn đề đã biết (kế thừa từ M3):** `silver_ret_5` ~ `gold_silver_ratio_chg_5` |r| ≈ 0,87.
- Ngoài phạm vi, chưa làm: Agent đọc `forecast_latest.json` của M3; M2 chưa chuyển sang 21 feature.

### Hợp đồng liên module (`module-1/m1_m2_collaboration_spec.md`)
- M1→M2: parquet Feature Store (21 feature; M2 cần sửa `concepts.yaml` và train lại).
- M2→M1: Explanation Object JSON (`contract_version`, `prediction`, `contexts[{name, score, strength, contributing_features, evidence}]`, `uncertainty`, `disclaimer`).
- M1→M3: bảng SQLite `features_daily`; đẩy nhãn thực tế (log return), đọc drift status, trigger retrain (API ở `module-3/final/experiment/api.py`, chưa nối thử với Agent của M1).

### Quy ước chung (AGENTS.md)
Feature `snake_case` tiếng Anh; CSV/Parquet với cột thời gian + target; **chỉ TimeSeriesSplit, không random k-fold**; concept mapping từ YAML, không hardcode; DB dùng SQLAlchemy ORM (phía M2); API FastAPI. Agent không được bịa số liệu — mọi con số/tin phải lấy từ tool.

### Tài liệu tham chiếu
**Mọi thay đổi của M1 phải ghi vào `module-1/docs/CHANGELOG_M1.md`** (gì đổi → vì sao → ảnh hưởng M2/M3). Kế hoạch cải tiến P0–P3 đã hoàn thành (xem changelog). Việc còn lại: chốt với M3 cách đọc file bàn giao và nguồn dự báo cho Agent; xem các phiên GC=F lệch GLD.

`module-1/docs/`: `data_catalog.md` (nguồn, bảng SQLite, 21 feature + công thức, quy tắc chống rò rỉ — hiện trạng), `m1_m2_collaboration_spec.md` (hợp đồng liên module), `CHANGELOG_M1.md`; `archive/` = đặc tả, kế hoạch 8 tuần, hướng dẫn nguồn, biên bản chốt feature cũ (lịch sử, không cập nhật). `module-2/`: `CONCEPT.md` (kiến trúc + changelog M2; **thêm dòng changelog khi M1 đổi thứ ảnh hưởng M2**), `flow_M2_.md`, `m1_m2_full_analysis.md`. `docs/`: đề cương, kiến trúc hệ thống, kế hoạch, ước lượng.

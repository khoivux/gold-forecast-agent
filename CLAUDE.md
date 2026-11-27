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

Branch hiện tại: `feat/module-1`. Chạy mọi lệnh từ `module-1/` bằng `.venv\Scripts\python.exe` (python hệ thống không có pandas) (`pytest.ini`: `testpaths=tests`, `pythonpath=.`). Test: `pytest` (`tests/test_leakage.py`, `tests/test_knowledge_graph.py`).

### Cấu trúc
- `data_agent/` — `collector.py` (yfinance, fredapi, GPR, CPI vintage, lịch sự kiện), `cleaner.py`, `quality.py`, `storage.py` (SQLite), `scheduler.py` (APScheduler, cron `30 17 * * 1-5` giờ NY), `labels.py` (nhãn 24h → M3), `config.py` (đường dẫn, hằng số, `FFILL_LIMIT=3`, `GPR_LAG_DAYS=1`, `.env`: `FRED_API_KEY`)
- `features/` — `builder.py` (`build_feature_matrix`, `rebuild_feature_store`), `gold_features.py`, `macro_features.py`, `sentiment_features.py` (GPR + GDELT Events/EPU tuỳ chọn)
- `agent/` — `graph.py` (StateGraph: `intent_analyzer` → `gather` (MARKET_DATA/EXPLAIN_PREDICTION/DRIFT) → `synthesizer`), `state.py` (`AgentState`), `tools.py`, `prompts.py` (guardrails)
- `scripts/` — `backfill.py` (tải lịch sử + dựng Feature Store)
- `api/main.py` (FastAPI), `frontend/app.py` (Streamlit 2 cột: nến + concept ranking | chat Agent)
- Dữ liệu: `data/raw/market_quotes_raw.sqlite` (raw_market_quotes, raw_macro, raw_gpr, gdelt_events_daily; bảng `news_evidence`, `kg_nodes`, `kg_edges` cũ còn sót, không dùng), `data/raw/csv/`, `data/processed/features_point_in_time.{parquet,csv}`

### Agent (`agent/`: đa intent → gather → synthesizer; LLM tuỳ chọn qua `ANTHROPIC_API_KEY` + `guardrails.py` kiểm số/trích dẫn) — tools (`agent/tools.py`, hiện 5)
`get_latest_market_data`, `get_xai_explanation` (M2 `POST /api/v1/xai/explain`), `get_gold_prediction` (M2), `check_drift_status` (M3 `GET /api/v1/continual/drift-status`), `trigger_retrain_task` (M3 `POST /api/v1/continual/retrain`). (`get_top_news` và Knowledge Graph — `query_knowledge_graph`, `get_kg_visualization` — đã bỏ 2026-11-27.)

### Nguyên tắc dữ liệu (bắt buộc)
- **Zero data leakage / point-in-time**: chốt phiên 17:00 New York; publication lag (CPI 45d, Fed funds 30d, GPR 1d, macro lag 1d); **`ffill(limit=3)`, KHÔNG bfill**; `test_leakage.py` phải pass 100%.
- Tần suất **daily** (1 dòng = 1 phiên, horizon ≈ 24h); hourly không khả thi do nguồn macro/GPR chỉ daily.
- Model dùng feature **dừng** (return/change/oscillator/ratio); cột mức thô `*_level` chỉ làm evidence, không train.
- Nguồn miễn phí: yfinance (GC=F, DX-Y.NYB, ^VIX, ^GSPC, CL=F, SI=F), FRED, GPR Index (Iacoviello), GDELT 1.0 Events daily (tuỳ chọn). **Không kéo bài báo** (đã bỏ `news_evidence`, FinBERT, lexicon).

### Feature Store
- Hiện (sau P2, 2026-10-24): **39 model features** (35 số + 4 lịch sự kiện) + 5 cột evidence `*_level`; 47 cột gồm `date`, `timestamp_utc`, `gold_close`, `target_return_next_24h`; ~5.95k dòng. Danh sách cột train lấy từ `data/processed/features_manifest.json`. Feature từ chỉ số dựng trên báo chí (`gdelt_*`, `epu_zscore`) là optional: bật bằng `USE_NEWS_FEATURES=true`. `vix_level` là model feature dù có hậu tố `_level`.
- **Quyết định chốt (`module-1/docs/archive/feature_decision_and_concepts_feasibility.md`)**: đã triển khai 35 model features (11 concept); giữ tên cột theo convention M1 (M2 sửa `concepts.yaml`); loại `social_buzz`, `momentum_1h/6h`, `macro_surprise`.
- **Vấn đề đã biết, chưa sửa (user quyết định hoãn):** `features/export.py` (`export_for_m2`, mặc định `include_evidence=True`) xuất kèm các cột evidence `*_level` (`dxy_level`, `sp500_level`, `oil_level`, `us10y_level`, `gold_sma_50_level`) và cột `date`. Quy ước của M2 (`module-2/CONCEPT.md`) coi mọi cột ngoài `timestamp`/`gold_price`/`target_return` là feature → các mức thô không dừng này sẽ lọt vào training, trái nguyên tắc "không dùng mức giá thô" (`docs/references/M1_tong_hop_tham_khao_cho_module1.md`, mục F). Hướng sửa khi làm: tách evidence ra file riêng, bỏ `date` khỏi cột feature, thêm test export không chứa `*_level`. Trong lúc chưa sửa, M2 nên lấy danh sách cột train từ `features_manifest.json` (`model_features`), không suy từ file export.
- Lệch quy ước cần xử lý khi export cho M2: M1 xuất `timestamp_utc`/`gold_close`/`target_return_next_24h`, quy ước chung (AGENTS.md, `module-2/CONCEPT.md`) là `timestamp`/`gold_price`/`target_return`.

### Hợp đồng liên module (`module-1/m1_m2_collaboration_spec.md`)
- M1→M2: parquet Feature Store. (`get_top_news()` đã bỏ 2026-11-27: `evidence` phía M2 lấy từ giá trị feature.)
- M2→M1: Explanation Object JSON (`contract_version`, `prediction`, `contexts[{name, score, strength, contributing_features, evidence}]`, `uncertainty`, `disclaimer`).
- M1↔M3: đẩy nhãn thực tế, đọc drift status, trigger retrain async + polling.

### Quy ước chung (AGENTS.md)
Feature `snake_case` tiếng Anh; CSV/Parquet với cột thời gian + target; **chỉ TimeSeriesSplit, không random k-fold**; concept mapping từ YAML, không hardcode; DB dùng SQLAlchemy ORM (phía M2); API FastAPI. Agent không được bịa số liệu — mọi con số/tin phải lấy từ tool.

### Tài liệu tham chiếu
**Mọi thay đổi của M1 phải ghi vào `module-1/docs/CHANGELOG_M1.md`** (gì đổi → vì sao → ảnh hưởng M2/M3). Kế hoạch cải tiến P0–P3 đã hoàn thành (xem changelog). Việc còn lại: bật/so sánh feature GDELT Events, xem 14 phiên GC=F lệch GLD.

`module-1/docs/`: `data_catalog.md` (nguồn, bảng SQLite, 39 feature + công thức, quy tắc chống rò rỉ — hiện trạng), `m1_m2_collaboration_spec.md` (hợp đồng liên module), `CHANGELOG_M1.md`; `archive/` = đặc tả, kế hoạch 8 tuần, hướng dẫn nguồn, biên bản chốt feature cũ (lịch sử, không cập nhật). `module-2/`: `CONCEPT.md` (kiến trúc + changelog M2; **thêm dòng changelog khi M1 đổi thứ ảnh hưởng M2**), `flow_M2_.md`, `m1_m2_full_analysis.md`. `docs/`: đề cương, kiến trúc hệ thống, kế hoạch, ước lượng.

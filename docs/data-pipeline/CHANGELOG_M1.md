# CHANGELOG — Module 1 (Data Pipeline + Agent)

> Ghi lại mọi thay đổi theo kế hoạch đánh giá & cải tiến M1. Mỗi mục: **gì đổi → vì sao → ảnh hưởng tới M2/M3**.
> Quy ước: thêm mục mới ở **đầu** danh sách; thay đổi ảnh hưởng M2 phải báo M2 và thêm dòng vào `module-2/CONCEPT.md` (Changelog).

---

## 2026-12-26 — Đổi tên thư mục và gom tài liệu

- **Gì đổi:** `module-1/` → `data-pipeline/`, `module-3/` → `ocl-xai/`; mọi tài liệu md chuyển vào `docs/` (mục lục `docs/README.md`), hai module không còn thư mục docs hay README riêng. Đường dẫn trong mã nguồn, cấu hình, lịch chạy và tài liệu đã sửa theo. Bỏ file log thử và bản trùng.
- **Vì sao:** tên thư mục nói rõ nội dung; tài liệu nằm một chỗ. Các mục cũ hơn trong file này giữ nguyên tên và đường dẫn tại thời điểm ghi.
- **Ảnh hưởng M3:** thư mục đổi tên nên phải kéo mã mới, chuyển `.venv`, `.env`, `data/` và dữ liệu không nằm trong git sang tên mới. Công thức feature, mô hình, API và cổng không đổi.

---

## 2026-12-26 — Lịch sử dự báo: 14 phiên gần nhất và dải ±1 độ lệch chuẩn

| Hạng mục | Thay đổi | File |
|---|---|---|
| Dữ liệu | Bỏ 734 trong 736 dòng `backfill` thêm ngày 25/12; giữ 16 và 17/12/2026 (thuộc 14 phiên gần nhất) và điền `ci_low`, `ci_high` cho hai dòng đó. Dòng `live`, `log_import` không đổi | bảng `forecast_history` |
| API | `/api/v1/forecast-history` thêm `error_std`, `band_low`, `band_high` | `api/main.py` |
| Web | Đường lịch sử chỉ hiện 14 phiên đã qua, thêm hai đường nét đứt ±1 độ lệch chuẩn | `frontend/web/index.html` |

- **Cách tính:** độ lệch chuẩn = nửa khoảng 95% / 1,96 = RMSE của 60 phiên đã biết kết quả trước ngày dự báo; không dùng sai số tương lai. Giá dự báo giữ nguyên, không cộng nhiễu.
- **Sao lưu:** `data/backup/forecast_history_backfill_20261226.csv` (đủ 736 dòng, không vào git).
- **Ngày của phiên kế tiếp:** `nextSession` trên web bỏ qua cả ngày COMEX nghỉ lễ (trước đây chỉ bỏ cuối tuần, nên sau 24/12 ghi nhầm 25/12 thay vì 28/12). Giá trị dự báo không đổi.
- **Ảnh hưởng M3:** không.

---

## 2026-12-25 — Bổ sung dự báo các phiên cũ vào `forecast_history` (chỉ dữ liệu, không đổi mã nguồn)

- **Gì đổi:** thêm 736 dòng `origin = 'backfill'` (phiên 02/01/2024 → 17/12/2026); 14 dòng đã có giữ nguyên.
- **Nguồn:** dự báo P1/P2/P3 mô hình đã đưa ra khi đi lần lượt từng phiên, lấy từ `forecast_state.pkl.gz` (chỉ đọc). Mỗi phiên được dự báo trước khi học nhãn của nó. Chỉ lấy từ 2024 vì bộ chuẩn hoá và P1 chốt trên 2003–2023.
- **Vì sao:** đường "Lịch sử dự báo" trên web chỉ có 12 phiên. Đây là dự báo tính lại, không phải dự báo phát ra đúng ngày đó; không có concept, lời giải thích và khoảng tin cậy.
- **Hoàn tác:** `DELETE FROM forecast_history WHERE origin = 'backfill'`.
- **Ảnh hưởng M3:** không.

---

## 2026-11-27 — Module 3 đọc feature từ database của M1

| Hạng mục | Thay đổi | File |
|---|---|---|
| Bên đọc | `forecast.py`, `forecast_xai.py` đọc bảng `features_daily` (chỉ đọc) thay cho CSV | `module-3/final/experiment/` |
| Lịch | `run_daily_update.bat` của M3 không tải dữ liệu nữa; phải chạy sau khi M1 cập nhật (từ 13:00 giờ VN) | `module-3/final/data_pipeline/` |

- **Ảnh hưởng M1:** bảng `features_daily` (cột `date`, `gold_price`, 21 feature, `target_return`, `built_at`) giờ là
  giao diện với M3; đổi tên cột hay tên bảng phải báo M3. File CSV trong `M3_EXPORT_DIR` vẫn xuất nhưng M3 không đọc.

---

## 2026-11-27 — Lưu feature vào SQLite cạnh dữ liệu thô

| Hạng mục | Thay đổi | File |
|---|---|---|
| Bảng mới | `features_daily` (khoá `date`): `timestamp`, `gold_price`, 21 feature, `target_return`, `built_at`; cùng nội dung với parquet | `data_agent/storage.py` (`replace_features`, `read_features`) |
| Ghi | Mỗi lần publish thay cả bảng trong một giao dịch; Quality Gate fail thì bảng cũ giữ nguyên | `features/builder.py` (`write_feature_store`) |
| Test | Khớp parquet, thay cả bảng, ghi lỗi giữa chừng không mất bản cũ | `tests/test_pipeline_p2.py` |

- **Vì sao:** một database chứa cả dữ liệu thô và feature; bên đọc không bao giờ thấy bảng ghi dở.
- **Giữ nguyên:** parquet, CSV, manifest, `versions/` và file bàn giao M3; Agent, API, UI vẫn đọc parquet. Lịch sử phiên bản chỉ có ở `versions/`, bảng SQLite chỉ giữ bản mới nhất.
- **Kiểm chứng:** nạp bảng từ parquet hiện có vào database thật: 5.970 dòng, ngày và giá trị khớp; các bảng khác không đổi số dòng. 55 test pass.
- **Ảnh hưởng M2/M3:** không bắt buộc đổi gì; có thể đọc thêm từ bảng `features_daily`.

---

## 2026-11-27 — Thay 39 feature bằng bộ 21 feature của Module 3

| Hạng mục | Thay đổi | File |
|---|---|---|
| Nguồn mới | NY Fed EFFR, tấn vàng GLD (SPDR), vị thế đầu cơ CFTC; ghi vào `raw_macro` (`effr`, `gld_tonnes`, `cftc_net`) | `data_agent/collector.py`, `config.py` |
| Dự phòng | `DGS2`, `DFII10`, `T10YIE` lấy từ U.S. Treasury khi FRED lỗi; FRED có timeout 30s; mỗi chuỗi độc lập | `collector.py` |
| Giá chưa chốt | Bỏ nến Yahoo của ngày hiện tại ở New York; scheduler chuyển sang **00:30 NY, thứ Ba–thứ Bảy** | `collector.py`, `scheduler.py` |
| Căn chỉnh | Viết lại theo M3: lịch phiên vàng (bỏ 4 phiên), mọi chuỗi trừ vàng lùi 1 ngày (CFTC 7), GPR gộp max cuối tuần, ffill không giới hạn | `data_agent/cleaner.py` |
| Feature | 21 công thức chép nguyên từ M3 + `config/concepts.yaml`; **xoá** `gold_features.py`, `macro_features.py`, `sentiment_features.py`, `calendar_features.py` | `features/` |
| Feature Store | Cột `date`, `timestamp`, `gold_price`, 21 feature, `target_return` (**log return**); bỏ cột `*_level`; từ 18/02/2003 | `features/builder.py` |
| Bàn giao M3 | `features_daily.csv` + `gold_daily.csv` trong `M3_EXPORT_DIR` (mặc định `data/processed/m3/`); `scripts/export_for_m3.py`; **xoá** `export_for_m2` | `features/export.py` |
| Quality Gate | Chặn khi thiếu nguồn, còn NaN, `vol_20` ≤ 0, \|`ret_1`\| > 0,20, nguồn quá hạn (7 ngày; GPR 14; CFTC 16) | `data_agent/quality.py` |
| Nhãn đáo hạn | `actual_return` = ln(close/base) | `data_agent/labels.py` |
| Agent/API/UI | Đổi khoá số liệu; ô VIX thay bằng lãi suất thực; mock dùng tên concept mới | `agent/`, `frontend/app.py`, `api/main.py` |
| Test | Viết lại: đối chiếu snapshot M3, chống nhìn trước, kiểm theo thời điểm công bố, parser nguồn, gate, export | `tests/` |
| Phụ thuộc | Thêm `PyYAML` | `requirements.txt` |

- **Vì sao:** nhóm chốt dùng bộ 21 feature của M3; M1 cấp feature cho M3. Cách căn chỉnh mới đồng thời gỡ nghi vấn rò rỉ do dùng DXY/VIX/S&P cùng ngày (chốt sau giá vàng).
- **Kiểm chứng:** backfill 27/11/2026 đạt gate; 5.970 phiên đến 25/11. So với snapshot M3 06/11 trên 5.957 phiên: 19/21 feature và nhãn khớp 100%, `gpr_ratio_30` 99,5%, `gpr_threat_minus_act` 98,9% (GPR được nguồn tính lại). Code `Dataset.from_frame` của M3 (`origin/feat/module-3`) nạp được file M1 xuất. 53 test pass.
- **Ảnh hưởng M2:** Feature Store đổi hoàn toàn (39 cột cũ không còn), nhãn đổi sang log return — cần sửa `concepts.yaml`, bỏ `create_target_variable` (dịch 24 dòng) và train lại.
- **Ảnh hưởng M3:** đọc file ở `data/processed/m3/` hoặc đặt `M3_EXPORT_DIR` sang `module-3/final/data/processed` (khi đó tắt `update_daily` của M3).
- **Chưa làm:** Agent đọc `forecast_latest.json` của M3; bỏ endpoint nhãn/retrain. Các nguồn cũ (VIX, CPI, lịch sự kiện, GDELT) vẫn kéo nhưng không sinh feature.
- **Bản cũ:** `data/processed/archive/features_39_before_m3set.parquet`; DB trước khi chạy: `data/raw/market_quotes_raw.before_m3set.sqlite` (không vào git).

---

## 2026-11-27 — Gọn tài liệu `docs/`

- **Gì đổi:** `docs/` còn 3 file đang dùng: `data_catalog.md` (**viết lại** theo code: 24 nguồn, bảng SQLite, 39 feature kèm công thức và dạng dừng/mức, cột evidence, feature tuỳ chọn, quy tắc chống rò rỉ), `m1_m2_collaboration_spec.md` (sửa phần M1: bỏ tin tức, FinBERT, Knowledge Graph, partition parquet; giao diện 3 nay là "evidence lấy từ giá trị feature"), `CHANGELOG_M1.md`. Chuyển vào `docs/archive/` (kèm `archive/README.md`): `module1_specification.md`, `module1_8week_plan.md`, `data_sources_guide.md`, `feature_decision_and_concepts_feasibility.md`.
- **Vì sao:** 4 file thiết kế ban đầu (~240 KB) trùng nhau và lệch code (tin tức, KG, 8 tool, GPR lag 1 tháng, partition theo tháng...).
- **Ảnh hưởng:** sửa đường dẫn trong `CLAUDE.md`, `module-1/README.md`, `docs/README.md`, skill `m1-crawl-data`. **M2/M3:** hợp đồng `m1_m2_collaboration_spec.md` đổi ở phần M1 — nên báo nhóm xem lại.

---

## 2026-11-27 — Bỏ Knowledge Graph và Evidence Store

- **Gì đổi:** xoá package `knowledge_graph/` (schema, graph_store, builder, query), `scripts/sync_knowledge_graph.py`, `features/evidence_store.py`, `tests/test_knowledge_graph.py`; bỏ schema `kg_nodes`/`kg_edges` trong `data_agent/storage.py`; Agent bỏ tool `query_knowledge_graph`, `get_kg_visualization` (7 → **5 tools**), khoá `kg_evidence` trong state/guardrail và khối hiển thị KG trong template; bỏ test `resolve_concept`.
- **Vì sao:** sau khi bỏ tin tức, KG chỉ chép lại 5 chỉ số của 30 phiên từ Feature Store (chạy tay, scheduler không gọi), trùng với `market_snapshot` Agent đã có; tool visualization không ai gọi; bảng ánh xạ concept viết cứng trái quy ước "concept mapping từ YAML" (AGENTS.md).
- **Chưa làm:** bảng `kg_nodes` (196 nút) và `kg_edges` còn trong SQLite, code không còn đọc/ghi — xoá là bước không hoàn tác được, cần quyết định riêng.
- **Ảnh hưởng:** Agent giải thích bằng Explanation Object của M2 + số liệu Feature Store. Không ảnh hưởng Feature Store, M2, M3. **Báo nhóm:** KG có trong đặc tả/kế hoạch M1 (`module1_specification.md` §3.5) — phần báo cáo đồ án cần cập nhật.

---

## 2026-11-27 — Bỏ `news_evidence` (tin tức báo chí) và các phần liên quan

- **Gì đổi:**
  | Nhóm | Đã bỏ | File |
  |---|---|---|
  | Thu thập | `fetch_gdelt_news`, `NEWS_TOPICS`, `assign_session_date`, tham số `with_news_days`; bước kéo tin trong scheduler; `--news-days` của backfill | `data_agent/collector.py`, `scheduler.py`, `scripts/backfill.py` |
  | Feature | FinBERT (`get_finbert_pipeline`), `CONFLICT_LEXICON`, `headline_conflict_score`, `headline_sentiment`; feature `russia_us_conflict_intensity`, `news_sentiment_mean`, `news_volume` | `features/sentiment_features.py` |
  | Lưu trữ | Schema bảng `news_evidence` (+2 index), bỏ khỏi `RAW_TABLES` | `data_agent/storage.py` |
  | Evidence | `save_news_evidence`, `get_top_news` (còn `get_kg_evidence`) | `features/evidence_store.py` |
  | Agent | Tool `get_top_news` (8 → 7 tools), intent `NEWS`, `news_node`, khoá `evidence_news`; prompt cấm trích dẫn/bịa tin | `agent/tools.py`, `graph.py`, `state.py`, `guardrails.py`, `prompts.py` |
  | API/UI | `GET /api/v1/evidence/top-news`; khối "📰 Evidence" trên Streamlit | `api/main.py`, `frontend/app.py` |
  | Knowledge Graph | `KNOWN_ENTITIES`, `_extract_entities`, `ingest_article`, `ingest_news_dataframe`; `explain_concept_for_date` chỉ trả `metrics` (lọc theo concept), không còn `evidence_events`; sync KG bỏ bước nạp bài báo | `knowledge_graph/builder.py`, `query.py`, `scripts/sync_knowledge_graph.py` |
  | Cấu hình | `NEWSAPI_KEY` (config, `.env.example`); `gdeltdoc` khỏi `requirements.txt` | |
  | Test | Bỏ test `assign_session_date`, fixture `no_news`, test nạp bài báo vào KG; thêm test KG lọc chỉ số theo concept và template hiển thị chỉ số KG | `tests/` |
- **Giữ lại:** GPR (`geopolitical_risk_score`, `gpr_threat_score`, `gpr_act_score`), GDELT Events daily (`gdelt_events_daily`, feature `gdelt_*`) và EPU (`epu_zscore`) sau cờ `USE_NEWS_FEATURES` — đây là chỉ số dựng sẵn, không phải bài báo M1 tự kéo.
- **Chưa làm (cần quyết định riêng vì không hoàn tác được):** bảng `news_evidence` (4 dòng) và các nút Event/Entity cũ trong `kg_nodes`/`kg_edges` vẫn còn trong SQLite; code không còn đọc/ghi chúng. `requirements.lock.txt` vẫn có `gdeltdoc`, `transformers`, `torch` — cần tạo lại lock sau khi gỡ khỏi `.venv`.
- **Vì sao:** nhóm quyết định không kéo dữ liệu tin tức nữa (chỉ 4 bài, không có lịch sử, chấm điểm từ khoá chưa kiểm chứng).
- **Ảnh hưởng:** 39 model feature **không đổi** (feature tin tức vốn đang tắt). **M2:** hợp đồng `get_top_news()` (giao diện 3 trong `m1_m2_collaboration_spec.md`) đã bỏ — trường `evidence` của Context Object phải lấy từ giá trị feature; `concepts.yaml` đang tham chiếu `news_volume`, `conflict_intensity` cần được M2 gỡ. **M3:** không ảnh hưởng.

---

## 2026-10-25 — Tổng hợp tài liệu tham khảo (chỉ tài liệu, không đổi code/dữ liệu)

- Thêm `docs/references/M1_tong_hop_tham_khao_cho_module1.md`: tóm tắt 10 bài về dự báo giá vàng, đối chiếu nguồn dữ liệu/feature/cách xử lý với M1 và đề xuất việc tiếp theo (bộ fold đánh giá chung, lag return, volatility 5/10 ngày, nhãn hướng vùng chết ±0,3%, khối lượng GLD, PPI/thất nghiệp/GDP qua ALFRED). Chưa triển khai mục nào.

---

## 2026-10-24 — P3: Agent, CI, tài liệu

| Hạng mục | Thay đổi | File |
|---|---|---|
| Agent đa intent | Một câu hỏi có thể kích hoạt nhiều intent (dự báo + tin tức + drift...). Graph: `intent_analyzer → gather → synthesizer`; `gather` cô lập lỗi từng tool (lỗi ghi vào `errors` và hiện trong câu trả lời) | `agent/graph.py`, `agent/state.py` |
| LLM + guardrail | `agent/llm.py` gọi Claude Messages API qua httpx (cần `ANTHROPIC_API_KEY`; model `LLM_MODEL`, mặc định `claude-haiku-5-5`; tắt bằng `USE_LLM_SYNTH=false`). Câu trả lời LLM phải qua `agent/guardrails.py`: mọi số phải có trong dữ liệu tool (kể cả dạng %), tiêu đề trích dẫn phải là headline thật; vi phạm → dùng template. Luôn có disclaimer; dữ liệu `is_mock` phải được nêu rõ | `agent/llm.py`, `agent/guardrails.py`, `agent/prompts.py` |
| CI | GitHub Actions `m1-ci.yml`: `ruff check` (lỗi cú pháp/pyflakes) + `pytest` (offline). `ruff.toml`, `requirements-dev.txt`, `requirements.lock.txt` (pip freeze của `.venv`) | `.github/workflows/`, `module-1/` |
| Tài liệu | `README.md` (8 tools, 39 feature, script mới), `data_catalog.md` (khối cập nhật đầu file: 39 feature, 4 bài báo thật, bảng mới) | `module-1/` |
| Test | `tests/test_agent.py` (đa intent, cô lập lỗi, guardrail, fallback LLM, cờ mock) | `tests/` |

---

## 2026-10-24 — P2: lịch sử tin tức, tái lập, lịch sự kiện

| Hạng mục | Thay đổi | File |
|---|---|---|
| CPI theo ngày công bố thật | `fetch_cpi_vintage()` lấy bản công bố ĐẦU TIÊN từ ALFRED (bảng `raw_macro_vintage`, 956 quan sát); cleaner dùng `realtime_start` làm ngày khả dụng thay cho lag 45d (quan sát chưa có trong vintage vẫn dùng lag dự phòng) | `data_agent/collector.py`, `cleaner.py` |
| Lịch sự kiện | Bảng `event_calendar`: CPI (release 10) và NFP (release 50) từ FRED `release/dates` (gồm lịch tương lai), FOMC parse từ trang lịch của Fed (2003-2027, 8 kỳ họp/năm; họp bất thường bị loại có chủ đích). Feature mới: `is_fomc_day`, `is_cpi_day`, `is_nfp_day`, `days_to_next_event` (cắt 30 ngày; NaN khi ngoài phạm vi lịch) | `collector.py`, `cleaner.py`, `features/calendar_features.py` |
| Audit nạp dữ liệu | Cột `ingested_at` cho các bảng raw (migration tự động) + bảng `ingest_log` (nguồn, số dòng, ok, lỗi) ghi mỗi lần chạy | `data_agent/storage.py` |
| Manifest & phiên bản | Mỗi lần ghi Feature Store sinh `data/processed/features_manifest.json` (hash nội dung, git sha, số dòng, danh sách model feature/evidence, null ratio, kết quả quality) và bản `versions/features_<ngày>_<hash>.parquet` (giữ 10 bản) | `features/builder.py` |
| Đối chiếu vàng | Thêm `GLD` vào `raw_market_quotes`; `cross_check_gold()` cảnh báo (không chặn) khi lợi suất GC=F lệch GLD >3%. Hiện có **14 phiên lệch** (gần nhất 2026-06-11) — nên xem lại nghi roll-gap | `config.py`, `quality.py` |
| Tin tức lịch sử (optional) | `scripts/ingest_gdelt_events.py` nạp GDELT 1.0 Events daily (zip ~3,5MB/ngày, có resume) → `gdelt_events_daily` (tone, Goldstein, tỷ trọng xung đột, xung đột Nga-Mỹ). Chỉ vào feature khi `USE_NEWS_FEATURES=true` (`gdelt_*`), lag 1 ngày để không lọt tin sau 17:00 NY. Đợt nạp 2018→nay (~3.200 ngày, ~3 giờ) chạy nền, log: `logs/gdelt_events_ingest.log` | `data_agent/gdelt_events.py`, `scripts/` |
| Export cho M2 | `features/export.py` + `python -m scripts.export_for_m2` → `features_for_m2.parquet` với tên cột theo AGENTS.md (`timestamp`, `gold_price`, `target_return`); nội bộ M1 giữ tên cũ | `features/export.py` |
| Test | `tests/test_pipeline_p2.py` (parse FOMC, cờ lịch, CPI vintage, GDELT summary, ingest_log, manifest, export) | `tests/` |

### Ảnh hưởng M2
- Parquet nay có **39 model feature** (thêm 4 feature lịch) — `concepts.yaml` cần ánh xạ các feature mới (vd. nhóm "Event Risk" cho `is_*_day`, `days_to_next_event`).
- Dùng `features_manifest.json` (`model_features`) làm danh sách cột train thay vì suy từ hậu tố tên cột.

---

## 2026-10-24 — P1: nguồn dữ liệu mới + bộ feature Tier 2 (35 model features)

### Nguồn dữ liệu mới (FRED, đã kiểm chứng tải được qua `fredapi`)
| Series | Cột trong `raw_macro` | Lag | Dùng cho |
|---|---|---|---|
| `DFF` | `dff` | 1d | `fed_funds_rate` (daily, thay FEDFUNDS tháng; FEDFUNDS vẫn được thu thập làm fallback) |
| `BAA10Y` | `credit_spread_baa10y` | 1d | Financial Stress |
| `STLFSI4` | `financial_stress_index` | 7d (weekly, stale tối đa 21d) | Financial Stress |
| `GVZCLS` | `gvz` | 1d | `gvz_change_24h` (biến động kỳ vọng của vàng, từ 2008-06) |
| `DTWEXBGS` | `usd_broad` | 1d | `usd_broad_return_24h` (USD rộng, không roll hợp đồng như DXY, từ 2006) |
| `T5YIFR` | `t5yifr` | 1d | `t5yifr_change_5d` (kỳ vọng lạm phát 5y5y) |
| `USEPUINDXD` | `epu_daily` | 1d | `epu_zscore` (**optional**, xem bên dưới) |

`raw_macro` đã được nạp lại (64.777 dòng, đến 2026-10-22). Giá thị trường (`raw_market_quotes`) vẫn dừng ở 2026-10-05 → cần `python -m scripts.backfill` để cập nhật.

### Feature mới (Tier 2 theo `feature_decision_and_concepts_feasibility.md`)
- Giá vàng: `gold_momentum_20d`, `gold_dist_sma_20`, `gold_dist_sma_50`, `gold_sma_20_50_spread`, `gold_bb_width_20`, `gold_atr_14_pct` (cleaner nay giữ `gold_high/low`).
- Thị trường: `vix_level`.
- Vĩ mô: `breakeven_10y`, `us02y_change_5d`, `credit_spread_baa10y`, `financial_stress_index`, `t5yifr_change_5d`, `usd_broad_return_24h`, `gvz_change_24h`.
- GPR: `gpr_threat_score`, `gpr_act_score` (expanding min-max, cùng cách với `geopolitical_risk_score`; cleaner nay đọc cả `gprd_threat/gprd_act`).
- Cột evidence (không train): `dxy_level`, `sp500_level`, `oil_level`, `us10y_level`, `gold_sma_50_level`.
- Kết quả: Feature Store **5.938 dòng × 43 cột = 35 model features + 6 cột `*_level` + `timestamp_utc`, `gold_close`, `target_return_next_24h`**. Bản cũ (22 feature) lưu ở `data/processed/archive/features_point_in_time_p0_22feat.{parquet,csv}`. `write_feature_store` nay ghi thêm CSV cùng nội dung.

### Tin tức = optional
- Cờ `USE_NEWS_FEATURES` (`.env`, mặc định **false**). Khi tắt, ma trận **không có** `news_sentiment_mean`, `news_volume`, `russia_us_conflict_intensity`, `epu_zscore`; bật lại thì các cột này xuất hiện. Lý do: `news_evidence` chỉ có 4 dòng nên 3 cột tin tức gần như hằng số 0. Evidence cho XAI/Agent (`get_top_news`, KG) không bị ảnh hưởng.
- ⚠️ **Ảnh hưởng M2:** 3 cột tin tức bị bỏ khỏi parquet mặc định; `concepts.yaml` của M2 phải bỏ/đánh dấu optional các feature này.

### Lưu ý cho M2
1. **`vix_level` là model feature** (đã quyết định ở tài liệu chốt feature) nhưng có hậu tố `_level`; nếu M2 loại mọi cột `*_level` theo rule hậu tố thì sẽ mất feature này → dùng danh sách loại trừ tường minh (`dxy_level, sp500_level, oil_level, us10y_level, gold_sma_50_level`).
2. Lịch sử bắt đầu muộn nên có NaN ở đầu chuỗi: `gvz_change_24h` (~22%), `usd_broad_return_24h` (~12%), `cpi_yoy_latest` (4,3%). Mô hình cây xử lý được NaN; Quality Gate chỉ xét 1.000 phiên gần nhất cho tỷ lệ thiếu.
3. `gold_volatility_30d`/`dxy_volatility_14d` đã đổi cửa sổ (xem P0) → giá trị khác bản cũ.

### Chưa làm trong P1
- Chuỗi giá vàng spot/GLD để đối chiếu roll-gap `GC=F`; ALFRED (CPI vintage thật); event calendar FOMC/CPI/NFP. (Chuyển sang đợt sau.)

---

## 2026-10-24 — P0: sửa đúng / độ tin cậy

| Hạng mục | Thay đổi | File |
|---|---|---|
| Tên ≠ cửa sổ | `gold_volatility_30d` rolling 21→**30**; `dxy_volatility_14d` rolling 10→**14** (giữ tên cột, giá trị đổi) | `features/gold_features.py` |
| Macro "đứng" vô hạn | `merge_asof(..., tolerance)`; quá hạn → NaN. Hạn: daily 7d, `fed_funds_rate` 45d, `cpi` 60d, STLFSI4 21d (`config.SERIES_MAX_STALE_DAYS`, `DEFAULT_MAX_STALE_DAYS`) | `data_agent/cleaner.py`, `config.py` |
| Gate sau khi publish | `check_features()` + `QualityGateError`: kiểm tỷ lệ thiếu (1.000 phiên gần nhất), inf, trùng/ngược ngày, thiếu dữ liệu ở phiên mới nhất (`LATEST_ROW_REQUIRED`), vàng nhảy >20%/phiên (nghi roll-gap). `rebuild_feature_store(enforce_gate=True)` **không ghi đè** parquet cũ nếu fail | `data_agent/quality.py`, `features/builder.py` |
| Một nguồn lỗi hỏng cả lần chạy | `collect_all_with_errors()` cô lập lỗi theo nguồn (market/FRED/GPR/news); scheduler & backfill dùng hàm này; `collect_all()` giữ chữ ký cũ | `data_agent/collector.py`, `scheduler.py`, `scripts/backfill.py` |
| Rò rỉ thời gian tin tức | `assign_session_date()`: tin đăng ≥17:00 NY thuộc phiên kế tiếp, cuối tuần → thứ Hai (trước đây gán cứng ngày cuối cửa sổ); chỉ nhận tin có phiên ≤ ngày đang crawl. `datetime.utcnow()` → `datetime.now(timezone.utc)` | `data_agent/collector.py`, `config.py` (`SESSION_CLOSE_HOUR`) |
| Nhãn M3 lệch target | Đáo hạn = 17:00 NY của **ngày làm việc kế tiếp** (`next_maturity_utc`), giá thực tế lấy đúng giá đóng cửa vàng của phiên đáo hạn từ `raw_market_quotes`; chưa có giá thì giữ lại cho lần sau. Tham số `latest_gold_close` giữ để tương thích nhưng không dùng | `data_agent/labels.py` |
| Mock bị coi như thật | `get_xai_explanation/check_drift_status/trigger_retrain_task` mock có `is_mock: true`; Agent in cảnh báo; Agent gửi hàng feature mới nhất cho M2 (`_latest_features_row`) | `agent/tools.py`, `agent/graph.py` |
| Lệch tên concept M2↔KG | `resolve_concept()` ánh xạ tên M2 ("USD Weakness", "Safe-Haven Demand", "Real Yield Pressure", "Energy Market"...) sang concept KG; kết quả có `concept_resolved` (False = không lọc theo concept) | `knowledge_graph/query.py` |
| Nuốt lỗi KG | `except: pass` → log exception | `features/evidence_store.py` |
| Test ghi vào DB thật | `tests/conftest.py` cô lập SQLite bằng thư mục tạm; `test_query_engine` tự tạo dữ liệu. Đã xoá 4 node + 6 edge rác do test cũ để lại (KG về 196 node / 321 edge) | `tests/` |
| Thiếu test causality | `tests/test_pipeline_p0.py`: causality toàn `build_feature_matrix`, tên↔cửa sổ, tolerance macro, Quality Gate, gate chặn ghi parquet, `assign_session_date`, `next_maturity_utc`, `resolve_concept` | `tests/` |

### Ảnh hưởng M3
Nhãn đáo hạn theo **phiên** (thứ Sáu → thứ Hai), `y_true = close(phiên đáo hạn)/base_price - 1` — khớp `target_return_next_24h` dùng để train.

---

## Việc còn lại
- Xem xét 14 phiên GC=F lệch GLD (cảnh báo roll-gap) và quyết định có thay/hiệu chỉnh nguồn giá vàng chuẩn không.
- Khi GDELT Events nạp xong: bật `USE_NEWS_FEATURES=true`, rebuild, so sánh walk-forward có/không feature tin tức (feature tin tức mới ở trạng thái tuỳ chọn).
- Chưa cài `graphify` trên máy nên chưa chạy `graphify update .`.
- `data_catalog.md`: các bảng field chi tiết phía dưới khối cập nhật vẫn là bản 22 feature.

## 2026-12-03 — Hỗ trợ PostgreSQL

- **Gì đổi:** `data_agent/storage.py` dùng PostgreSQL khi có `DATABASE_URL`, không thì SQLite; thêm `has_table`, `scripts/migrate_to_postgres.py`, `scripts/postgres.ps1`; thêm `psycopg` vào requirements; test chạy được trên cả hai (`TEST_DATABASE_URL`).
- **Vì sao:** chuyển sang database server theo yêu cầu của dự án; cho phép module khác đọc qua kết nối thay vì file.
- **Ảnh hưởng M3:** đọc qua `final/m1_db.py` (lấy `DATABASE_URL` từ môi trường hoặc `module-1/.env`); cần cài `psycopg[binary]` trong venv của M3 nếu dùng PostgreSQL. `run_project.py` kiểm bảng qua M1.
- **Ảnh hưởng M2:** không (vẫn đọc parquet).

## 2026-12-03 — Tự chạy hằng ngày

- **Gì đổi:** `schedule.json` chọn cách hẹn giờ (`windows` / `python` / `off`), `scripts/daily.py`, `scripts/daily_task.ps1`; `data_agent.scheduler --once` trả mã thoát 1 khi thất bại.
- **Vì sao:** chạy trọn vòng không cần gõ lệnh; trước đây lỗi vẫn được báo là thành công.
- **Ảnh hưởng M3:** được gọi ngay sau M1; M1 lỗi thì M3 không chạy trong lần đó. `module-3/final/data_pipeline/run_daily_update.bat` không cần hẹn lịch nữa trên máy này.

## 2026-12-06 — Lưu lịch sử dự báo

- **Gì đổi:** bảng `forecast_history`, `data_agent/forecast_history.py`, bước 3 mới trong `run_project.py` (cũng chạy theo lịch hằng ngày); `config.M3_FORECAST_JSON`.
- **Vì sao:** `forecast_xai_latest.json` bị ghi đè mỗi lần chạy nên lời giải thích và dự báo các ngày cũ mất; cần dữ liệu cho màn hình lịch sử.
- **Ảnh hưởng M3:** không sửa code M3; M1 chỉ đọc `forecast_xai_latest.json` (cấu trúc hiện tại) và `forecast_log.csv`. M3 đổi tên trường thì `record_from_payload` phải đổi theo.
- **Ảnh hưởng M2:** không.

## 2026-12-06 — Trang web chuyển từ module-3 sang module-1

- **Gì đổi:** `module-3/final/web/` (trang `index.html`, `candles.py`) chuyển sang `module-1/frontend/web/` và `data_agent/candles.py`; `api/main.py` (cổng 8000) phục vụ trang, `/api/v1/candles` đọc nến từ database của M1, `/api/v1/dashboard` chuyển tiếp tới M3 (`config.MODEL_API_URL`, mặc định `M3_CONTINUAL_URL` hoặc `http://127.0.0.1:8001`). `run_project.py` bật cả hai máy chủ (`--port` 8000 web, `--model-port` 8001 mô hình). Test nến/trang chuyển từ `module-3/final/tests/test_xai.py` sang `tests/test_web.py`.
- **Vì sao:** M1 là Agent + gateway nên giao diện thuộc M1; M3 chỉ còn là dịch vụ mô hình, không còn đọc chéo database để vẽ nến.
- **Ảnh hưởng M3:** `final/experiment/api.py` bỏ route `/` và `/api/v1/candles`, `create_app(service)` không còn tham số `candles`, `--snapshot` không còn tác dụng với nến; xoá thư mục `final/web/`. **Cần báo Member 3.** API còn lại (xai, drift, retrain, dashboard) giữ nguyên.
- **Ảnh hưởng M2:** không.

## 2026-12-06 — Module-3 bỏ phần tải dữ liệu và tính feature

- **Gì đổi:** xoá `module-3/final/data_pipeline/` (tải nguồn, dựng `gold_daily`, `update_daily`, `run_daily_update.bat`, tạo snapshot) và `final/features/build_features.py`. Thêm `final/features/schema.py` (danh sách feature theo `concepts.yaml`, `TARGET`, `load_concepts`), `final/data_config.py` (`FINAL`, `load_config`) và `final/snapshot.py` (chỉ `load_snapshot`, kiểm tra SHA-256). `data.yaml` rút còn `start`, `snapshot`, `live_db`, `live_table`. `final/tests/test_features.py` chỉ còn kiểm tra hợp đồng feature.
- **Vì sao:** M1 là nơi duy nhất kéo dữ liệu và tính feature; bản của M3 trùng lặp và phải sửa song song.
- **Kiểm chứng:** test M3 65 đạt (1 bỏ qua); dự báo thật phiên 2026-12-04 giữ nguyên (log return −0,000165); test M1 79 đạt. Công thức, chống nhìn trước và nhãn nay chỉ do test M1 kiểm tra (đối chiếu snapshot 06/11, giữ nguyên).
- **Ảnh hưởng M3:** **cần báo Member 3.** Không còn `final.data_pipeline.*` và `final.features.build_features`; import đổi sang `final.snapshot`, `final.data_config`, `final.features.schema`. Chốt snapshot mới không còn lệnh trong M3.
- **Ảnh hưởng M2:** không (module-2 đã xoá).

## 2026-12-07 — M1 báo module-3 học phiên mới (phương án A)

- **Gì đổi:** `data_agent/model_client.py` (mới): sau khi publish Feature Store, `scheduler.session_eod_pipeline` gọi `POST /api/v1/continual/retrain` của M3 (`config.MODEL_API_URL`), đợi `SUCCESS`, rồi lưu `forecast_history`. Server M3 không chạy hoặc lỗi thì chỉ ghi cảnh báo, không làm hỏng lần chạy của M1. Tắt bằng `M3_RETRAIN_ON_UPDATE=0`. `tests/conftest.py` tắt cuộc gọi này trong test.
- **Vì sao:** M3 không tự biết có dữ liệu mới; trước đây chỉ `run_project.py` chạy M3 như lệnh riêng.
- **Ảnh hưởng M3:** **cần báo Member 3.** `ForecastService.refresh(force)` trả `(nội dung, đã tính lại)`; `POST /retrain` nhận `?force=true`, chưa có phiên mới (so ngày `as_of` với phiên cuối của `features_daily`) thì trả `skipped: true` và không học, không gọi LLM; thêm `forecast_xai.cache_is_current` và cờ `--force` cho lệnh `forecast_xai` (mặc định cũng bỏ qua khi chưa có phiên mới).
- **Ảnh hưởng M2:** không.

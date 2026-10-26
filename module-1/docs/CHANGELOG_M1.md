# CHANGELOG — Module 1 (Data Pipeline + Agent)

> Ghi lại mọi thay đổi theo kế hoạch đánh giá & cải tiến M1. Mỗi mục: **gì đổi → vì sao → ảnh hưởng tới M2/M3**.
> Quy ước: thêm mục mới ở **đầu** danh sách; thay đổi ảnh hưởng M2 phải báo M2 và thêm dòng vào `module-2/CONCEPT.md` (Changelog).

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

# Module-3: dự báo + XAI + LLM cho web (M1)

Module-2 bỏ phần model riêng (XGBoost/LightGBM + TreeSHAP). Phần XAI và concept mapping của module-2 được chuyển
vào `final/xai/` và áp lên mô hình demo của module-3 (SGD + P3, online + continual). Module-3 trả cho web đúng
hợp đồng Explanation Object v1.0 mà M1 đã dùng với M2.

```
web (M1) ──HTTP──► final/experiment/api.py
                     │  đọc forecast_xai_latest.json (ghi mỗi sáng) hoặc tính lại khi cần
                     ▼
               forecast.py: dự báo SGD + P3 (học online + continual trên dữ liệu hằng ngày)
                     ▼
               final/xai: attribution φ_i = w_i·x_i·σ20 → concept (concepts.yaml) → evidence
                     ▼
               final/xai/llm.py: Claude diễn giải (kiểm tra số liệu; lỗi / số lạ → template)
                     ▼
               dự báo + Explanation Object + natural_language → web
```

## File

| File | Việc | Nguồn ở module-2 |
|---|---|---|
| `final/xai/concepts.py` | đọc `final/config/concepts.yaml`, `validate_mapping` | `xai/concept_mapper.py` |
| `final/xai/attribution.py` | SHAP chính xác cho mô hình tuyến tính (đối chiếu `shap.LinearExplainer` nếu có) | `xai/shap_explainer.py` |
| `final/xai/context_engine.py` | gom φ theo concept, strength, so trọng số với `expected_sign` | `xai/context_engine.py` |
| `final/xai/evidence.py` | câu evidence từ template YAML (chọn theo dấu giá trị) | `xai/evidence.py` |
| `final/xai/explanation.py` | Explanation Object v1.0, độ bất định từ sai số 60 phiên gần nhất | `xai/explanation.py` |
| `final/xai/llm.py` | prompt, gọi Claude, kiểm tra số liệu, template dự phòng | `xai/llm_explanation.py` |
| `final/experiment/forecast_xai.py` | dự báo + XAI + LLM → `final/data/processed/forecast_xai_latest.json` | |
| `final/experiment/api.py` | FastAPI cho web | `api/xai_routes.py` |
| `final/tests/test_xai.py` | 11 test, không cần CapyMOA / mạng | |

Khác module-2: ngưỡng strength 0,20 / 0,10 (10 concept, thay cho 0,6 / 0,3); độ bất định từ sai số gần đây (mô hình
tuyến tính không có cây để đo phương sai); thêm `explanation_drift` (trọng số trái dấu lý thuyết); LLM là Claude
thay cho OpenAI.

## Chạy (từ `module-3/`, môi trường có CapyMOA + Java)

```
python -m final.experiment.forecast_xai --snapshot   # thử trên snapshot luận văn
python -m final.experiment.forecast_xai              # dữ liệu sống từ database module-1 (run_daily_update.bat tự chạy bước này)
python -m final.experiment.api                       # http://127.0.0.1:8001/docs
```

LLM: đặt `ANTHROPIC_API_KEY` (tuỳ chọn `LLM_MODEL`, mặc định `claude-opus-5-5`; `LLM_EFFORT`, mặc định `low`).
Không có key thì `natural_language` là template. `--no-llm` để tắt hẳn.

Phía M1 (`module-1/.env`):

```
M2_XAI_URL=http://localhost:8001
M3_CONTINUAL_URL=http://localhost:8001
```

## Endpoint

| Endpoint | Trả về |
|---|---|
| `POST/GET /api/v1/xai/explain` | Explanation Object v1.0 + `natural_language`, `llm_used` (body `{"features": ...}` của M1 được nhận, không dùng) |
| `POST/GET /api/v1/xai/explain/natural` | `{explanation_object, natural_language, llm_used, validation}` |
| `GET /api/v1/predict` | phần `prediction` + `uncertainty` |
| `GET /api/v1/forecast` | toàn bộ JSON (dự báo P1/P2/P3, drift, hiệu năng gần đây, giải thích) |
| `GET /api/v1/continual/drift-status` | `champion_model`, `drift_detected`, `signals` D1–D4, `drift`, `explanation_drift` |
| `POST /api/v1/continual/retrain` | 202 + `task_id`: chạy lại dự báo trên dữ liệu hiện có |
| `GET /api/v1/continual/retrain/{task_id}` | `PENDING` / `RUNNING` / `SUCCESS` / `FAILURE` |
| `GET /health` | trạng thái service, có file cache chưa |

Các đường cũ `/forecast`, `/explanation`, `/concept-weights`, `/drift-status` vẫn giữ.

## Giới hạn

- Dữ liệu của mô hình là 21 feature của module-3 (`final/data_pipeline`), không phải Feature Store của module-1:
  bộ feature đã chốt cho luận văn (L10).
- Với trọng số hiện tại, nhiều feature có trọng số nhỏ trái dấu lý thuyết, nên `explanation_drift` thường bật; vì
  vậy không đẩy nó vào `signals.D4` (giữ `n/a`).

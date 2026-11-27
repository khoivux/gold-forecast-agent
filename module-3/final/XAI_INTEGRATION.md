# Module-3 XAI - Huong dan tich hop voi Module-1

## Files da tao

| File | Chuc nang |
|------|-----------|
| final/experiment/explain.py | Build Explanation Object tu trong so LinearModel |
| final/experiment/forecast_xai.py | Wrapper: forecast + XAI -> ghi JSON |
| final/experiment/api.py | FastAPI server: 5 endpoint cho module-1 |

## Endpoints

GET /forecast       - Du bao + XAI day du
GET /explanation    - Chi Explanation Object
GET /drift-status   - Trang thai drift D1/D2
GET /concept-weights - Tong trong so theo 10 concept
GET /health         - Kiem tra service song

## Chay thu (khong can Java)

  python -m final.experiment.forecast_xai --snapshot
  python -m final.experiment.api --snapshot

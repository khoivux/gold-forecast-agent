# Cấu trúc thư mục

```text
d:\DATN\
├── models/                          # 🔵 M2 — Prediction Models
│   ├── __init__.py
│   ├── baseline.py                  # Linear Regression + Random Forest
│   ├── gradient_boosting.py         # GradientBoostingRegressor (sklearn)
│   ├── adaboost_model.py            # AdaBoostRegressor (sklearn)
│   ├── xgboost_model.py             # XGBRegressor + Optuna tuning
│   ├── lightgbm_model.py            # LGBMRegressor + Optuna tuning
│   ├── train.py                     # Unified training pipeline (train + compare 6 models)
│   ├── predict.py                   # Production prediction module (GoldPredictor class)
│   ├── evaluation.py                # Metrics: MAE, RMSE, MAPE, Directional Accuracy
│   └── data_utils.py                # Data loading, target creation, TimeSeriesSplit
│
├── xai/                             # 🔵 M2 — Explainable AI (Context-level)
│   ├── __init__.py
│   ├── shap_explainer.py            # SHAP TreeExplainer wrapper
│   ├── concept_mapper.py            # Feature → Market Concept mapping (config)
│   ├── context_engine.py            # Context scoring + strength classification + uncertainty
│   ├── evidence.py                  # Evidence extraction (human-readable strings)
│   ├── explanation.py               # Explanation Object generator (JSON output)
│   └── llm_explanation.py           # LLM natural language explanation + prompt templates
│
├── api/                             # 🔵 M2 (shared with M1)
│   └── xai_routes.py               # FastAPI endpoints: /predict, /explain, /explain/natural
│
├── saved_models/                    # 🔵 M2 — Trained model artifacts
│   └── .gitkeep
│
├── notebooks/                       # 🔵 M2 — Experiment notebooks
│   └── .gitkeep
│
└── experiments/                     # 🔵 M2 — Experiment results & reports
    └── .gitkeep
```

---

## Mô tả từng module

### `models/` — Prediction Models

| File | Chức năng | Input | Output |
|------|-----------|-------|--------|
| `baseline.py` | 2 baselines (LinearReg, RF) | X_train, y_train | Trained model |
| `gradient_boosting.py` | GBM (sklearn) | X_train, y_train | Trained model |
| `adaboost_model.py` | AdaBoost (sklearn) | X_train, y_train | Trained model |
| `xgboost_model.py` | XGBoost + Optuna tuning | X_train, y_train | Trained model + best params |
| `lightgbm_model.py` | LightGBM + Optuna tuning | X_train, y_train | Trained model + best params |
| `train.py` | Train & compare all 6 models | Dataset (from M1) | Comparison report + saved models |
| `predict.py` | Production predict | Features (1 sample) | `{expected_return, direction, ...}` |
| `evaluation.py` | Metrics calculation | y_true, y_pred | `{mae, rmse, mape, dir_acc}` |
| `data_utils.py` | Data prep + TimeSeriesSplit | Raw dataset | Train/test splits |

### `xai/` — Context-level Explainable AI

| File | Chức năng | Input | Output |
|------|-----------|-------|--------|
| `shap_explainer.py` | SHAP values computation | Trained model + X_sample | `{feature: shap_value}` |
| `concept_mapper.py` | Feature → Concept config | — (config file) | `CONCEPT_MAPPING` dict |
| `context_engine.py` | Core: scoring + strength + uncertainty | SHAP values + feature values | Context list with scores |
| `evidence.py` | Human-readable evidence | Feature values | `["DXY giảm 1.2%", ...]` |
| `explanation.py` | Full Explanation Object | All above | JSON Explanation Object |
| `llm_explanation.py` | Natural language via LLM | Explanation Object | Vietnamese text paragraph |

### Luồng dữ liệu M2

```text
M1 Dataset → data_utils.py → train.py → saved_models/
                                  ↓
                            predict.py ← (production)
                                  ↓
                         shap_explainer.py
                                  ↓
                         concept_mapper.py + context_engine.py + evidence.py
                                  ↓
                           explanation.py → JSON Explanation Object
                                  ↓
                         llm_explanation.py → Natural Language
                                  ↓
                           api/xai_routes.py → M1 Agent gọi API
```

"""
XGBoost Model — Candidate chính cho prediction.
Hỗ trợ SHAP TreeExplainer.

Ref: final_document.md §6.2, Member2.md Task 1
"""

import xgboost as xgb
import optuna
import numpy as np
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import mean_squared_error


def create_xgboost(params: dict | None = None,
                   random_state: int = 42) -> xgb.XGBRegressor:
    """Tạo XGBoost model với params mặc định hoặc custom."""
    default_params = {
        'n_estimators': 500,
        'max_depth': 6,
        'learning_rate': 0.05,
        'subsample': 0.8,
        'colsample_bytree': 0.8,
        'reg_alpha': 0.1,
        'reg_lambda': 1.0,
        'random_state': random_state,
        'n_jobs': -1,
        'verbosity': 0,
    }
    if params:
        default_params.update(params)

    return xgb.XGBRegressor(**default_params)


def tune_xgboost_optuna(X_train, y_train,
                        n_trials: int = 50,
                        n_splits: int = 3) -> dict:
    """
    Hyperparameter tuning cho XGBoost bằng Optuna.
    Sử dụng TimeSeriesSplit bên trong (KHÔNG random CV).

    Ref: Member2.md — "Tối ưu siêu tham số bằng thư viện Optuna"
    """
    def objective(trial):
        params = {
            'n_estimators': trial.suggest_int('n_estimators', 100, 1000),
            'max_depth': trial.suggest_int('max_depth', 3, 10),
            'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3, log=True),
            'subsample': trial.suggest_float('subsample', 0.6, 1.0),
            'colsample_bytree': trial.suggest_float('colsample_bytree', 0.6, 1.0),
            'reg_alpha': trial.suggest_float('reg_alpha', 1e-3, 10.0, log=True),
            'reg_lambda': trial.suggest_float('reg_lambda', 1e-3, 10.0, log=True),
            'min_child_weight': trial.suggest_int('min_child_weight', 1, 10),
        }

        tscv = TimeSeriesSplit(n_splits=n_splits)
        scores = []

        for train_idx, val_idx in tscv.split(X_train):
            X_tr, X_val = X_train.iloc[train_idx], X_train.iloc[val_idx]
            y_tr, y_val = y_train.iloc[train_idx], y_train.iloc[val_idx]

            model = xgb.XGBRegressor(**params, random_state=42, verbosity=0, n_jobs=-1)
            model.fit(
                X_tr, y_tr,
                eval_set=[(X_val, y_val)],
                verbose=False
            )
            pred = model.predict(X_val)
            scores.append(np.sqrt(mean_squared_error(y_val, pred)))

        return np.mean(scores)

    study = optuna.create_study(direction='minimize')
    study.optimize(objective, n_trials=n_trials, show_progress_bar=True)

    print(f"Best RMSE: {study.best_value:.6f}")
    print(f"Best params: {study.best_params}")

    return study.best_params

"""
Unified Training Pipeline.
Train tất cả 6 model, evaluate, so sánh, chọn best model.

Ref: final_document.md §6, Member2.md Task 1
"""

import numpy as np
import joblib
from pathlib import Path

from models.baseline import create_linear_regression, create_random_forest
from models.gradient_boosting import create_gradient_boosting
from models.adaboost_model import create_adaboost
from models.xgboost_model import create_xgboost
from models.lightgbm_model import create_lightgbm
from models.evaluation import evaluate_model, compare_models
from models.data_utils import create_time_splits, prepare_train_test
import pandas as pd


# Registry chứa tất cả model factory functions
MODEL_REGISTRY = {
    "LinearRegression": create_linear_regression,
    "RandomForest": create_random_forest,
    "GradientBoosting": create_gradient_boosting,
    "AdaBoost": create_adaboost,
    "XGBoost": create_xgboost,
    "LightGBM": create_lightgbm,
}


def train_and_evaluate_all(df: pd.DataFrame,
                           feature_cols: list[str],
                           n_splits: int = 5,
                           save_dir: str = "saved_models/") -> list[dict]:
    """
    Train tất cả models trên TimeSeriesSplit, evaluate, so sánh.

    Returns:
        List of evaluation dicts, sorted by RMSE
    """
    splits = create_time_splits(df[feature_cols], n_splits=n_splits)
    all_results = []

    for model_name, factory_fn in MODEL_REGISTRY.items():
        print(f"\n{'='*50}")
        print(f"Training: {model_name}")
        print(f"{'='*50}")

        fold_results = []
        best_model = None
        best_rmse = float('inf')

        for fold_idx, (train_idx, test_idx) in enumerate(splits):
            X_train, X_test, y_train, y_test = prepare_train_test(
                df, feature_cols, train_idx, test_idx
            )

            model = factory_fn()
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)

            fold_result = evaluate_model(y_test.values, y_pred, f"{model_name}_fold{fold_idx}")
            fold_results.append(fold_result)

            if fold_result['rmse'] < best_rmse:
                best_rmse = fold_result['rmse']
                best_model = model

        # Tính trung bình qua các folds
        avg_result = {
            "model_name": model_name,
            "mae": np.mean([r['mae'] for r in fold_results]),
            "rmse": np.mean([r['rmse'] for r in fold_results]),
            "mape": np.mean([r['mape'] for r in fold_results]),
            "directional_accuracy": np.mean([r['directional_accuracy'] for r in fold_results]),
        }
        all_results.append(avg_result)

        # Save best model
        save_path = Path(save_dir)
        save_path.mkdir(parents=True, exist_ok=True)
        joblib.dump(best_model, save_path / f"{model_name.lower()}_best.joblib")

        print(f"  Avg RMSE: {avg_result['rmse']:.6f}")
        print(f"  Avg Dir.Acc: {avg_result['directional_accuracy']:.2f}%")

    # So sánh
    print(f"\n{'='*70}")
    print("FINAL COMPARISON")
    print(f"{'='*70}")
    compare_models(all_results)

    return sorted(all_results, key=lambda x: x['rmse'])


def select_best_model(results: list[dict]) -> str:
    """Chọn model tốt nhất dựa trên RMSE + Directional Accuracy."""
    best = results[0]  # Đã sorted by RMSE
    print(f"\n🏆 Best model: {best['model_name']}")
    print(f"   RMSE: {best['rmse']:.6f}")
    print(f"   Directional Accuracy: {best['directional_accuracy']:.2f}%")
    return best['model_name']

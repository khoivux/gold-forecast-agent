"""
Evaluation Framework cho Gold Return Prediction.
Metrics: MAE, RMSE, MAPE, Directional Accuracy.

Ref: final_document.md §15.1 — Prediction Evaluation
"""

import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error


def calculate_mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean Absolute Error."""
    return mean_absolute_error(y_true, y_pred)


def calculate_rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Root Mean Squared Error."""
    return np.sqrt(mean_squared_error(y_true, y_pred))


def calculate_mape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Mean Absolute Percentage Error.
    Bỏ qua các giá trị y_true == 0 để tránh chia cho 0.
    """
    mask = y_true != 0
    if mask.sum() == 0:
        return float('inf')
    return np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100


def calculate_directional_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Directional Accuracy — tỷ lệ dự đoán đúng chiều tăng/giảm.
    Đây là metric quan trọng cho bài toán tài chính:
    dự đoán đúng chiều quan trọng hơn dự đoán đúng magnitude.
    """
    correct_direction = np.sign(y_true) == np.sign(y_pred)
    return np.mean(correct_direction) * 100


def evaluate_model(y_true: np.ndarray, y_pred: np.ndarray, model_name: str = "") -> dict:
    """
    Đánh giá toàn diện một model.

    Returns:
        dict với keys: model_name, mae, rmse, mape, directional_accuracy
    """
    results = {
        "model_name": model_name,
        "mae": calculate_mae(y_true, y_pred),
        "rmse": calculate_rmse(y_true, y_pred),
        "mape": calculate_mape(y_true, y_pred),
        "directional_accuracy": calculate_directional_accuracy(y_true, y_pred),
    }
    return results


def compare_models(results_list: list[dict]) -> None:
    """In bảng so sánh các model (console output)."""
    print(f"{'Model':<25} {'MAE':>10} {'RMSE':>10} {'MAPE(%)':>10} {'Dir.Acc(%)':>12}")
    print("-" * 70)
    for r in sorted(results_list, key=lambda x: x["rmse"]):
        print(
            f"{r['model_name']:<25} "
            f"{r['mae']:>10.6f} "
            f"{r['rmse']:>10.6f} "
            f"{r['mape']:>10.2f} "
            f"{r['directional_accuracy']:>12.2f}"
        )

"""Thước đo.

- Bốn thước đo: DA, MSE, MAE (chính — D1), RMSE. DA bỏ các phiên y = 0; dự báo ŷ = 0 tính là sai chiều.
- Không kiểm định thống kê: bảng so sánh chỉ dùng chênh lệch của bốn thước đo (``tables.py``).
"""

from __future__ import annotations

import numpy as np

# ---------------------------------------------------------------------------------------------- thước đo điểm

def direction_hits(y: np.ndarray, forecast: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(phiên dùng cho DA, đúng chiều hay không). Phiên y = 0 bị loại; ŷ = 0 tính là sai."""
    used = y != 0
    hit = (np.sign(forecast) == np.sign(y)) & (forecast != 0)
    return used, hit


def point_metrics(y: np.ndarray, forecast: np.ndarray) -> dict:
    """DA, MSE, MAE, RMSE và số phiên."""
    error = y - forecast
    used, hit = direction_hits(y, forecast)
    mse = float(np.mean(error ** 2))
    return {"n": int(y.size), "n_da": int(used.sum()), "DA": float(hit[used].mean()), "MSE": mse,
            "MAE": float(np.mean(np.abs(error))), "RMSE": float(np.sqrt(mse))}


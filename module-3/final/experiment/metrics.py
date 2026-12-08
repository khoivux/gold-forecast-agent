"""Thước đo (protocol mục 4).

- Bốn thước đo: DA, MSE, MAE (chính — D1), RMSE. DA bỏ các phiên y = 0; dự báo ŷ = 0 tính là sai chiều.
- So sánh theo cặp pipeline trong cùng model: chênh lệch của bốn thước đo (không kiểm định thống kê).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

PAIRS = (("p2", "p1"), ("p3", "p2"), ("p3", "p1"))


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


# ---------------------------------------------------------------------------------------------- so sánh theo cặp

def compare_pairs(predictions: pd.DataFrame, pairs: tuple[tuple[str, str], ...] = PAIRS) -> pd.DataFrame:
    """Các cặp pipeline (mặc định P2 vs P1, P3 vs P2, P3 vs P1): chênh lệch của bốn thước đo. Âm (DA: dương) = A tốt hơn."""
    y = predictions["y"].to_numpy()
    rows = []
    for a, b in pairs:
        fa, fb = predictions[a].to_numpy(), predictions[b].to_numpy()
        ea, eb = y - fa, y - fb
        used, hit_a = direction_hits(y, fa)
        _, hit_b = direction_hits(y, fb)
        rows.append({
            "pair": f"{a}_vs_{b}",
            "dMAE_pct": 100 * (np.mean(np.abs(ea)) / np.mean(np.abs(eb)) - 1),
            "dMSE_pct": 100 * (np.mean(ea ** 2) / np.mean(eb ** 2) - 1),
            "dRMSE_pct": 100 * (np.sqrt(np.mean(ea ** 2) / np.mean(eb ** 2)) - 1),
            "dDA_pp": 100 * (hit_a[used].mean() - hit_b[used].mean()),
        })
    return pd.DataFrame(rows)

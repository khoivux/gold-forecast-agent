"""Thước đo (protocol mục 4).

- Bốn thước đo: DA, MSE, MAE (chính — D1), RMSE. DA bỏ các phiên y = 0; dự báo ŷ = 0 tính là sai chiều.
- So sánh theo cặp pipeline trong cùng model: chênh lệch của bốn thước đo (không kiểm định thống kê).
- Bổ sung: theo chế độ, theo năm (tuổi mô hình P1), thiệt hại / phục hồi quanh sự kiện, ma trận quên, mốc drift (D9).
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


# ---------------------------------------------------------------------------------------------- thước đo bổ sung

def by_group(predictions: pd.DataFrame, groups: pd.Series) -> pd.DataFrame:
    """Bốn thước đo của từng pipeline theo nhóm (chế độ, năm, ...)."""
    rows = []
    for key, part in predictions.groupby(groups):
        for p in ("p1", "p2", "p3"):
            rows.append({"group": key, "pipeline": p, **point_metrics(part["y"].to_numpy(), part[p].to_numpy())})
    return pd.DataFrame(rows)


def forgetting_summary(matrix: np.ndarray) -> np.ndarray:
    """D5: quên của chế độ j = R[cuối, j] − R[j, j] (không tính chế độ cuối)."""
    last = matrix.shape[0] - 1
    return np.array([matrix[last, j] - matrix[j, j] for j in range(last)])


def event_damage(predictions: pd.DataFrame, events: list[str], before: int = 250, after: int = 60) -> pd.DataFrame:
    """Thiệt hại quanh sự kiện drift: MAE 60 phiên sau / MAE 250 phiên trước; phục hồi = số phiên đến khi MAE trượt
    60 phiên quay về mức trước sự kiện."""
    rows = []
    dates = predictions.index
    for event in events:
        at = int(dates.searchsorted(pd.Timestamp(event)))
        if at - before < 0 or at + after > len(dates):
            continue
        for p in ("p1", "p2", "p3"):
            abs_error = (predictions["y"] - predictions[p]).abs().to_numpy()
            reference = abs_error[at - before:at].mean()
            rolling = pd.Series(abs_error[at:]).rolling(after).mean().to_numpy()
            recovered = np.flatnonzero(rolling <= reference)
            rows.append({"event": event, "pipeline": p,
                         "damage_ratio": abs_error[at:at + after].mean() / reference,
                         "recovery_sessions": int(recovered[0]) if recovered.size else None})
    return pd.DataFrame(rows)


def drift_hits(detected: pd.Series, dates: pd.DatetimeIndex, events: list[str], window: int) -> pd.DataFrame:
    """D9: với mỗi sự kiện, lần phát hiện đầu tiên trong vòng ``window`` phiên sau đó (trúng / trễ / bỏ sót);
    các lần phát hiện không gắn với sự kiện nào là báo động lạc."""
    detected_at = [int(dates.searchsorted(d)) for d in pd.to_datetime(detected)]
    associated: set[int] = set()
    rows = []
    for event in events:
        at = int(dates.searchsorted(pd.Timestamp(event)))
        hits = [d for d in detected_at if at <= d <= at + window]
        associated.update(hits)
        rows.append({"event": event, "hit": bool(hits), "delay_sessions": hits[0] - at if hits else None})
    table = pd.DataFrame(rows)
    table.attrs["false_alarms"] = sum(d not in associated for d in detected_at)
    return table

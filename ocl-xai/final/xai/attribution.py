"""Attribution từng feature (thay cho ``module-2/xai/shap_explainer.py``, vốn dùng TreeExplainer cho cây).

Mô hình demo là tuyến tính, ŷ_scaled = w·x + b, với x đã chuẩn hoá z-score bằng scaler đóng băng trên đoạn
offline. Với mô hình tuyến tính và các feature coi như độc lập, giá trị SHAP chính xác là

    φ_i = w_i · (x_i − E[x_i])

(Lundberg & Lee 2017, Linear SHAP). Nền E[x] = 0 vì đã z-score trên đoạn offline, nên φ_i = w_i · x_i và
Σ φ_i + b = ŷ_scaled đúng tuyệt đối. Nhân với σ20 của phiên để về đơn vị log return.

Nếu đã cài ``shap``, ``check_with_shap`` so kết quả với ``shap.LinearExplainer`` (chỉ để kiểm tra; không bắt buộc).
"""

from __future__ import annotations

import numpy as np


def linear_shap(w: np.ndarray, x: np.ndarray, background_mean: np.ndarray | None = None) -> np.ndarray:
    """φ_i = w_i · (x_i − nền_i); nền mặc định 0 (z-score)."""
    w = np.asarray(w, float)
    x = np.asarray(x, float)
    base = np.zeros_like(x) if background_mean is None else np.asarray(background_mean, float)
    return w * (x - base)


def check_with_shap(w: np.ndarray, b: float, x: np.ndarray) -> float | None:
    """Sai lệch lớn nhất giữa ``linear_shap`` và ``shap.LinearExplainer``; None nếu chưa cài shap."""
    try:
        import shap
    except ImportError:
        return None
    background = np.zeros((1, len(w)))
    explainer = shap.LinearExplainer((np.asarray(w, float), float(b)), shap.maskers.Independent(background))
    sv = np.asarray(explainer.shap_values(np.asarray(x, float)[None, :]))[0]
    return float(np.max(np.abs(sv - linear_shap(w, x))))

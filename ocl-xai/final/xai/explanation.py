"""Explanation Object (chuyển từ ``module-2/xai/explanation.py``): dự báo + contexts + evidence + độ bất định.

Schema theo hợp đồng v1.0 giữa M2 và M1 (``docs/data-pipeline/m1_m2_collaboration_spec.md``, giao diện 2), nay do
ocl-xai trả. Các trường M1 đang đọc: ``prediction.{expected_return, direction, horizon, model_version}``,
``contexts[].{name, score, strength, evidence}``, ``uncertainty``, ``disclaimer``. Thêm (M1 bỏ qua được):
``prediction.log_return``, ``contexts[].{normalized_score, share_pct, direction, agrees_with_theory, ...}``,
``drift_status``, ``explanation_drift``.

Đơn vị: φ_i và ``score`` đều là log return (đã nhân σ20), nên Σ φ_i + ``base_value`` = ``prediction.log_return``.
"""

from __future__ import annotations

import math
from datetime import datetime, timezone
from typing import Any

import numpy as np

from final.xai.attribution import linear_shap
from final.xai.concepts import Concept, load_concepts, validate_mapping
from final.xai.context_engine import ContextEngine, concept_weight_summary

CONTRACT_VERSION = "1.0"
HORIZON = "1 phiên (~24h)"
DISCLAIMER = ("Giải thích thể hiện cách mô hình sử dụng các tín hiệu thị trường, không phải lời khuyên đầu tư "
              "hay bằng chứng nhân quả.")
Z95 = 1.959964


def _direction(value: float) -> str:
    return "bullish" if value > 0 else "bearish" if value < 0 else "neutral"


def uncertainty_from_errors(log_return: float, recent_errors: np.ndarray | None) -> tuple[float, list | None, float | None]:
    """Độ bất định từ sai số gần đây của chính mô hình (thay cho phương sai các cây ở module-2).

    - RMSE trên các phiên đã có nhãn gần nhất → khoảng 95% ≈ dự báo ± 1,96·RMSE;
    - ``uncertainty`` ∈ [0, 1] = 1 − |dự báo| / (1,96·RMSE), cắt về [0, 1]: phần khoảng tin cậy nằm ở phía
      ngược dấu dự báo. Gần 1 = dự báo nhỏ so với nhiễu (chiều tăng/giảm gần như không chắc chắn).
    """
    errors = None if recent_errors is None else np.asarray(recent_errors, float)
    if errors is None or errors.size == 0 or not np.isfinite(errors).any():
        return 1.0, None, None
    rmse = float(np.sqrt(np.nanmean(errors ** 2)))
    half = Z95 * rmse
    if half <= 0:
        return 0.0, [log_return, log_return], rmse
    value = float(np.clip(1.0 - abs(log_return) / half, 0.0, 1.0))
    return round(value, 3), [log_return - half, log_return + half], rmse


def build_explanation(
    *,
    weights: np.ndarray,
    intercept: float,
    x_scaled: np.ndarray,
    x_raw: np.ndarray,
    feature_names: list[str] | tuple[str, ...],
    sigma: float,
    recent_errors: np.ndarray | None = None,
    as_of: str | None = None,
    model_version: str = "sgd_p3",
    algorithm: str = "SGDRegressor (Huber) + Polyak, online + continual (P3)",
    gold_price: float | None = None,
    drift_status: dict | None = None,
    concepts: dict[str, Concept] | None = None,
    generated_at: str | None = None,
) -> dict[str, Any]:
    """Explanation Object đầy đủ cho một phiên dự báo của mô hình tuyến tính.

    Args:
        weights, intercept: trọng số đang dùng để dự báo (Polyak) và hệ số chặn, trên nhãn đã chia σ20.
        x_scaled: feature đã z-score của phiên (đầu vào mô hình); x_raw: cùng feature trước z-score (evidence).
        sigma: σ20 của phiên (đổi về log return).
        recent_errors: sai số (thang gốc) của mô hình trên các phiên đã có nhãn gần nhất → độ bất định.
        drift_status: ``{"drift_detected": bool, "signals": {...}}`` lấy từ dự báo, chép vào object.
    """
    concepts = concepts or load_concepts()
    names = list(feature_names)
    w = np.asarray(weights, float)
    phi = linear_shap(w, x_scaled) * sigma                     # đơn vị log return
    base_value = float(intercept) * sigma
    log_return = float(phi.sum() + base_value)
    expected_return = math.expm1(log_return)
    uncertainty, ci, rmse = uncertainty_from_errors(log_return, recent_errors)
    ci_return = None if ci is None else [math.expm1(v) for v in ci]

    contexts = ContextEngine(concepts).compute_contexts(names, phi, np.asarray(x_raw, float), weights=w)
    against = [{"concept": c["name"], "features": c["features_against_theory"]}
               for c in contexts if c["features_against_theory"]]
    stamp = generated_at or datetime.now(timezone.utc).isoformat(timespec="seconds")
    mapping = validate_mapping(names, concepts)

    return {
        "contract_version": CONTRACT_VERSION,
        "prediction_id": f"pred_{(as_of or stamp[:10]).replace('-', '')}_{model_version}",
        "timestamp_utc": stamp,
        "as_of": as_of,
        "prediction": {
            "horizon": HORIZON,
            "target": "lợi suất phiên kế tiếp sau as_of",
            "expected_return": expected_return,
            "log_return": log_return,
            "direction": _direction(log_return),
            "confidence_interval_95": ci_return,
            "model_version": model_version,
            "algorithm": algorithm,
            "sigma20": float(sigma),
            "gold_price": gold_price,
            "implied_price": None if gold_price is None else gold_price * math.exp(log_return),
        },
        "contexts": contexts,
        "uncertainty": uncertainty,
        "drift_status": drift_status or {},
        "explanation_drift": {
            "detected": bool(against),
            "concepts_against_theory": against,
            "note": "Trọng số học được trái dấu với kỳ vọng lý thuyết (expected_sign trong concepts.yaml).",
        },
        "concept_weights": concept_weight_summary(w, names, concepts),
        "metadata": {
            "base_value": base_value,
            "recent_rmse": rmse,
            "n_recent_errors": 0 if recent_errors is None else int(np.size(recent_errors)),
            "n_features": len(names),
            "n_contexts": len(contexts),
            "attribution": "SHAP chính xác cho mô hình tuyến tính: φ_i = w_i·x_i·σ20 (nền z-score = 0)",
            "mapping_ok": mapping["ok"],
        },
        "disclaimer": DISCLAIMER,
    }

"""
SHAP Explainer — Tính toán feature-level attribution.

Sử dụng TreeExplainer cho tree-based models (XGBoost, LightGBM, RF, GBM).
TreeExplainer là exact SHAP algorithm cho tree ensembles — nhanh và chính xác.

⚠️ Model PHẢI đã được .fit() trước khi gọi TreeExplainer.
   Model rỗng (chưa train) sẽ gây lỗi.

Ref: Lundberg & Lee — "A Unified Approach to Interpreting Model Predictions"
     final_document.md §5.2 Bước 2
     Member2.md Task 2
"""

import shap
import numpy as np
import pandas as pd
from typing import Any


class SHAPExplainer:
    """Wrapper cho SHAP TreeExplainer."""

    def __init__(self, model: Any):
        """
        Args:
            model: Trained tree-based model (XGBoost, LightGBM, RF, GBM)
        """
        self.model = model
        self.explainer = shap.TreeExplainer(model)

    def explain(self, X: pd.DataFrame) -> dict:
        """
        Tính SHAP values cho một hoặc nhiều samples.

        Args:
            X: DataFrame với features (1 row = 1 sample)

        Returns:
            dict với keys:
                - shap_values: dict {feature_name: shap_value} (cho single sample)
                - base_value: expected value (base prediction)
                - feature_values: dict {feature_name: actual_value}
        """
        shap_values = self.explainer.shap_values(X)

        # Cho single sample
        if len(X) == 1:
            sv = shap_values[0]
            return {
                "shap_values": dict(zip(X.columns, sv)),
                "base_value": float(self.explainer.expected_value),
                "feature_values": dict(zip(X.columns, X.iloc[0].values)),
            }

        # Cho batch
        return {
            "shap_values_matrix": shap_values,
            "base_value": float(self.explainer.expected_value),
            "feature_names": list(X.columns),
        }

    def explain_single(self, X_sample: pd.DataFrame) -> dict[str, float]:
        """
        Trả về SHAP values dạng dict đơn giản cho 1 sample.
        Đây là input chính cho Context Engine.

        Returns:
            {feature_name: shap_value, ...}
        """
        result = self.explain(X_sample)
        return result["shap_values"]

    def get_feature_importance_global(self, X: pd.DataFrame) -> pd.Series:
        """
        Global feature importance = mean(|SHAP values|) over all samples.
        Dùng cho analysis tổng quát, không cho single prediction.
        """
        shap_values = self.explainer.shap_values(X)
        importance = np.abs(shap_values).mean(axis=0)
        return pd.Series(importance, index=X.columns).sort_values(ascending=False)

    def get_interaction_values(self, X: pd.DataFrame) -> np.ndarray:
        """
        SHAP interaction values — xem tương tác giữa các feature pairs.

        ⚠️ Tốn thời gian tính toán, chỉ dùng cho analysis, không cho real-time.
        """
        return self.explainer.shap_interaction_values(X)

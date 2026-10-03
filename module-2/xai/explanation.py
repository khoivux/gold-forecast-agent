"""
Explanation Object Generator.

Đóng gói prediction + contexts + evidence + uncertainty thành JSON chuẩn.
Đây là output chính của M2 — M1 Agent sẽ consume object này.

Schema: prediction, contexts[], uncertainty, drift_status, metadata

Ref: final_document.md §5.2
     Member2.md Task 4
"""

import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from xai.shap_explainer import SHAPExplainer
from xai.context_engine import ContextEngine
from xai.evidence import generate_evidence_for_context
from models.predict import GoldPredictor


class NumpyEncoder(json.JSONEncoder):
    """JSON encoder that handles numpy types."""
    def default(self, obj):
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return super().default(obj)


class ExplanationGenerator:
    """
    End-to-end Explanation Object generator.

    Pipeline: Features → Predict → SHAP → Context → Evidence → JSON
    """

    def __init__(self,
                 predictor: GoldPredictor,
                 shap_explainer: SHAPExplainer,
                 context_engine: ContextEngine):
        self.predictor = predictor
        self.shap_explainer = shap_explainer
        self.context_engine = context_engine

    def generate(self,
                 X_sample: pd.DataFrame,
                 drift_status: str = "unknown") -> dict:
        """
        Tạo Explanation Object hoàn chỉnh.

        Args:
            X_sample: 1-row DataFrame với features
            drift_status: status từ M3 drift detection

        Returns:
            Explanation Object dict (JSON-serializable)
        """
        # Step 1: Prediction
        prediction = self.predictor.predict(X_sample)

        # Step 2: SHAP
        shap_result = self.shap_explainer.explain(X_sample)
        shap_values = shap_result["shap_values"]
        feature_values = shap_result["feature_values"]

        # Step 3: Context Engine
        contexts = self.context_engine.compute_contexts(shap_values, feature_values)

        # Step 4: Evidence
        for ctx in contexts:
            ctx["evidence"] = generate_evidence_for_context(ctx["contributing_features"])

        # Step 5: Uncertainty
        uncertainty = self.context_engine.estimate_uncertainty(
            self.predictor.model, X_sample
        )

        # Assemble Explanation Object
        explanation_object = {
            "prediction": prediction,
            "contexts": contexts,
            "uncertainty": uncertainty,
            "drift_status": drift_status,
            "metadata": {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "base_value": shap_result["base_value"],
                "n_features": len(shap_values),
                "n_contexts": len(contexts),
            }
        }

        return explanation_object

    def generate_json(self, X_sample: pd.DataFrame, **kwargs) -> str:
        """Trả về JSON string."""
        obj = self.generate(X_sample, **kwargs)
        return json.dumps(obj, indent=2, ensure_ascii=False, cls=NumpyEncoder)

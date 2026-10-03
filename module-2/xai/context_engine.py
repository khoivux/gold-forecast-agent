"""
Context Engine — Hạt nhân của Context-level XAI.

Chức năng:
1. Gom SHAP values theo concept groups
2. Tính context scores
3. Phân loại strength: Strong / Moderate / Weak
4. Tính uncertainty estimation

Luồng: SHAP values → Concept Aggregation → Context Scores → Strength Labels

Ref: final_document.md §4 — Context Engine
     Member2.md Task 3 — "Thuật toán tính điểm Context Score"
"""

import numpy as np
from typing import Any
from xai.concept_mapper import get_concept_mapping


# ══════════════════════════════════════════════════════════════
# THRESHOLDS — Điều chỉnh dựa trên phân tích empirical
# ══════════════════════════════════════════════════════════════

STRENGTH_THRESHOLDS = {
    "strong": 0.6,     # normalized score >= 0.6 → strong
    "moderate": 0.3,   # 0.3 <= score < 0.6 → moderate
    # < 0.3 → weak
}


class ContextEngine:
    """
    Context Engine — Tính context scores từ SHAP values.

    Usage:
        engine = ContextEngine()
        contexts = engine.compute_contexts(shap_values_dict, feature_values_dict)
    """

    def __init__(self, concept_mapping: dict | None = None):
        self.concept_mapping = concept_mapping or get_concept_mapping()

    def compute_context_scores(self, shap_values: dict[str, float]) -> dict[str, float]:
        """
        Cộng gộp SHAP values theo concept groups.

        Args:
            shap_values: {feature_name: shap_value, ...}

        Returns:
            {concept_name: aggregated_score, ...}
        """
        scores = {}
        for concept_name, concept_info in self.concept_mapping.items():
            concept_shap_sum = 0.0
            for feature in concept_info["features"]:
                if feature in shap_values:
                    concept_shap_sum += shap_values[feature]
            scores[concept_name] = concept_shap_sum

        return scores

    def normalize_scores(self, raw_scores: dict[str, float]) -> dict[str, float]:
        """
        Chuẩn hóa scores về khoảng [0, 1] dựa trên tổng |scores|.

        Ref: Member2.md — "chuẩn hóa điểm số thành các mức"
        """
        total_abs = sum(abs(v) for v in raw_scores.values())
        if total_abs == 0:
            return {k: 0.0 for k in raw_scores}

        return {k: abs(v) / total_abs for k, v in raw_scores.items()}

    def classify_strength(self, normalized_score: float) -> str:
        """Phân loại strength dựa trên normalized score."""
        if normalized_score >= STRENGTH_THRESHOLDS["strong"]:
            return "strong"
        elif normalized_score >= STRENGTH_THRESHOLDS["moderate"]:
            return "moderate"
        else:
            return "weak"

    def compute_contexts(self,
                         shap_values: dict[str, float],
                         feature_values: dict[str, float]) -> list[dict]:
        """
        Tính toán đầy đủ contexts với scores, strength, contributing features.

        Đây là function chính — output sẽ được dùng trong Explanation Object.

        Args:
            shap_values: {feature_name: shap_value} từ SHAP explainer
            feature_values: {feature_name: actual_value} từ input data

        Returns:
            List of context dicts, sorted by |score| descending
        """
        raw_scores = self.compute_context_scores(shap_values)
        normalized = self.normalize_scores(raw_scores)

        contexts = []
        for concept_name, concept_info in self.concept_mapping.items():
            # Collect contributing features
            contributing = []
            for feature in concept_info["features"]:
                if feature in shap_values:
                    contributing.append({
                        "name": feature,
                        "value": feature_values.get(feature, None),
                        "shap": shap_values[feature],
                    })

            if not contributing:
                continue  # Skip concepts without data

            contexts.append({
                "name": concept_name,
                "score": raw_scores[concept_name],
                "normalized_score": normalized[concept_name],
                "strength": self.classify_strength(normalized[concept_name]),
                "description": concept_info["description"],
                "contributing_features": contributing,
            })

        # Sort by absolute score descending (most important first)
        contexts.sort(key=lambda x: abs(x["score"]), reverse=True)

        return contexts

    def estimate_uncertainty(self, model: Any, X_sample) -> float:
        """
        Ước lượng uncertainty dựa trên phương sai giữa các cây trong ensemble.

        Ref: Member2.md — "Đo lường độ tin cậy của dự đoán thông qua
             phương sai giữa các cây trong ensemble model"
        """
        try:
            # XGBoost: lấy prediction từ từng iteration
            if hasattr(model, 'get_booster'):
                import xgboost as xgb
                booster = model.get_booster()
                dmatrix = xgb.DMatrix(X_sample)

                n_trees = booster.num_boosted_rounds()
                preds_per_tree = []
                for i in range(10, n_trees + 1, max(1, n_trees // 20)):
                    pred = booster.predict(dmatrix, iteration_range=(0, i))
                    preds_per_tree.append(pred[0])

                uncertainty = float(np.std(preds_per_tree[-10:]))

            # LightGBM
            elif hasattr(model, 'booster_'):
                n_trees = model.n_estimators
                preds = []
                for i in range(max(1, n_trees - 20), n_trees + 1):
                    pred = model.predict(X_sample, num_iteration=i)
                    preds.append(pred[0])

                uncertainty = float(np.std(preds))

            else:
                uncertainty = 0.5  # Fallback

            # Normalize to [0, 1]
            uncertainty = min(1.0, uncertainty * 10)

        except Exception:
            uncertainty = 0.5

        return round(uncertainty, 2)

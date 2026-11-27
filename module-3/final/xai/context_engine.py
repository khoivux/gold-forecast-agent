"""Context Engine (chuyển từ ``module-2/xai/context_engine.py``): gom attribution theo concept.

Giống module-2:
- điểm concept = TỔNG CÓ DẤU φ_i của các feature thuộc concept (giữ hiệu ứng triệt tiêu bên trong concept);
- điểm chuẩn hoá = |điểm| / Σ|điểm| (tỉ phần, tổng = 1) → strength strong / moderate / weak.

Khác module-2:
- ngưỡng strength 0,20 / 0,10 thay cho 0,6 / 0,3: module-3 có 10 concept, chia đều mỗi concept đã chỉ ~0,10,
  nên ngưỡng của module-2 (thiết kế cho ít concept hơn) gần như luôn ra "weak";
- thêm kiểm tra với lý thuyết: so dấu trọng số học được w_i với ``expected_sign`` trong YAML. Trọng số trái dấu lý
  thuyết = mô hình online đã học quan hệ đổi chiều (bằng chứng drift ở mức giải thích);
- bỏ ``estimate_uncertainty`` theo phương sai các cây (mô hình tuyến tính không có cây): độ bất định tính từ sai số
  gần đây trong ``explanation.py``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from final.xai.concepts import Concept
from final.xai.evidence import generate_evidence

STRENGTH_THRESHOLDS = {"strong": 0.20, "moderate": 0.10}


def classify_strength(share: float) -> str:
    """strong / moderate / weak theo tỉ phần đóng góp."""
    if share >= STRENGTH_THRESHOLDS["strong"]:
        return "strong"
    if share >= STRENGTH_THRESHOLDS["moderate"]:
        return "moderate"
    return "weak"


def _direction(score: float) -> str:
    return "bullish" if score > 0 else "bearish" if score < 0 else "neutral"


@dataclass
class ContextEngine:
    """Tính contexts từ attribution. ``concepts`` lấy từ ``final.xai.concepts.load_concepts()``."""

    concepts: dict[str, Concept]

    def compute_contexts(
        self,
        feature_names: list[str] | tuple[str, ...],
        shap_values: np.ndarray,
        feature_values: np.ndarray,
        weights: np.ndarray | None = None,
        top_n: int | None = None,
    ) -> list[dict]:
        """Danh sách context, sắp theo |điểm| giảm dần.

        Args:
            feature_names: tên feature theo thứ tự cột.
            shap_values: φ_i (đơn vị log return).
            feature_values: giá trị THÔ của feature (trước z-score), dùng cho evidence.
            weights: trọng số w_i của mô hình (để so với expected_sign); None thì bỏ phần so lý thuyết.
            top_n: chỉ giữ ``top_n`` context đầu; None giữ tất cả.
        """
        index = {name: i for i, name in enumerate(feature_names)}
        raw: dict[str, float] = {}
        for name, c in self.concepts.items():
            raw[name] = float(sum(shap_values[index[f]] for f in c.features if f in index))
        total = sum(abs(v) for v in raw.values())
        shares = {k: (abs(v) / total if total > 0 else 0.0) for k, v in raw.items()}

        contexts = []
        for name, c in self.concepts.items():
            present = [f for f in c.features if f in index]
            if not present:
                continue
            features, evidence, against = [], [], []
            for f in sorted(present, key=lambda f: abs(shap_values[index[f]]), reverse=True):
                i = index[f]
                value = float(feature_values[i])
                item = {"name": f, "value": value, "shap": float(shap_values[i]),
                        "expected_sign": c.expected_sign(f)}
                if weights is not None:
                    w = float(weights[i])
                    item["weight"] = w
                    if item["expected_sign"] != 0 and w != 0:
                        item["theory_consistent"] = bool(np.sign(w) == item["expected_sign"])
                        if not item["theory_consistent"]:
                            against.append(f)
                features.append(item)
                evidence.append(generate_evidence(f, value, c.templates.get(f)))
            checked = [x for x in features if "theory_consistent" in x]
            contexts.append({
                "name": name,
                "description": c.description,
                "score": raw[name],
                "normalized_score": shares[name],
                "share_pct": round(100 * shares[name], 1),
                "strength": classify_strength(shares[name]),
                "direction": _direction(raw[name]),
                "contributing_features": features,
                "evidence": evidence,
                # None = concept không có feature nào có kỳ vọng lý thuyết rõ (expected_sign = 0)
                "agrees_with_theory": (not against) if checked else None,
                "features_against_theory": against,
            })
        contexts.sort(key=lambda x: abs(x["score"]), reverse=True)
        return contexts if top_n is None else contexts[:top_n]


def concept_weight_summary(weights: np.ndarray, feature_names, concepts: dict[str, Concept]) -> dict[str, float]:
    """W_c = Σ w_i theo concept (không nhân x_i): đường đi trọng số theo thời gian (hình 3 chương kết quả)."""
    index = {name: i for i, name in enumerate(feature_names)}
    return {name: float(sum(weights[index[f]] for f in c.features if f in index)) for name, c in concepts.items()}

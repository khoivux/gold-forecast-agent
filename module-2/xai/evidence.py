"""
Evidence Mapper — Chuyển đổi feature values thành human-readable evidence strings.

Đọc templates từ config/concepts.yaml (qua concept_mapper).
Hỗ trợ event-driven features với multi-level thresholds (high/moderate/low).

Ví dụ:
  dxy = 98.5           → "Chỉ số USD (DXY) ở mức 98.5"
  gpr_index = 82.0     → "⚠️ Chỉ số rủi ro địa chính trị CAO (82.0) — căng thẳng quốc tế"
  gpr_index = 0.0      → "Tình hình địa chính trị ổn định (GPR = 0.0)"

Ref: Member2.md Task 3 — Evidence Mapping
     final_document.md §5.2 Bước 3
"""

from xai.concept_mapper import get_evidence_templates


def generate_evidence(feature_name: str, value: float) -> str:
    """
    Tạo evidence string từ feature name + value.
    Templates được load từ concepts.yaml.

    Returns:
        Human-readable evidence string
    """
    templates = get_evidence_templates()

    if feature_name not in templates:
        # Fallback cho features chưa có template
        if value > 0:
            return f"{feature_name} = +{value:.4f}"
        else:
            return f"{feature_name} = {value:.4f}"

    template = templates[feature_name]
    unit = template.get("unit", "raw")

    format_vars = {
        "value": value,
        "abs_pct": abs(value) * 100,
        "abs_bps": abs(value) * 100,
    }

    # RSI đặc biệt
    if unit == "rsi":
        if value >= 70:
            return template["high"].format(**format_vars)
        elif value <= 30:
            return template["low"].format(**format_vars)
        else:
            return template["neutral"].format(**format_vars)

    # Multi-level threshold (GPR, conflict, crisis...)
    thresholds = template.get("thresholds", None)
    if thresholds and "high" in template:
        high_thresh = thresholds.get("high", 75)
        mod_thresh = thresholds.get("moderate", 50)

        if value >= high_thresh:
            return template["high"].format(**format_vars)
        elif value >= mod_thresh:
            return template.get("moderate", template.get("positive", "")).format(**format_vars)
        else:
            return template.get("low", template.get("negative", "")).format(**format_vars)

    # Score đặc biệt (legacy support)
    if unit == "score":
        if value >= 50:
            return template["high"].format(**format_vars)
        else:
            return template["low"].format(**format_vars)

    # Positive / Negative (default path)
    if value >= 0:
        return template.get("positive", f"{feature_name} = +{value:.4f}").format(**format_vars)
    else:
        return template.get("negative", f"{feature_name} = {value:.4f}").format(**format_vars)


def generate_evidence_for_context(contributing_features: list[dict]) -> list[str]:
    """
    Tạo danh sách evidence strings cho một context.

    Args:
        contributing_features: list of {name, value, shap}

    Returns:
        List of human-readable evidence strings
    """
    evidences = []
    for feat in contributing_features:
        if feat["value"] is not None:
            evidence = generate_evidence(feat["name"], feat["value"])
            evidences.append(evidence)
    return evidences

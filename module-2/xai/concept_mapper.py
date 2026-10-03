"""
Concept Mapper — Ánh xạ ĐỘNG từ features sang market concepts.

Đọc config từ config/concepts.yaml → không cần sửa code khi thêm feature mới.
M1 chỉ cần thêm feature vào YAML → retrain → XAI tự nhận diện.

Hỗ trợ:
- Event-driven features (GPR, GDELT...) với default_value = 0
- Dynamic evidence templates từ YAML
- Validate mapping vs actual dataset
- Truy vấn concept ↔ feature hai chiều

Ref: final_document.md §4.1 — Bộ concepts đề xuất
     Member2.md Task 3 — Concept Mapping
"""

import yaml
from pathlib import Path
from typing import Any


# ══════════════════════════════════════════════════════════════
# LOAD CONFIG — Đọc concepts từ YAML
# ══════════════════════════════════════════════════════════════

def _find_config_path() -> Path:
    """Tìm file concepts.yaml từ vị trí project."""
    # Thử các vị trí phổ biến
    candidates = [
        Path(__file__).resolve().parent.parent / "config" / "concepts.yaml",
        Path.cwd() / "config" / "concepts.yaml",
    ]
    for p in candidates:
        if p.exists():
            return p

    raise FileNotFoundError(
        "Không tìm thấy config/concepts.yaml. "
        "Tạo file theo hướng dẫn trong README hoặc copy từ config/concepts.yaml.example"
    )


def load_concept_config(config_path: str | Path | None = None) -> dict:
    """
    Load concept mapping từ YAML config.

    Returns:
        dict: CONCEPT_MAPPING format tương thích với ContextEngine
    """
    if config_path is None:
        config_path = _find_config_path()
    else:
        config_path = Path(config_path)

    with open(config_path, 'r', encoding='utf-8') as f:
        raw = yaml.safe_load(f)

    return _parse_config(raw)


def _parse_config(raw: dict) -> dict:
    """Parse YAML config thành CONCEPT_MAPPING dict."""
    concepts_raw = raw.get("concepts", {})
    mapping = {}

    for concept_name, concept_info in concepts_raw.items():
        mapping[concept_name] = {
            "features": concept_info.get("features", []),
            "description": concept_info.get("description", ""),
            "positive_direction": concept_info.get("positive_direction", "unknown"),
            "is_event_driven": concept_info.get("is_event_driven", False),
            "default_values": concept_info.get("default_values", {}),
            "evidence_templates": concept_info.get("evidence_templates", {}),
        }

    return mapping


# ══════════════════════════════════════════════════════════════
# SINGLETON — Load config 1 lần, cache lại
# ══════════════════════════════════════════════════════════════

_cached_mapping: dict | None = None


def get_concept_mapping(force_reload: bool = False) -> dict:
    """
    Lấy concept mapping (cached).
    Gọi với force_reload=True để reload từ YAML.
    """
    global _cached_mapping
    if _cached_mapping is None or force_reload:
        _cached_mapping = load_concept_config()
    return _cached_mapping


# Backward-compatible alias
CONCEPT_MAPPING = property(lambda self: get_concept_mapping())


# ══════════════════════════════════════════════════════════════
# QUERY FUNCTIONS — Truy vấn concept ↔ feature
# ══════════════════════════════════════════════════════════════

def get_concept_names() -> list[str]:
    """Lấy danh sách tên concepts."""
    return list(get_concept_mapping().keys())


def get_features_for_concept(concept_name: str) -> list[str]:
    """Lấy danh sách features thuộc một concept."""
    mapping = get_concept_mapping()
    if concept_name not in mapping:
        raise ValueError(f"Unknown concept: {concept_name}")
    return mapping[concept_name]["features"]


def get_concept_for_feature(feature_name: str) -> str | None:
    """Tìm concept chứa một feature. Trả None nếu không thuộc concept nào."""
    for concept_name, concept_info in get_concept_mapping().items():
        if feature_name in concept_info["features"]:
            return concept_name
    return None


def get_all_mapped_features() -> set[str]:
    """Lấy tất cả features đã được map vào concepts."""
    all_features = set()
    for concept_info in get_concept_mapping().values():
        all_features.update(concept_info["features"])
    return all_features


def get_event_driven_concepts() -> dict:
    """Lấy các concepts thuộc loại event-driven (GPR, GDELT...)."""
    return {
        name: info
        for name, info in get_concept_mapping().items()
        if info.get("is_event_driven", False)
    }


def get_event_driven_features() -> dict[str, float]:
    """
    Lấy tất cả event-driven features kèm default values.
    Dùng để fill missing features khi M1 chưa có dữ liệu.

    Returns:
        {feature_name: default_value, ...}
    """
    defaults = {}
    for concept_info in get_concept_mapping().values():
        if concept_info.get("is_event_driven", False):
            for feature in concept_info["features"]:
                defaults[feature] = concept_info.get("default_values", {}).get(
                    feature, 0.0
                )
    return defaults


def get_evidence_templates() -> dict:
    """
    Gom tất cả evidence templates từ tất cả concepts.
    Trả format tương thích với evidence.py

    Returns:
        {feature_name: template_dict, ...}
    """
    templates = {}
    for concept_info in get_concept_mapping().values():
        for feat_name, template in concept_info.get("evidence_templates", {}).items():
            templates[feat_name] = template
    return templates


# ══════════════════════════════════════════════════════════════
# VALIDATION — Kiểm tra mapping vs dataset thực tế
# ══════════════════════════════════════════════════════════════

def validate_mapping(available_features: list[str]) -> dict:
    """
    Validate mapping vs actual features trong dataset.
    Trả về report: features nào đã map, chưa map, missing.

    Event-driven features missing sẽ được đánh dấu riêng
    (chúng expected = 0 khi không có dữ liệu).
    """
    mapped = get_all_mapped_features()
    available = set(available_features)
    event_driven = set(get_event_driven_features().keys())

    missing = mapped - available
    missing_event_driven = missing & event_driven
    missing_critical = missing - event_driven

    return {
        "mapped_and_available": mapped & available,
        "mapped_but_missing": missing,
        "missing_event_driven": missing_event_driven,   # OK — sẽ fill = 0
        "missing_critical": missing_critical,            # CẦN FIX
        "available_but_unmapped": available - mapped,
    }


# ══════════════════════════════════════════════════════════════
# DATA PREPARATION — Fill event-driven features
# ══════════════════════════════════════════════════════════════

def fill_event_driven_features(df: Any) -> Any:
    """
    Fill các event-driven features chưa có trong DataFrame bằng default values.
    Giúp model vẫn train/predict được khi M1 chưa có dữ liệu sự kiện.

    Args:
        df: pandas DataFrame

    Returns:
        DataFrame với các cột event-driven được thêm vào (nếu thiếu)
    """
    defaults = get_event_driven_features()
    for feature, default_val in defaults.items():
        if feature not in df.columns:
            df[feature] = default_val
    return df

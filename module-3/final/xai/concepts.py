"""Concept mapping (chuyển từ ``module-2/xai/concept_mapper.py``): feature → concept thị trường.

Đọc ``final/config/concepts.yaml`` (cùng dạng với ``module-2/config/concepts.yaml``: concepts → features →
evidence_templates). Khác module-2: file của module-3 có ``expected_sign`` cho từng feature (chiều tác động kỳ
vọng theo lý thuyết khi feature tăng) và ``is_event_driven`` đặt trong template của feature. Không hardcode
mapping ở đâu khác.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import yaml

CONCEPTS_FILE = Path(__file__).resolve().parent.parent / "config" / "concepts.yaml"


@dataclass(frozen=True)
class Concept:
    """Một concept thị trường và các feature thuộc nó."""

    name: str
    description: str
    positive_direction: str                     # gold_bullish | gold_bearish (theo YAML, chỉ để hiển thị)
    features: tuple[str, ...]
    templates: dict = field(default_factory=dict)

    def expected_sign(self, feature: str) -> int:
        """+1 / −1 / 0: feature tăng thì theo lý thuyết vàng tăng / giảm / không rõ."""
        return int(self.templates.get(feature, {}).get("expected_sign", 0))

    @property
    def is_event_driven(self) -> bool:
        """Concept dựa trên chỉ số sự kiện (GPR...)."""
        return any(t.get("is_event_driven", False) for t in self.templates.values())


def parse_concepts(raw: dict) -> dict[str, Concept]:
    """YAML đã đọc → {tên concept: Concept}, giữ thứ tự trong file."""
    out: dict[str, Concept] = {}
    for name, body in (raw.get("concepts") or {}).items():
        out[name] = Concept(
            name=name,
            description=body.get("description", ""),
            positive_direction=body.get("positive_direction", "unknown"),
            features=tuple(body.get("features", [])),
            templates=dict(body.get("evidence_templates", {})),
        )
    return out


@lru_cache(maxsize=4)
def _load(path: str) -> dict[str, Concept]:
    return parse_concepts(yaml.safe_load(Path(path).read_text(encoding="utf-8")))


def load_concepts(path: str | Path | None = None) -> dict[str, Concept]:
    """Đọc concepts.yaml (có cache theo đường dẫn)."""
    return _load(str(path or CONCEPTS_FILE))


def concept_of(feature: str, concepts: dict[str, Concept]) -> str | None:
    """Concept chứa ``feature``; None nếu feature chưa được map."""
    for name, c in concepts.items():
        if feature in c.features:
            return name
    return None


def validate_mapping(feature_names: list[str] | tuple[str, ...], concepts: dict[str, Concept]) -> dict:
    """Đối chiếu mapping với danh sách feature thật của mô hình (như ``validate_mapping`` của module-2)."""
    mapped = [f for c in concepts.values() for f in c.features]
    available = set(feature_names)
    duplicated = sorted({f for f in mapped if mapped.count(f) > 1})
    return {
        "mapped_but_missing": sorted(set(mapped) - available),
        "available_but_unmapped": sorted(available - set(mapped)),
        "mapped_twice": duplicated,
        "ok": not (set(mapped) - available) and not (available - set(mapped)) and not duplicated,
    }

"""Hợp đồng feature giữa data-pipeline và ocl-xai: danh sách, thứ tự và nhãn.

data-pipeline tính 21 feature (``data-pipeline/features/formulas.py``) rồi ghi bảng ``features_daily``; ocl-xai chỉ đọc
bảng đó, nên ở đây không có công thức, chỉ có: danh sách và thứ tự feature (``config/concepts.yaml``, không
hardcode), tên cột nhãn, và bảng concept cho XAI.
"""

from __future__ import annotations

import yaml

from final.data_config import FINAL

CONCEPTS_FILE = FINAL / "config" / "concepts.yaml"
TARGET = "target_return"   # ln(P_{t+1} / P_t): cột duy nhất nhìn về tương lai, NaN ở phiên cuối


def load_concepts() -> dict:
    """Đọc ``final/config/concepts.yaml``."""
    return yaml.safe_load(CONCEPTS_FILE.read_text(encoding="utf-8"))["concepts"]


def feature_names(concepts: dict | None = None) -> list[str]:
    """Danh sách feature theo đúng thứ tự trong concepts.yaml; báo lỗi nếu có tên lặp lại."""
    concepts = concepts or load_concepts()
    names = [f for c in concepts.values() for f in c["features"]]
    duplicated = sorted({n for n in names if names.count(n) > 1})
    if duplicated:
        raise ValueError(f"concepts.yaml có feature lặp lại: {duplicated}")
    return names

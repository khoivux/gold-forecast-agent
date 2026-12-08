"""Tên model và định dạng số dùng chung cho ``tables.py``, ``variants.py``, ``figures.py``.

Phần sinh ``summary_tables.md`` (bảng cho nhật ký, đọc ``results/<thiết kế>/summary/``) đã bỏ ngày 08/12/2026 cùng
``evaluate.py``.
"""

from __future__ import annotations

MODEL = {"sgd": "SGD", "pa": "PA", "arf": "ARF", "sgbr": "SGBR"}


def number(x: float, digits: int = 4) -> str:
    """Số kiểu Việt Nam (dấu phẩy thập phân)."""
    return f"{x:.{digits}f}".replace(".", ",")

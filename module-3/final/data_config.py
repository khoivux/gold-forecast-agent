"""Thư mục ``module-3/final`` và cấu hình dữ liệu (``config/data.yaml``)."""

from __future__ import annotations

from pathlib import Path

import yaml

# Thư mục module-3/final; mọi đường dẫn trong config/data.yaml tính từ đây.
FINAL = Path(__file__).resolve().parent


def load_config() -> dict:
    """Đọc ``final/config/data.yaml`` (mốc bắt đầu, snapshot chốt, tên bảng dữ liệu sống)."""
    return yaml.safe_load((FINAL / "config" / "data.yaml").read_text(encoding="utf-8"))

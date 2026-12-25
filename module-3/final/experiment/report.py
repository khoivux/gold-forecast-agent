"""Tên hiển thị và định dạng số dùng chung cho ``tables.py`` và ``figures.py``."""

from __future__ import annotations

MODEL = {"sgd": "SGD", "pa": "PA", "arf": "ARF", "sgbr": "SGBR"}
NAMES = {"p1": "P1", "p2": "P2", "p3": "P3", "zero": "Dự báo 0", "p3_k0": "P3 không replay"}
POST_HOC = {"p3_k0"}          # pipeline thêm sau khi đã có kết quả (không thuộc protocol), chỉ để đối chiếu


def number(x: float, digits: int = 4) -> str:
    """Số kiểu Việt Nam (dấu phẩy thập phân)."""
    return f"{x:.{digits}f}".replace(".", ",")


def signed(x: float, digits: int = 2) -> str:
    """Số có dấu kiểu Việt Nam (+0,26 / -0,20)."""
    return ("+" if x > 0 else "") + number(x, digits)


def count(n: int) -> str:
    """Số nguyên kiểu Việt Nam (dấu chấm phân nghìn)."""
    return f"{n:,}".replace(",", ".")

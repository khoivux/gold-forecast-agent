"""Đọc bản dữ liệu CHỐT cho thí nghiệm luận văn (``final/data/snapshot_<ngày>/``).

Snapshot là bản sao đóng băng của ``gold_daily.csv`` + ``features_daily.csv`` kèm ``snapshot.json`` (ngày chốt,
phiên cuối, danh sách feature, SHA-256 từng file). Thí nghiệm đọc qua ``load_snapshot()``: hàm kiểm tra SHA-256
nên file bị sửa dù một byte cũng bị phát hiện. Snapshot đang dùng khai báo ở ``data.snapshot`` trong
``final/config/data.yaml``. Dự báo hằng ngày không dùng snapshot mà đọc database của data-pipeline (``m1_db``).
"""

from __future__ import annotations

import hashlib
import json

import pandas as pd

from final.data_config import FINAL, load_config


def _sha256(path) -> str:
    """Mã SHA-256 của nội dung file **sau khi quy xuống dòng về LF**.

    Git (core.autocrlf) lưu file với LF nhưng có thể trả về CRLF trên Windows; nếu băm nguyên byte thì cùng một
    dữ liệu sẽ ra mã khác nhau tuỳ máy. Quy về LF trước khi băm thì mã giống nhau trên mọi máy, mà vẫn phát hiện
    được mọi thay đổi về nội dung.
    """
    with open(path, "rb") as handle:
        content = handle.read().replace(b"\r\n", b"\n")
    return hashlib.sha256(content).hexdigest()


def snapshot_dir(tag: str):
    """Thư mục của snapshot ``tag`` (ngày của phiên cuối, dạng yyyy-mm-dd)."""
    return FINAL / "data" / f"snapshot_{tag}"


def load_snapshot(tag: str | None = None) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Đọc snapshot (mặc định: ``data.snapshot`` trong config). Trả về
    (gold_daily, features_daily, manifest) sau khi kiểm tra SHA-256 từng file."""
    tag = tag or load_config()["data"]["snapshot"]
    folder = snapshot_dir(tag)
    manifest = json.loads((folder / "snapshot.json").read_text(encoding="utf-8"))
    for name, expected in manifest["sha256"].items():
        actual = _sha256(folder / name)
        if actual != expected:
            raise ValueError(f"snapshot {tag}: {name} đã bị thay đổi (SHA-256 không khớp)")
    read = lambda name: pd.read_csv(folder / name, parse_dates=["timestamp"], index_col="timestamp")  # noqa: E731
    return read("gold_daily.csv"), read("features_daily.csv"), manifest

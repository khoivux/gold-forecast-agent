"""Chốt một bản dữ liệu cố định cho thí nghiệm luận văn.

Dữ liệu "sống" trong ``final/data/processed/`` thay đổi mỗi sáng (thêm phiên mới, GPR bị
tác giả sửa lùi), nên chạy lại thí nghiệm vào hôm khác sẽ cho số khác. Snapshot là bản
sao đóng băng của ``gold_daily.csv`` + ``features_daily.csv`` (vào git) và file thô
(chỉ để trên máy, không vào git), kèm ``snapshot.json`` ghi ngày chốt, phiên cuối,
danh sách feature và mã SHA-256 của từng file.

Thí nghiệm phải đọc dữ liệu qua ``load_snapshot()``, hàm này kiểm tra SHA-256 nên một
file snapshot bị sửa (dù một byte) sẽ bị phát hiện. Snapshot đang dùng khai báo ở
``data.snapshot`` trong ``final/config/data.yaml``.

Chạy từ thư mục ``module-3/``::

    python -m final.data_pipeline.snapshot 2026-11-06     # tạo snapshot (không ghi đè)

Snapshot KHÔNG tải thêm gì: nó sao chép đúng dữ liệu đang có trên đĩa. Tag nên là ngày
của phiên cuối trong dữ liệu (script kiểm tra điều này).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from datetime import datetime

import pandas as pd

from final.data_pipeline.download_raw import FINAL, load_config
from final.features import build_features as bf

SNAPSHOT_FILES = ("gold_daily.csv", "features_daily.csv")


def _sha256(path) -> str:
    """Mã SHA-256 của nội dung file **sau khi quy xuống dòng về LF**.

    Git (core.autocrlf) lưu file với LF nhưng có thể trả về CRLF trên Windows; nếu băm
    nguyên byte thì cùng một dữ liệu sẽ ra mã khác nhau tuỳ máy và ``load_snapshot`` báo
    nhầm là file bị sửa. Quy về LF trước khi băm thì mã giống nhau trên mọi máy, mà
    vẫn phát hiện được mọi thay đổi về nội dung.
    """
    with open(path, "rb") as handle:
        content = handle.read().replace(b"\r\n", b"\n")
    return hashlib.sha256(content).hexdigest()


def snapshot_dir(tag: str):
    """Thư mục của snapshot ``tag`` (ngày của phiên cuối, dạng yyyy-mm-dd)."""
    return FINAL / "data" / f"snapshot_{tag}"


def make_snapshot(tag: str) -> dict:
    """Sao chép dữ liệu hiện tại vào ``final/data/snapshot_<tag>/`` và ghi ``snapshot.json``.

    Không ghi đè snapshot đã có: snapshot là bản chốt, muốn đổi thì tạo tag mới.
    """
    config = load_config()
    out = snapshot_dir(tag)
    if out.exists():
        raise FileExistsError(f"{out} đã tồn tại — snapshot không được ghi đè, hãy dùng tag khác")
    processed_dir = FINAL / "data" / "processed"
    raw_dir = FINAL / config["data"]["raw_dir"]

    out.mkdir(parents=True)
    for name in SNAPSHOT_FILES:
        shutil.copy2(processed_dir / name, out / name)
    shutil.copytree(raw_dir, out / "raw")  # chỉ để trên máy (gitignore), phòng khi cần dựng lại

    features = pd.read_csv(out / "features_daily.csv", parse_dates=["timestamp"], index_col="timestamp")
    last = str(features.index[-1].date())
    if last != tag:
        shutil.rmtree(out)
        raise ValueError(f"tag {tag} khác phiên cuối của dữ liệu ({last}); dùng tag {last}")
    manifest = {
        "tag": tag,
        "created": datetime.now().isoformat(timespec="seconds"),
        "first_session": str(features.index[0].date()),
        "last_session": str(features.index[-1].date()),
        "rows": int(len(features)),
        "features": bf.feature_names(),
        "target": bf.TARGET,
        "sha256": {name: _sha256(out / name) for name in SNAPSHOT_FILES},
        "raw_sources": json.loads((raw_dir / "_manifest.json").read_text(encoding="utf-8")),
    }
    (out / "snapshot.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False),
                                       encoding="utf-8")
    return manifest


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


def main() -> None:
    """Điểm chạy dòng lệnh: ``python -m final.data_pipeline.snapshot <tag>``."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("tag", help="ngày của phiên cuối trong dữ liệu, dạng yyyy-mm-dd")
    manifest = make_snapshot(parser.parse_args().tag)
    print(f"Snapshot {manifest['tag']}: {manifest['rows']} rows, "
          f"{manifest['first_session']} -> {manifest['last_session']}, "
          f"{len(manifest['features'])} features")
    for name, digest in manifest["sha256"].items():
        print(f"  {name:20} sha256 {digest[:16]}...")


if __name__ == "__main__":
    main()

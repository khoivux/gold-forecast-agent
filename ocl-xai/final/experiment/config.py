"""Đọc cấu hình thử nghiệm.

- ``experiment.yaml``  viết tay, chốt theo protocol.
- ``detectors.yaml``   sinh bởi ``calibrate_detectors`` (ngưỡng chọn trên dữ liệu giả lập).
- ``tuned.yaml``       sinh bởi ``tune`` (siêu tham số chọn trên 2003–2008).

``data``: tên dataset thử nghiệm phụ (``datasets.py``); ``None`` = dataset chính (snapshot).
"""

from __future__ import annotations

from pathlib import Path

import yaml

FINAL = Path(__file__).resolve().parents[1]
CONFIG_DIR = FINAL / "config"
RESULTS_DIR = FINAL / "results"

EXPERIMENT_FILE = CONFIG_DIR / "experiment.yaml"
DETECTORS_FILE = CONFIG_DIR / "detectors.yaml"
TUNED_FILE = CONFIG_DIR / "tuned.yaml"

MODELS = ("sgd", "pa", "arf", "sgbr")
SEED = 1                       # seed của kết quả chính
DESIGNS = ("A", "B")           # thiết kế đánh giá có trong bảng kết quả (A_noexam, tune chỉ chạy riêng)


def _read(path: Path) -> dict:
    """Đọc một file YAML; báo lỗi rõ ràng nếu file chưa được sinh ra."""
    if not path.exists():
        raise FileNotFoundError(f"thiếu {path.name} — chạy script sinh ra nó trước (xem final/experiment/__init__.py)")
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def load_experiment() -> dict:
    """Cấu hình chính (``experiment.yaml``)."""
    return _read(EXPERIMENT_FILE)


def load_detectors() -> dict:
    """Tham số bộ phát hiện drift của P3 (``detectors.yaml``)."""
    return _read(DETECTORS_FILE)


def results_dir(data: str | None = None) -> Path:
    """Thư mục kết quả: ``results/`` cho dataset chính, ``results/data_<tên>/`` cho dataset phụ."""
    return RESULTS_DIR if data is None else RESULTS_DIR / f"data_{data}"


def tuned_file(data: str | None = None) -> Path:
    """``tuned.yaml`` cho dataset chính, ``tuned_<tên>.yaml`` cho dataset phụ."""
    return TUNED_FILE if data is None else CONFIG_DIR / f"tuned_{data}.yaml"


def load_tuned(data: str | None = None) -> dict:
    """Siêu tham số đã tune của từng model + tham số continual k, m, N (``tuned.yaml``).

    Dataset phụ chưa tune riêng thì dùng ``tuned.yaml`` của dataset chính (có in thông báo)."""
    path = tuned_file(data)
    if data is not None and not path.exists():
        print(f"dataset {data}: chưa có {path.name}, dùng {TUNED_FILE.name} của dataset chính", flush=True)
        path = TUNED_FILE
    return _read(path)


def write_yaml(path: Path, payload: dict, header: str) -> None:
    """Ghi file YAML sinh tự động, kèm dòng chú thích nguồn gốc ở đầu."""
    comment = "".join(f"# {line}\n" for line in header.strip().splitlines())
    body = yaml.safe_dump(payload, allow_unicode=True, sort_keys=False)
    path.write_text(comment + body, encoding="utf-8")

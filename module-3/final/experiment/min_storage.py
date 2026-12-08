"""Dung lượng dữ liệu TỐI THIỂU mỗi pipeline phải lưu để cập nhật được một ngày mới (không tính model).

Bổ sung sau kết quả, chỉ để đo chi phí; không đổi pipeline nào. Diễn giải ở ``final/pipeline_cost.md`` mục 5.

Mỗi ngày mới (phiên t), mọi pipeline cần: feature của phiên t (để dự báo) và, với pipeline có học, mẫu của phiên
t − 1 = (feature t − 1, nhãn ln(P_t/P_{t−1}), σ20 của t − 1). Dữ liệu tối thiểu phải lưu vì thế là:

=========  ==========================================================================================================
P1-R       toàn bộ bảng thô đã căn lịch (``gold_daily.csv``, 14 chuỗi) từ đầu: mỗi ngày học lại trên mọi phiên có nhãn
P2         chỉ đuôi của từng chuỗi thô đủ để tính feature phiên t và t − 1 cùng nhãn của t − 1
P3         như P2 + bộ nhớ replay (mẫu cũ đã chuẩn hoá) + hai cửa sổ KS (tham chiếu, gần nhất) + trạng thái bộ phát
           hiện drift (ADWIN / Page-Hinkley)
P3-k0      như P3 nhưng không có bộ nhớ replay (k = 0 không bao giờ đọc nó)
=========  ==========================================================================================================

Cả bốn đều cần bộ chuẩn hoá đóng băng (trung bình, độ lệch chuẩn của 21 feature).

**Độ dài đuôi của từng chuỗi được ĐO, không suy từ công thức:** với mỗi chuỗi c và mỗi độ trễ k, nhiễu giá trị của c ở
phiên t − k rồi tính lại feature bằng ``compute`` của module-1 (``module-1/features/formulas.py``, nơi duy nhất còn
công thức; đọc bảng thô của snapshot qua ``final.snapshot.load_snapshot``); chuỗi c cần giữ (k lớn nhất làm đổi
feature của t, t − 1 hoặc nhãn của t − 1) + 1 phiên. Sau đó kiểm tra ngược: chỉ giữ đúng các đuôi đó (phần trước để
trống) thì feature của t, t − 1 và nhãn t − 1 trùng hệt bản tính trên toàn bộ lịch sử, ở nhiều phiên khác nhau.

``gld_flow_5`` bằng 0 trong 60 phiên đầu của GLD (bơm vốn ban đầu); điều kiện này cần một bộ đếm số phiên GLD đã có
(1 số nguyên), không cần giữ 60 phiên.

Kích thước tính theo float64 (8 byte/số) và int64 cho ngày/chỉ số phiên. Bộ nhớ replay, cửa sổ KS và trạng thái bộ
phát hiện lấy từ trạng thái P3 cuối đoạn online của thiết kế A (mặc định, cùng thiết kế với bảng kết quả chính; ``--design B``
cho cấu hình chạy thật) — seed 1, model SGD: các phần này giống nhau ở mọi model vì cùng mốc drift. Trạng thái bộ phát hiện đo bằng kích thước khi lưu (``capymoa.core.io.save_model``).

Kết quả: ``results/cost/<thiết kế>/min_storage.csv``, ``min_storage_windows.csv``, ``min_storage.json``.

Chạy từ ``module-3/``::

    python -m final.experiment.min_storage
"""

from __future__ import annotations

import argparse
import gzip
import io
import json

import numpy as np
import pandas as pd

import sys

from final.data_config import FINAL
from final.experiment.config import RESULTS_DIR, load_detectors, load_experiment, load_tuned
from final.experiment.continual import ContinualConfig, DetectorConfig
from final.experiment.data import Dataset, Design, prepare
from final.experiment.models import model_params
from final.experiment.runner import run
from final.features.schema import TARGET, feature_names
from final.snapshot import load_snapshot

# Công thức 21 feature chỉ còn ở module-1 (``module-1/features/formulas.py``); module-3 không tính feature nữa.
# Nạp module-1 vào sys.path để dùng đúng hàm ``compute`` mà Feature Store dùng (cần ``python-dotenv``).
M1_ROOT = FINAL.parent.parent / "module-1"
if str(M1_ROOT) not in sys.path:
    sys.path.insert(0, str(M1_ROOT))
from features.formulas import compute  # noqa: E402  (module-1)

COST_DIR = RESULTS_DIR / "cost"
MAX_LAG = 80            # độ trễ lớn nhất được thử
CONTEXT = 200           # số phiên đưa vào compute khi dò (đủ dài hơn mọi cửa sổ, và > 60 phiên GLD)
CHECK_POINTS = 25       # số phiên kiểm tra ngược, rải đều trên lịch sử
F8 = 8                  # byte của một float64 / int64
RTOL, ATOL = 1e-9, 1e-12   # rolling của pandas cộng dồn nên kết quả lệch ~1e-16 tuỳ điểm bắt đầu; nhiễu 0,1% lớn hơn rất nhiều


def _processed() -> pd.DataFrame:
    """Bảng thô đã căn lịch của snapshot (``gold_daily.csv``)."""
    gold, _, _ = load_snapshot()
    return gold


def _outputs(frame: pd.DataFrame, names: list[str]) -> np.ndarray:
    """Những gì một ngày cập nhật cần: feature của 2 phiên cuối (t − 1, t) và nhãn của t − 1."""
    out = compute(frame)
    return np.concatenate([out[names].iloc[-2:].to_numpy().ravel(), [out[TARGET].iloc[-2]]])


def lookback(processed: pd.DataFrame, end: int, names: list[str]) -> dict[str, int]:
    """Số phiên cuối của mỗi chuỗi mà kết quả một ngày cập nhật (kết thúc ở dòng ``end``) phụ thuộc vào."""
    window = processed.iloc[end - CONTEXT + 1: end + 1]
    base = _outputs(window, names)
    needed = {}
    for column in processed.columns:
        deepest = -1
        for k in range(MAX_LAG):
            row = len(window) - 1 - k
            value = window[column].iloc[row]
            if pd.isna(value):
                continue
            bumped = window.copy()
            bumped.iloc[row, bumped.columns.get_loc(column)] = value * 1.001 + 0.001
            if not np.allclose(_outputs(bumped, names), base, rtol=RTOL, atol=ATOL, equal_nan=True):
                deepest = k
        needed[column] = deepest + 1
    return needed


def verify(processed: pd.DataFrame, needed: dict[str, int], names: list[str], ends: np.ndarray) -> int:
    """Chỉ giữ đuôi ``needed`` của từng chuỗi (trước đó để trống) → kết quả phải trùng bản đầy đủ. Trả số phiên đã kiểm.

    ``gld_flow_5`` dùng bộ đếm GLD (không thuộc cửa sổ) nên được kiểm riêng: giá trị đầy đủ phải bằng log thay đổi
    5 phiên tính từ đuôi GLD đã giữ.
    """
    keep = max(needed.values())
    gld = names.index("gld_flow_5")
    for end in ends:
        full = _outputs(processed.iloc[: end + 1], names)
        trimmed = processed.iloc[end - keep + 1: end + 1].copy()
        for column, n in needed.items():
            trimmed.iloc[: keep - n, trimmed.columns.get_loc(column)] = np.nan
        short = _outputs(trimmed, names)
        mask = np.ones_like(full, dtype=bool)
        mask[[gld, len(names) + gld]] = False
        if not np.allclose(short[mask], full[mask], rtol=RTOL, atol=ATOL, equal_nan=True):
            bad = [names[i % len(names)] for i in np.flatnonzero(~np.isclose(short, full, rtol=RTOL, atol=ATOL, equal_nan=True) & mask)]
            raise RuntimeError(f"{processed.index[end].date()}: đuôi đã giữ không đủ cho {bad}")
        tonnes = processed["gld_tonnes"].iloc[: end + 1].to_numpy()
        for j, row in enumerate((-2, -1)):
            expected = full[j * len(names) + gld]
            if processed["gld_tonnes"].iloc[: end + 1].notna().sum() > 60 + 1:
                value = np.log(tonnes[row] / tonnes[row - 5])
                if not np.isclose(value, expected, rtol=RTOL, atol=ATOL):
                    raise RuntimeError(f"{processed.index[end].date()}: gld_flow_5 không tính lại được từ đuôi")
    return len(ends)


def serialized(obj) -> tuple[int, int]:
    """(byte thô, byte gzip mức 6) khi lưu bằng pickle của CapyMOA."""
    from capymoa.core.io import save_model as dump

    raw = io.BytesIO()
    dump(obj, raw)
    data = raw.getvalue()
    return len(data), len(gzip.compress(data, compresslevel=6))


def p3_state(design: str) -> dict:
    """Kích thước bộ nhớ replay, cửa sổ KS, bộ phát hiện của P3 cuối đoạn online (thiết kế ``design``, seed 1, SGD)."""
    config, tuned, detectors = load_experiment(), load_tuned(), load_detectors()
    prepared = prepare(Dataset.load(config), Design.from_config(design, config), config)
    params = model_params(config["models"]["sgd"], tuned["models"]["sgd"])
    continual = ContinualConfig.build(config["continual"], **tuned["continual"])
    result = run(prepared, "sgd", params, continual, DetectorConfig.from_dict(detectors), 1,
                 config["continual"]["feature_ks"])
    p3 = result.live["p3"]
    segments = p3.memory.segments
    samples = sum(len(s.y) for s in segments)
    n_features = prepared.n_features
    ks = p3.feature_warning
    quota = continual.quota
    return {
        "n_features": n_features,
        "replay_segments": len(segments),
        "replay_samples": samples,
        "replay_bytes": samples * (n_features + 2) * F8,           # x (21) + nhãn + chỉ số phiên
        "replay_cap_samples": quota * len(segments),
        "drift_events": len(p3.events),
        "ks_rows": len(ks.reference) + len(ks.recent),
        "ks_bytes": (len(ks.reference) + len(ks.recent)) * n_features * F8,
        "detector_raw": serialized(p3.detectors)[0],
        "detector_gz": serialized(p3.detectors)[1],
        "scaler_bytes": 2 * n_features * F8,
        "labelled_rows": int(np.union1d(prepared.offline_idx, prepared.online_idx).size),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--design", default="A", choices=("A", "B"))
    design = parser.parse_args().design
    out_dir = COST_DIR / design
    names = feature_names()
    processed = _processed()
    n = len(processed)
    # dò ở phiên cuối và ở một phiên giữa lịch sử (mọi chuỗi đã có dữ liệu)
    probes = {}
    for end in (n - 1, n // 2):
        probes[str(processed.index[end].date())] = lookback(processed, end, names)
    needed = {c: max(p[c] for p in probes.values()) for c in processed.columns}
    ends = np.linspace(400, n - 1, CHECK_POINTS).astype(int)
    checked = verify(processed, needed, names, ends)
    print("đuôi cần giữ:", needed, f"— kiểm ngược {checked} phiên: trùng", flush=True)

    state = p3_state(design)
    keep = max(needed.values())
    raw_window = sum(needed.values()) * F8 + keep * F8 + F8      # giá trị + ngày của đuôi dài nhất + bộ đếm GLD
    raw_window_uniform = keep * (len(processed.columns) + 1) * F8
    full_rows = len(processed)
    full_history = full_rows * (len(processed.columns) + 1) * F8
    per_year = 252 * (len(processed.columns) + 1) * F8
    scaler = state["scaler_bytes"]

    parts = {
        "bộ chuẩn hoá (21 trung bình + 21 độ lệch chuẩn)": scaler,
        "đuôi dữ liệu thô từng chuỗi": raw_window,
        "toàn bộ lịch sử thô": full_history,
        "bộ nhớ replay": state["replay_bytes"],
        "cửa sổ KS (tham chiếu + gần nhất)": state["ks_bytes"],
        "bộ phát hiện drift (gzip)": state["detector_gz"],
    }
    uses = {
        "P1-R": ["bộ chuẩn hoá (21 trung bình + 21 độ lệch chuẩn)", "toàn bộ lịch sử thô"],
        "P2": ["bộ chuẩn hoá (21 trung bình + 21 độ lệch chuẩn)", "đuôi dữ liệu thô từng chuỗi"],
        "P3": ["bộ chuẩn hoá (21 trung bình + 21 độ lệch chuẩn)", "đuôi dữ liệu thô từng chuỗi", "bộ nhớ replay",
               "cửa sổ KS (tham chiếu + gần nhất)", "bộ phát hiện drift (gzip)"],
        "P3-k0": ["bộ chuẩn hoá (21 trung bình + 21 độ lệch chuẩn)", "đuôi dữ liệu thô từng chuỗi",
                  "cửa sổ KS (tham chiếu + gần nhất)", "bộ phát hiện drift (gzip)"],
    }
    rows = [{"pipeline": p, "part": part, "bytes": parts[part]} for p, used in uses.items() for part in used]
    rows += [{"pipeline": p, "part": "TỔNG", "bytes": sum(parts[x] for x in used)} for p, used in uses.items()]
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out_dir / "min_storage.csv", index=False)
    pd.DataFrame([{"series": c, "rows_needed": needed[c], **{f"probe_{d}": p[c] for d, p in probes.items()}}
                  for c in processed.columns]).to_csv(out_dir / "min_storage_windows.csv", index=False)
    info = {"design": design, "needed_rows": needed, "probes": probes, "verified_sessions": checked,
            "raw_window_bytes": raw_window, "raw_window_uniform_bytes": raw_window_uniform,
            "full_history_rows": full_rows, "full_history_bytes": full_history,
            "full_history_bytes_per_year": per_year, "p3": state}
    (out_dir / "min_storage.json").write_text(json.dumps(info, indent=2, ensure_ascii=False, default=str),
                                              encoding="utf-8")
    print(pd.DataFrame(rows).to_string())
    print("ghi", out_dir)


if __name__ == "__main__":
    main()

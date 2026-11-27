"""Chọn ngưỡng bộ phát hiện drift của P3 trên **dữ liệu giả lập có tiêm drift** (protocol mục 3.6, mục 6).

Không đọc dữ liệu vàng. Kết quả giữ lại trong repo làm bằng chứng ngưỡng không chọn bằng cách nhìn 2009+.

1. **Drift trung bình lợi suất** (Page-Hinkley hai phía trên lợi suất chia σ20) — tham số mới, chọn ở đây:
   - dòng dừng: z ~ Student-t(4) chuẩn hoá phương sai 1 (đuôi dày như lợi suất vàng), dài 4.487 phiên (= đoạn test A);
   - quy tắc chọn (chốt trước khi chạy): độ chừa δ = 0,05 (một nửa mức dịch nhỏ nhất quan tâm, 0,1σ); ngưỡng λ là
     giá trị **nhỏ nhất** trong lưới mà ≤ 5% số dòng dừng có báo động lạc sau giai đoạn khởi động 200 phiên;
   - báo cáo thêm độ nhạy: dịch trung bình 0,1 / 0,2 / 0,3σ tại phiên 2.000.
2. **Drift quan hệ** (ADWIN + Page-Hinkley trên |sai số|) và **drift độ biến động** (ADWIN trên |lợi suất|) — **giữ
   nguyên tham số code cũ** (ADWIN δ = 0,05; Page-Hinkley δ = 0,005, λ = 25); ở đây chỉ kiểm lại trên dòng dừng và dòng
   có độ biến động tăng gấp đôi tại phiên 2.000.

Chạy từ ``module-3/``::

    python -m final.experiment.calibrate_detectors
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from final.experiment.config import DETECTORS_FILE, RESULTS_DIR, load_experiment, write_yaml

LENGTH = 4487            # số phiên test của thiết kế A
CHANGE_AT = 2000
REPLICATES = 100
FALSE_ALARM_MAX = 0.05
MEAN_DELTA = 0.05
MEAN_CLIP = 5.0
THRESHOLDS = [10, 15, 20, 30, 40, 60, 80]
SHIFTS = [0.1, 0.2, 0.3]
KEPT = {"error": {"adwin_delta": 0.05, "ph_delta": 0.005, "ph_threshold": 25},
        "volatility": {"adwin_delta": 0.05}}
OUT_DIR = RESULTS_DIR / "calibration"


def heavy_tailed(rng: np.random.Generator, n: int) -> np.ndarray:
    """Nhiễu Student-t(4) chuẩn hoá phương sai 1."""
    return rng.standard_t(4, n) / np.sqrt(2.0)


def first_alarm(stream: np.ndarray, make_detectors, warmup: int) -> int | None:
    """Vị trí báo động đầu tiên sau giai đoạn khởi động (None nếu không có). ``make_detectors`` trả danh sách
    (bộ phát hiện, hệ số dấu) để chạy hai phía."""
    detectors = make_detectors()
    for t, value in enumerate(stream):
        fired = False
        for detector, sign in detectors:
            detector.add_element(float(sign * value))
            fired |= detector.detected_change()
        if fired and t >= warmup:
            return t
    return None


def mean_detectors(threshold: float):
    """Hàm dựng cặp Page-Hinkley (tăng / giảm) với ngưỡng ``threshold``."""
    from capymoa.drift.detectors import PageHinkley

    return lambda: [(PageHinkley(delta=MEAN_DELTA, lambda_=threshold), 1.0),
                    (PageHinkley(delta=MEAN_DELTA, lambda_=threshold), -1.0)]


def calibrate_mean(rng: np.random.Generator, warmup: int) -> tuple[pd.DataFrame, float]:
    """Bảng báo động lạc / độ nhạy theo ngưỡng, và ngưỡng được chọn."""
    stationary = [np.clip(heavy_tailed(rng, LENGTH), -MEAN_CLIP, MEAN_CLIP) for _ in range(REPLICATES)]
    shifted = {s: [np.clip(heavy_tailed(rng, LENGTH) + s * (np.arange(LENGTH) >= CHANGE_AT), -MEAN_CLIP, MEAN_CLIP)
                   for _ in range(REPLICATES)] for s in SHIFTS}
    rows = []
    for threshold in THRESHOLDS:
        make = mean_detectors(threshold)
        row = {"threshold": threshold,
               "false_alarm_rate": np.mean([first_alarm(z, make, warmup) is not None for z in stationary])}
        for s, streams in shifted.items():
            alarms = [first_alarm(z, make, warmup) for z in streams]
            delays = [a - CHANGE_AT for a in alarms if a is not None and a >= CHANGE_AT]
            row[f"detect_{s}"] = len(delays) / REPLICATES
            row[f"median_delay_{s}"] = float(np.median(delays)) if delays else None
        rows.append(row)
        print(row, flush=True)
    table = pd.DataFrame(rows)
    ok = table[table["false_alarm_rate"] <= FALSE_ALARM_MAX]
    if ok.empty:
        raise RuntimeError("không ngưỡng nào trong lưới đạt tỉ lệ báo động lạc ≤ 5% — mở rộng lưới")
    return table, float(ok["threshold"].iloc[0])


def check_kept(rng: np.random.Generator, warmup: int) -> pd.DataFrame:
    """Kiểm lại bộ phát hiện giữ nguyên từ code cũ: báo động lạc (dòng dừng) và phát hiện độ biến động ×2."""
    from capymoa.drift.detectors import ADWIN, PageHinkley

    scale = 3.0     # thang như runner: 3 × độ lệch chuẩn của dòng gốc (= 1)
    error = KEPT["error"]
    detectors = {
        "relation (ADWIN + PH trên |sai số|)": lambda: [
            (ADWIN(delta=error["adwin_delta"]), 1.0),
            (PageHinkley(delta=error["ph_delta"], lambda_=error["ph_threshold"]), 1.0)],
        "volatility (ADWIN trên |lợi suất|)": lambda: [(ADWIN(delta=KEPT["volatility"]["adwin_delta"]), 1.0)],
    }
    rows = []
    for name, make in detectors.items():
        to_input = lambda x: np.minimum(np.abs(x) / scale, 1.0)      # noqa: E731 — như DriftDetectors.update
        stationary = [first_alarm(to_input(heavy_tailed(rng, LENGTH)), make, warmup) for _ in range(REPLICATES)]
        doubled = []
        for _ in range(REPLICATES):
            x = heavy_tailed(rng, LENGTH) * np.where(np.arange(LENGTH) >= CHANGE_AT, 2.0, 1.0)
            doubled.append(first_alarm(to_input(x), make, warmup))
        delays = [a - CHANGE_AT for a in doubled if a is not None and a >= CHANGE_AT]
        rows.append({"detector": name, "false_alarm_rate": np.mean([a is not None for a in stationary]),
                     "detect_vol_x2": len(delays) / REPLICATES,
                     "median_delay_vol_x2": float(np.median(delays)) if delays else None})
        print(rows[-1], flush=True)
    return pd.DataFrame(rows)


def main() -> None:
    """Chạy giả lập, ghi bảng kết quả và ``config/detectors.yaml``."""
    warmup = load_experiment()["continual"]["warmup"]
    rng = np.random.default_rng(20261111)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    mean_table, threshold = calibrate_mean(rng, warmup)
    mean_table.to_csv(OUT_DIR / "mean_detector.csv", index=False)
    check_kept(rng, warmup).to_csv(OUT_DIR / "kept_detectors.csv", index=False)

    payload = {"error": KEPT["error"],
               "mean": {"ph_delta": MEAN_DELTA, "ph_threshold": threshold, "clip": MEAN_CLIP},
               "volatility": KEPT["volatility"]}
    write_yaml(DETECTORS_FILE, payload, header=f"""
Sinh bởi python -m final.experiment.calibrate_detectors — KHÔNG sửa tay.
mean: ngưỡng Page-Hinkley nhỏ nhất có báo động lạc <= {FALSE_ALARM_MAX:.0%} trên dòng giả lập Student-t(4) dài {LENGTH}
phiên (bảng: final/results/calibration/mean_detector.csv). error / volatility: giữ tham số code cũ, kiểm lại ở
final/results/calibration/kept_detectors.csv.""")
    print(f"ngưỡng drift trung bình: {threshold} → {DETECTORS_FILE}")


if __name__ == "__main__":
    main()

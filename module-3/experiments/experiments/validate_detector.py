"""Validate the drift detectors against injected drift before trusting them.

A detector that never fires and a detector that fires constantly both look
plausible in a log. The only way to know which one you have is to hand it a
stream whose break point you chose yourself.

Two measurements, on the same grid of parameters:

* **detection delay** — sessions between the true break and the alarm, on a
  stream that does change;
* **false alarm rate** — alarms per 1,000 sessions on a stream that does not.

Plotting one against the other is how the parameter gets chosen. It must not be
chosen by looking at the evaluation period (rule L10).

    python experiments/validate_detector.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from capymoa.drift.detectors import ADWIN, PageHinkley   # noqa: E402

BREAK_POINT = 1000
N_AFTER = 1000
N_REPEATS = 20


def make_streams(rng, magnitude: float):
    """An abrupt stream with a known break, and a stationary control."""
    before = np.abs(rng.normal(0.0, 1.0, BREAK_POINT))
    after = np.abs(rng.normal(0.0, magnitude, N_AFTER))
    stationary = np.abs(rng.normal(0.0, 1.0, BREAK_POINT + N_AFTER))
    scale = 3.0 * np.std(before)
    return (
        np.minimum(np.r_[before, after] / scale, 1.0),
        np.minimum(stationary / scale, 1.0),
    )


def first_alarm(detector, stream, start: int = 0) -> int | None:
    for i, value in enumerate(stream):
        detector.add_element(float(value))
        if i >= start and detector.detected_change():
            return i
    return None


def count_alarms(detector, stream) -> int:
    alarms = 0
    for value in stream:
        detector.add_element(float(value))
        if detector.detected_change():
            alarms += 1
    return alarms


def main() -> None:
    rows = []
    for name, factory in [
        ("ADWIN", lambda d: ADWIN(delta=d)),
        ("PageHinkley", lambda d: PageHinkley(delta=0.005, lambda_=d)),
    ]:
        grid = (0.001, 0.002, 0.01, 0.05, 0.2) if name == "ADWIN" else (10.0, 25.0, 50.0, 100.0)
        for param in grid:
            for magnitude in (1.5, 2.0, 3.0):
                delays, alarms = [], []
                for seed in range(N_REPEATS):
                    rng = np.random.default_rng(seed)
                    drifting, stationary = make_streams(rng, magnitude)
                    hit = first_alarm(factory(param), drifting, start=BREAK_POINT)
                    delays.append(np.nan if hit is None else hit - BREAK_POINT)
                    alarms.append(count_alarms(factory(param), stationary))

                rows.append({
                    "detector": name,
                    "param": param,
                    "magnitude": magnitude,
                    "detected_pct": 100.0 * np.mean(~np.isnan(delays)),
                    "median_delay": np.nanmedian(delays),
                    "false_alarms_per_1k": 1000.0 * np.mean(alarms) / (BREAK_POINT + N_AFTER),
                })

    table = pd.DataFrame(rows)
    print(table.round(2).to_string(index=False))

    out = ROOT / "results" / "detector_validation.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out, index=False)
    print(f"\nWrote -> {out.relative_to(ROOT)}")

    best = (
        table[(table["detector"] == "ADWIN") & (table["magnitude"] == 2.0)]
        .sort_values(["false_alarms_per_1k", "median_delay"])
    )
    print("\nADWIN at a 2x variance break, ranked by false alarms then delay:")
    print(best.round(2).to_string(index=False))


if __name__ == "__main__":
    main()

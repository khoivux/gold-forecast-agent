"""Hình 8: các mốc P3 phát hiện concept drift trên giá vàng và độ biến động 20 phiên (thiết kế A, SGD, seed 1).

Mốc drift **không đọc từ file kết quả**: script chạy lại lượt prequential (``runner.run``) để bộ phát hiện drift
của P3 (``continual.DriftDetectors``: ADWIN/Page-Hinkley trên sai số, trung bình lợi suất, độ biến động) tự báo, rồi
lấy các lần P3 xác nhận drift (``ContinualLearner.events``). Sau đó đối chiếu với ``drift_events.csv`` đã lưu của
lượt chạy chính; lệch thì dừng.

Giá vàng và ``vol_20`` lấy từ snapshot (``final.snapshot.load_snapshot``). Không vẽ mốc sự kiện D9.

Chạy từ ``module-3/``::

    python -m final.experiment.drift_figure
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import pandas as pd  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator  # noqa: E402

from final.experiment.config import SEED  # noqa: E402
from final.experiment.figures import (BLUE, DPI, INK2, ORANGE, OUT_DIR, SURFACE, WIDTH,  # noqa: E402
                                      decimal_axis, drift_events, style, year_axis)
from final.experiment.report import count  # noqa: E402
from final.experiment.runner import Setup  # noqa: E402
from final.snapshot import load_snapshot  # noqa: E402

DESIGN, MODEL = "A", "sgd"
OUT = OUT_DIR / "fig8_drift_detected_A_sgd.png"


def detected() -> tuple[pd.DataFrame, pd.DatetimeIndex]:
    """Chạy lại P3 và trả về (các lần bộ phát hiện xác nhận drift, các phiên của đoạn test)."""
    setup = Setup.load(DESIGN)
    prepared = setup.prepared
    result = setup.run(MODEL, SEED, with_k0=False)
    events = result.drift_events
    saved = drift_events(DESIGN, MODEL, SEED)
    if not (events["timestamp"].reset_index(drop=True).equals(saved["timestamp"])
            and list(events["kinds"]) == list(saved["kinds"])):
        raise RuntimeError(f"mốc drift chạy lại khác drift_events.csv:\n{events}\n{saved}")
    return events, pd.DatetimeIndex(prepared.dates[prepared.test_idx])


def figure(events: pd.DataFrame, dates: pd.DatetimeIndex) -> Figure:
    gold, features, _ = load_snapshot()
    price = gold["gold_price"].loc[dates[0]:dates[-1]]
    vol = 100 * features["vol_20"].loc[dates[0]:dates[-1]]
    shown = events[(events["timestamp"] >= dates[0]) & (events["timestamp"] <= dates[-1])]

    fig = Figure(figsize=(WIDTH, 4.2), layout="constrained")
    top, bottom = fig.subplots(2, 1, sharex=True, height_ratios=[1.15, 1])
    for ax in (top, bottom):
        for date in shown["timestamp"]:
            ax.axvline(date, color=ORANGE, lw=1.1, zorder=2)

    top.plot(price.index, price.to_numpy(), color=INK2, lw=1.1, zorder=3)
    top.set_yscale("log")
    top.set_ylim(price.min() * 0.92, price.max() * 1.12)
    ticks = [t for t in (1000, 1500, 2000, 3000, 4000, 5000) if price.min() <= t <= price.max() * 1.05]
    top.yaxis.set_major_locator(FixedLocator(ticks))
    top.yaxis.set_minor_locator(NullLocator())
    top.yaxis.set_major_formatter(FuncFormatter(lambda v, _: count(int(round(v)))))
    top.set_ylabel("Giá vàng (USD/oz)")
    for date in shown["timestamp"]:
        top.text(date, 0.03, f" {date:%d/%m/%Y}", transform=top.get_xaxis_transform(), rotation=90, ha="right",
                 va="bottom", fontsize=7.5, color=ORANGE, zorder=6,
                 bbox={"boxstyle": "square,pad=0.1", "fc": SURFACE, "ec": "none", "alpha": 0.85})

    bottom.plot(vol.index, vol.to_numpy(), color=BLUE, lw=1.0, zorder=3)
    for date in shown["timestamp"]:
        bottom.plot(date, vol.loc[:date].iloc[-1], "o", ms=5.5, color=ORANGE, mec=SURFACE, mew=1.0, zorder=5)
    bottom.set_ylabel("Biến động 20 phiên (%/ngày)")
    bottom.set_ylim(0, vol.max() * 1.08)
    decimal_axis(bottom, 1)
    year_axis(bottom)
    bottom.set_xlim(dates[0], dates[-1])
    top.legend(handles=[Line2D([], [], color=ORANGE, lw=1.1, label="P3 phát hiện concept drift")],
               loc="upper left", handlelength=1.6)
    return fig


def main(out: Path = OUT) -> None:
    matplotlib.rcParams.update(style())
    events, dates = detected()
    print("P3 phát hiện drift (chạy lại, trùng drift_events.csv):")
    print(events.to_string(index=False))
    figure(events, dates).savefig(out, dpi=DPI)
    print("ghi", out)


if __name__ == "__main__":
    main()

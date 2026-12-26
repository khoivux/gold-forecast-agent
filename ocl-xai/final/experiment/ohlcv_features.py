"""Tạo bảng feature từ một file giá OHLCV (chỉ có giá vàng, không có biến vĩ mô) cho ``datasets.py add``.

Dùng cho dataset thử nghiệm phụ, ví dụ ``final/data/processed/Gold Price.csv`` (giá vàng INR, 2014–2026, cột
``Date, Price, Open, High, Low, Volume, Chg%``). Không đụng dataset chính, dự báo hằng ngày, web hay XAI.

Feature tại phiên t chỉ dùng dữ liệu đến hết phiên t (nhãn ``target_return`` = ln(P_{t+1}/P_t) do ``datasets.py``
tự tính từ ``gold_price``):

- 4 feature vàng, cùng công thức với data-pipeline (``features/formulas.py``, chép lại, không import):
  ``ret_1`` = ln(P_t/P_{t−1}), ``mom_2`` = ln(P_t/P_{t−2}), ``mom_5`` = ln(P_t/P_{t−5}),
  ``vol_20`` = độ lệch chuẩn (ddof = 1) của 20 ``ret_1`` gần nhất (cũng là σ chia nhãn);
- 4 feature OHLCV (chỉ ghi khi ``--set 8``): ``range_1`` = ln(High_t/Low_t), ``gap_1`` = ln(Open_t/P_{t−1}),
  ``close_loc`` = (P_t − Low_t)/(High_t − Low_t) (0,5 khi High = Low),
  ``volume_ratio_5_20`` = ln((TB khối lượng 5 phiên + 1)/(TB khối lượng 20 phiên + 1)).

Chạy từ ``ocl-xai/``::

    python -m final.experiment.ohlcv_features "final/data/processed/Gold Price.csv" --set 8 --out final/data/raw/gold_inr/features8.csv
    python -m final.experiment.datasets add final/data/raw/gold_inr/features8.csv --name gold_inr8 --sigma vol_20
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

GOLD = ["ret_1", "mom_2", "mom_5", "vol_20"]
OHLCV = ["range_1", "gap_1", "close_loc", "volume_ratio_5_20"]
VOL_WINDOW = 20
COLUMNS = {"Date": "date", "Price": "close", "Open": "open", "High": "high", "Low": "low", "Volume": "volume"}


def read_ohlcv(path: Path) -> pd.DataFrame:
    """Đọc file OHLCV, đổi tên cột, sắp xếp ngày tăng dần; báo lỗi nếu trùng ngày hoặc giá ≤ 0."""
    raw = pd.read_csv(path)
    missing = [c for c in COLUMNS if c not in raw.columns]
    if missing:
        raise ValueError(f"thiếu cột {missing}")
    frame = raw[list(COLUMNS)].rename(columns=COLUMNS)
    frame["date"] = pd.to_datetime(frame["date"])
    frame = frame.sort_values("date").set_index("date")
    if frame.index.has_duplicates:
        raise ValueError("trùng ngày")
    if (frame[["close", "open", "high", "low"]] <= 0).any().any():
        raise ValueError("giá ≤ 0")
    return frame.astype(float)


def build(frame: pd.DataFrame, feature_set: int) -> pd.DataFrame:
    """Bảng ``gold_price`` + feature (4 hoặc 8 cột), index ``date``."""
    price = frame["close"]
    r = np.log(price / price.shift(1))
    out = pd.DataFrame(index=frame.index)
    out["gold_price"] = price
    out["ret_1"] = r
    out["mom_2"] = np.log(price / price.shift(2))
    out["mom_5"] = np.log(price / price.shift(5))
    out["vol_20"] = r.rolling(VOL_WINDOW).std(ddof=1)
    if feature_set == 8:
        span = frame["high"] - frame["low"]
        out["range_1"] = np.log(frame["high"] / frame["low"])
        out["gap_1"] = np.log(frame["open"] / price.shift(1))
        out["close_loc"] = ((price - frame["low"]) / span.where(span > 0)).fillna(0.5)
        volume = frame["volume"]
        out["volume_ratio_5_20"] = np.log((volume.rolling(5).mean() + 1) / (volume.rolling(VOL_WINDOW).mean() + 1))
    return out


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("csv", type=Path)
    parser.add_argument("--set", type=int, choices=(4, 8), default=8, help="4 feature vàng hoặc 8 (thêm OHLCV)")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    table = build(read_ohlcv(args.csv), args.set)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.out.exists():
        raise FileExistsError(f"đã có {args.out}")
    table.to_csv(args.out, float_format="%.10g")
    names = GOLD + (OHLCV if args.set == 8 else [])
    print(f"→ {args.out}: {len(table)} phiên, {table.index[0]:%Y-%m-%d} → {table.index[-1]:%Y-%m-%d}, "
          f"{len(names)} feature: {', '.join(names)}")


if __name__ == "__main__":
    main()

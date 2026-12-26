"""Dữ liệu giả dùng chung cho test: chuỗi thô và bảng mức thô 14 cột."""
from __future__ import annotations

import numpy as np
import pandas as pd

from data_agent import config


def raw_series(n: int = 300, start: str = "2022-01-03") -> dict[str, pd.Series]:
    """Mỗi cột panel một chuỗi thô: giá/lãi suất theo ngày làm việc, GPR cả cuối tuần, CFTC theo thứ Ba."""
    rng = np.random.default_rng(1)
    bdays = pd.bdate_range(start, periods=n)
    early = pd.bdate_range(bdays[0] - pd.Timedelta(days=60), bdays[-1])
    all_days = pd.date_range(early[0], bdays[-1], freq="D")
    base = {"gold_price": 1800, "silver": 22, "real_yield": 1.0, "nominal_2y": 3.0, "effr": 2.5, "dxy": 100,
            "breakeven": 2.2, "oil": 70, "sp500": 4000, "gpr": 100, "gpr_threat": 90, "gpr_act": 80,
            "gld_tonnes": 900, "cftc_net": 0.3}
    out = {}
    for name in config.PANEL_SOURCES:
        if name == "gold_price":
            idx = bdays
        elif name.startswith("gpr"):
            idx = all_days
        elif name == "cftc_net":
            idx = all_days[all_days.dayofweek == 1]
        else:
            idx = early
        walk = base[name] * np.exp(np.cumsum(rng.normal(0, 0.006, len(idx))))
        out[name] = pd.Series(np.round(walk, 6), index=idx)
    return out

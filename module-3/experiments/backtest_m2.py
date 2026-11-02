"""What investing on M2's daily forecast would have earned: last six months, and 2009 on.

Not a model experiment - a translation of the forecast into money, the way the
return-predictability literature reports economic value (Campbell & Thompson
2008). Rules fixed before computing (results/preregistration.log):

* Signal on day t: the sign of M2's forecast of r(t -> t+1). M2 is the chosen
  log-return model (pretrained 2003-2008, online), original dataset.
* Traded asset: GLD at its 16:00 ET close. M2's inputs on day t are gold's
  13:30 ET settlement plus series lagged a day, so the signal exists before
  GLD closes - the trade could really be placed. GC=F settlement-to-settlement
  is shown alongside, idealised (no time to trade at the price that made the
  signal) and carrying the unadjusted contract roll found by data_audit.py.
* Strategies: buy and hold; long/short on the sign; long/flat on the sign.
* Costs: 0 and 0.02% per unit of position change.

    python experiments/backtest_m2.py
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")

from data_io.align import load                                     # noqa: E402
from experiments.data_audit import gld_close                       # noqa: E402
from experiments.fix_scaling import run_task                       # noqa: E402
from experiments.select_return_model import ORIGINAL               # noqa: E402

COSTS = (0.0, 0.0002)
START_FULL = pd.Timestamp("2009-01-01")


def strategies(signal: np.ndarray) -> dict[str, np.ndarray]:
    return {"Mua va giu": np.ones_like(signal), "Mua/ban khong theo dau": np.where(signal > 0, 1.0, -1.0),
            "Mua/dung ngoai": np.where(signal > 0, 1.0, 0.0)}


def report(asset_ret: pd.Series, signal: pd.Series, label: str) -> pd.DataFrame:
    """Simple returns of each strategy on asset_ret (t -> t+1), held from day t's close."""
    rows = []
    r = asset_ret.to_numpy()
    for name, pos in strategies(signal.to_numpy()).items():
        trades = np.abs(np.diff(np.r_[0.0, pos]))
        for cost in COSTS:
            daily = pos * r - cost * trades
            wealth = np.cumprod(1 + daily)
            peak = np.maximum.accumulate(wealth)
            rows.append({"giai doan": label, "chien luoc": name, "phi %": 100 * cost,
                         "loi nhuan %": 100 * (wealth[-1] - 1),
                         "10.000 USD thanh": 10_000 * wealth[-1],
                         "sut giam lon nhat %": 100 * (wealth / peak - 1).min(),
                         "so lan doi vi the": int((trades > 0).sum()),
                         "phien thang %": 100 * np.mean(daily[pos != 0] > 0) if (pos != 0).any() else np.nan})
    return pd.DataFrame(rows)


def main() -> None:
    config = yaml.safe_load((ROOT / "config/online_config.yaml").read_text(encoding="utf-8"))
    pred, _ = run_task("return", config, load(ORIGINAL), None)
    signal = pred["M2"]
    gld = gld_close()
    gld_next = np.log(gld).diff().shift(-1)                       # GLD close t -> close t+1
    gc_next = pred["y_true"]                                      # GC=F settlement t -> t+1

    last = signal.index[-1]
    start_6m = last - pd.DateOffset(months=6)
    tables = []
    for label, start in (("6 thang cuoi", start_6m), ("2009 -> het", START_FULL)):
        for asset, ret in (("GLD (thuc hien duoc)", gld_next), ("GC=F (ly tuong hoa)", gc_next)):
            both = pd.DataFrame({"s": signal, "r": ret.reindex(signal.index)}).dropna()
            both = both[both.index >= start]
            simple = np.expm1(both["r"])
            t = report(simple, both["s"], f"{label}: {both.index[0].date()} -> {both.index[-1].date()}"
                                          f" ({len(both)} phien), {asset}")
            tables.append(t)
            print(f"\n{t['giai doan'].iloc[0]} | M2 du bao tang {100 * np.mean(both['s'] > 0):.0f}% so phien")
            print(t.drop(columns="giai doan").round(2).to_string(index=False))
    pd.concat(tables).to_csv(ROOT / "results" / "backtest_m2.csv", index=False)
    print("\nWrote -> results/backtest_m2.csv")


if __name__ == "__main__":
    main()

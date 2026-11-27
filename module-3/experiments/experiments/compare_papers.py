"""Put the reference papers' numbers next to the naive forecast on THEIR test windows.

The ten gold papers in docs/Report - KhanhDQ/Tai lieu tham khao report errors on
the price level (USD, MAPE, R^2 of price). None of them reports the forecast
"tomorrow's price = today's price" on the same window, so a reader cannot tell
whether a MAPE of 1.5% is good. This script rebuilds each paper's test window
from its stated dates and split ratio on our COMEX series, and scores three
forecasts there, all converted to the price level:

    B1  naive            P_hat(t+1) = P(t)
    B0  historical mean  P_hat(t+1) = P(t) * exp(mean of past log returns)
    M2  chosen config    P_hat(t+1) = P(t) * exp(M2 return forecast)

M2 and B0 come from the same prequential run as experiments/final_metrics.py
(no lookahead; tuned on 2003-2008 only). Windows are approximations whenever a
paper gives only a split ratio; each row states how it was built. Our series is
COMEX futures (GC=F), not LBMA or GLD, so USD levels differ by a few dollars;
percentage errors are comparable.

Two extra checks reproduce evaluation choices seen in the papers:
  * the "directional accuracy" of one paper, defined against the window mean;
  * a same-day regression of gold on silver/S&P/oil/DXY with a random 80/20
    split, which yields R^2 near 0.99 without forecasting anything.

    python experiments/compare_papers.py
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
from experiments.final_metrics import run                          # noqa: E402

ARMS = ("B1", "B0", "M2")


def tail_window(index, start, end, share):
    """Last `share` of the trading days in [start, end] -> (first, last) date."""
    days = index[(index >= start) & (index <= end)]
    first = days[int(round(len(days) * (1 - share)))]
    return first, days[-1]


def price_table(pred, frame_index):
    """Rows indexed by TARGET date with actual and forecast next-day prices."""
    pos = np.searchsorted(frame_index, pred.index, side="right")
    keep = pos < len(frame_index)
    pred = pred[keep]
    out = pd.DataFrame(index=frame_index[pos[keep]])
    p = pred["price"].to_numpy()
    out["y"] = pred["y_true"].to_numpy()
    out["actual"] = p * np.exp(out["y"].to_numpy())
    out["prev"] = p
    for arm in ARMS:
        out[f"r_{arm}"] = pred[arm].to_numpy()
        out[f"f_{arm}"] = p * np.exp(pred[arm].to_numpy())
    return out


def score(tab):
    a = tab["actual"]
    row = {"n": len(tab), "mean_price": float(a.mean()), "up_share": float((tab["y"] > 0).mean())}
    sst = float(((a - a.mean()) ** 2).sum())
    for arm in ARMS:
        e = a - tab[f"f_{arm}"]
        row[f"{arm}_mae"] = float(e.abs().mean())
        row[f"{arm}_rmse"] = float(np.sqrt((e ** 2).mean()))
        row[f"{arm}_mape"] = float((e.abs() / a).mean() * 100)
        row[f"{arm}_smape"] = float((2 * e.abs() / (a.abs() + tab[f"f_{arm}"].abs())).mean() * 100)
        row[f"{arm}_r2_level"] = 1 - float((e ** 2).sum()) / sst
    row["M2_dir_acc"] = float((np.sign(tab["r_M2"]) == np.sign(tab["y"])).mean())
    return row


def windows(index):
    w = []
    w.append(("P02 PLOS ONE 2024 CNN-Bi-LSTM", pd.Timestamp("2017-03-09"),
              pd.Timestamp("2021-06-04"), "ngay test ghi trong bai"))
    a, b = tail_window(index, pd.Timestamp("2010-01-01"), pd.Timestamp("2021-09-30"), 0.10)
    w.append(("P04 arXiv 2512.22606 LSTM-MLP-GWO", a, b,
              "10% cuoi cua 01/2010-09/2021 (bai chi ghi ~10%)"))
    w.append(("P04b ca giai doan 2010-09/2021", pd.Timestamp("2010-01-01"),
              pd.Timestamp("2021-09-30"), "neu tap test lay ngau nhien"))
    a, b = tail_window(index, pd.Timestamp("2024-01-01"), pd.Timestamp("2025-10-31"), 0.15)
    w.append(("P03 DTISD 2026 TFA-Net", a, b, "15% cuoi cua 01/2024-10/2025 (70/15/15)"))
    a, b = tail_window(index, pd.Timestamp("2010-01-01"), pd.Timestamp("2020-12-31"), 0.20)
    w.append(("P05 ICCNCT 2026 CNN-LSTM-Attn", a, b,
              "20% cuoi cua 2010-2020 (bai ghi 'stratified 80/20')"))
    a, b = tail_window(index, pd.Timestamp("2008-01-02"), pd.Timestamp("2017-12-29"), 0.15)
    w.append(("P06 TQCEBT 2026 CNN-BiLSTM-BO", a, b, "15% cuoi cua 2008-2017 (70/15/15)"))
    w.append(("P07 SIML 2026 phan loai huong", pd.Timestamp("2023-04-28"),
              pd.Timestamp("2025-11-14"), "ngay test ghi trong bai (gia IDR, o day USD)"))
    for k, (s, e) in enumerate((("2017-01-01", "2018-12-31"), ("2019-01-01", "2020-12-31"),
                                ("2021-01-01", "2022-12-31"), ("2023-01-01", "2024-12-31")), 1):
        w.append((f"P08 IRASET 2026 fold {k}", pd.Timestamp(s), pd.Timestamp(e),
                  "fold 730 ngay lich, suy tu MAE/MAPE cua bai"))
    w.append(("P10 BTS-I2C 2025 LSTM+sentiment", pd.Timestamp("2025-08-07"),
              pd.Timestamp("2025-09-30"), "ngay test ghi trong bai (Table II)"))
    w.append(("Danh gia cua em 2009-2026", pd.Timestamp("2009-01-01"),
              pd.Timestamp("2026-12-31"), "toan bo giai doan danh gia module-3"))
    return w


def mean_level_direction(tab):
    """Paper P06's DA: sign(y - ybar) == sign(yhat - ybar), ybar = window mean."""
    ybar = tab["actual"].mean()
    s = np.sign(tab["actual"] - ybar)
    return {arm: float((np.sign(tab[f"f_{arm}"] - ybar) == s).mean()) for arm in ARMS}


def thresholded_direction(tab, thr=0.003):
    """Paper P07's labels: drop |move| <= 0.3%, Up = move > 0.3%."""
    move = np.exp(tab["y"]) - 1
    sub = tab[move.abs() > thr]
    up = (np.exp(sub["y"]) - 1) > thr
    p = float(up.mean())
    return {"n": len(sub), "always_up_acc": p, "always_up_f1": 2 * p / (1 + p),
            "M2_acc": float(((sub["r_M2"] > 0) == up).mean()),
            "B0_acc": float(((sub["r_B0"] > 0) == up).mean())}


def flat_from_start(tab):
    """MAPE if one froze the last pre-window price for the whole window."""
    p0 = tab["prev"].iloc[0]
    return float(((tab["actual"] - p0).abs() / tab["actual"]).mean() * 100)


def same_day_regression():
    """Paper P09's setup on our data: same-day predictors, random 80/20 split."""
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.model_selection import train_test_split
    raw = ROOT / "data" / "raw"
    cols = []
    for name in ("gold", "silver", "sp500", "oil", "dxy"):
        s = pd.read_csv(raw / f"{name}.csv", index_col=0, parse_dates=True).iloc[:, 0]
        cols.append(s.rename(name))
    df = pd.concat(cols, axis=1).dropna()
    df = df[(df.index >= "2008-01-02") & (df.index <= "2018-05-16")]
    x, y = df[["silver", "sp500", "oil", "dxy"]].to_numpy(), df["gold"].to_numpy()
    out = {}
    for label, shuffle in (("ngau nhien 80/20", True), ("theo thoi gian 80/20", False)):
        xa, xb, ya, yb = train_test_split(x, y, test_size=0.2, shuffle=shuffle,
                                          random_state=42 if shuffle else None)
        m = RandomForestRegressor(n_estimators=100, random_state=42).fit(xa, ya)
        e = yb - m.predict(xb)
        out[label] = (len(yb), 1 - float((e ** 2).sum()) / float(((yb - yb.mean()) ** 2).sum()))
    return out


def main() -> None:
    config = yaml.safe_load((ROOT / "config/online_config.yaml").read_text(encoding="utf-8"))
    frame = load(ROOT / config["data"]["processed_file"])
    pred, _, _ = run("return", config, frame)
    tab = price_table(pred, frame.index)

    rows = []
    print(f"\n{'Cua so':<36} {'tu':>10} {'den':>10} {'n':>5} {'gia TB':>7} "
          f"{'MAE B1':>7} {'MAE M2':>7} {'RMSE B1':>8} {'RMSE M2':>8} {'MAPE B1':>8} "
          f"{'MAPE M2':>8} {'SMAPE B1':>9} {'R2 B1':>7} {'R2 M2':>7} {'huong M2':>8}")
    for label, start, end, note in windows(frame.index):
        sub = tab[(tab.index >= start) & (tab.index <= end)]
        r = score(sub)
        r.update({"window": label, "start": sub.index[0].date(), "end": sub.index[-1].date(),
                  "note": note, "flat_mape": flat_from_start(sub)})
        rows.append(r)
        print(f"{label:<36} {str(r['start']):>10} {str(r['end']):>10} {r['n']:>5} "
              f"{r['mean_price']:7.0f} {r['B1_mae']:7.2f} {r['M2_mae']:7.2f} "
              f"{r['B1_rmse']:8.2f} {r['M2_rmse']:8.2f} {r['B1_mape']:7.3f}% "
              f"{r['M2_mape']:7.3f}% {r['B1_smape']:8.3f}% {r['B1_r2_level']:7.4f} "
              f"{r['M2_r2_level']:7.4f} {100 * r['M2_dir_acc']:7.1f}%")
        if label.startswith("P08"):
            print(f"{'':<38}MAPE neu giu nguyen gia dau fold ca 730 ngay: {r['flat_mape']:.2f}%")
        if label.startswith("P06"):
            da = mean_level_direction(sub)
            print(f"{'':<38}DA kieu bai (so voi gia TB cua cua so): "
                  + ", ".join(f"{k} {100 * v:.1f}%" for k, v in da.items()))
            r.update({f"{k}_da_vs_mean": v for k, v in da.items()})
        if label.startswith("P07"):
            th = thresholded_direction(sub)
            print(f"{'':<38}loc |bien dong|>0,3%: n={th['n']}, luon doan Tang: acc "
                  f"{th['always_up_acc']:.3f}, F1 {th['always_up_f1']:.3f}; "
                  f"M2 acc {th['M2_acc']:.3f}; B0 acc {th['B0_acc']:.3f}")
            r.update({f"thr_{k}": v for k, v in th.items()})

    print("\nHoi quy cung ngay (vang ~ bac, S&P, dau, DXY), RandomForest, 2008-01 -> 2018-05:")
    for label, (n, r2) in same_day_regression().items():
        print(f"  chia {label:<22} n_test={n:>4}  R2 = {r2:.4f}")
        rows.append({"window": f"P09 hoi quy cung ngay, chia {label}", "n": n, "r2_same_day": r2})

    pd.DataFrame(rows).to_csv(ROOT / "results" / "compare_papers.csv", index=False)
    print("\nWrote -> results/compare_papers.csv")


if __name__ == "__main__":
    main()

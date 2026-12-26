"""Audit of ocl-xai's processed dataset: is it good enough to stand as a dataset?

Checks, all printed and written to results/data_audit*.csv:

1. Coverage   rows, range, sessions per year, longest gap between sessions.
2. Staleness  per column, the share of sessions whose value repeats the
              previous session's (forward fill, holidays, stale quotes) and
              the longest run of identical values.
3. Outliers   gold log returns beyond 5 rolling standard deviations.
4. Futures roll  GC=F on Yahoo is the front-month contract spliced without
              adjustment. When the front month changes, the price jumps by the
              spread between contracts (the carry), which shows up as a return
              nobody earned. Gold's active months are Feb/Apr/Jun/Aug/Oct/Dec.
              GLD's closing price tracks spot gold and never rolls, so
              d = r(GC=F) - r(GLD) should spike on the switch days if the
              splice is unadjusted. Timing differs (COMEX settles 13:30 ET, GLD
              closes 16:00 ET), which adds noise but no systematic sign.
              A first pass assumed the switch at the end of the month before
              delivery and found nothing; the largest d in 2023-2024 sat on the
              FIRST business days of the delivery months, so the window is
              those days, and the size is checked against the carry implied
              by the Fed funds rate over two months (EFFR x 2/12).

5. Feature dependence  correlation matrix, variance inflation factor (VIF)
              and condition number of the 8 core inputs (ocl-xai) and of the
              22 data-pipeline inputs (module-2). Collinearity does not leak the
              future; it makes linear weights unstable, which matters for XAI.
6. Leakage    (a) the test suite (tests/test_leakage.py); (b) every input on
              day t against the return it is used to forecast (t -> t+1), the
              one after (t+1 -> t+2) and the same day's return. An input that
              leaked would correlate with the next return far beyond what the
              same input can do one day later.

    python experiments/data_audit.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from data_io.align import load                                     # noqa: E402

ROLL_MONTHS = (2, 4, 6, 8, 10, 12)     # active delivery months
ROLL_DAYS = 3                          # first business days of the month


def gld_close() -> pd.Series:
    sheet = pd.read_excel(ROOT / "data" / "raw" / "nguon_moi" / "gld" / "gld_historical_archive.xlsx",
                          sheet_name="US GLD Historical Archive")
    dates = pd.to_datetime(sheet["Date"], format="%d-%b-%Y", errors="coerce")
    close = pd.Series(pd.to_numeric(sheet["Closing Price"], errors="coerce").to_numpy(), index=dates)
    close = close[close.index.notna() & (close > 0)].sort_index()
    return close[~close.index.duplicated(keep="last")]


def vif(x: pd.DataFrame) -> pd.Series:
    """VIF_j = 1 / (1 - R^2 of input j on all the others), OLS with intercept."""
    out = {}
    values = x.to_numpy(dtype=float)
    for j, col in enumerate(x.columns):
        others = np.column_stack([np.ones(len(values)), np.delete(values, j, axis=1)])
        beta, *_ = np.linalg.lstsq(others, values[:, j], rcond=None)
        resid = values[:, j] - others @ beta
        r2 = 1 - resid @ resid / np.sum((values[:, j] - values[:, j].mean()) ** 2)
        out[col] = 1 / max(1 - r2, 1e-12)
    return pd.Series(out)


def core_inputs(frame: pd.DataFrame) -> pd.DataFrame:
    """The 8 core inputs exactly as the online builder produces them, day by day."""
    import yaml
    from features.online_features import OnlineFeatureBuilder
    config = yaml.safe_load((ROOT / "config/online_config.yaml").read_text(encoding="utf-8"))
    names = list(config["features"]["core_set"])
    builder, rows, days = OnlineFeatureBuilder(names), [], []
    for day, row in frame.iterrows():
        builder.update(row)
        if builder.ready():
            rows.append(builder.build())
            days.append(day)
    return pd.DataFrame(rows, index=days, columns=names)


def dependence_and_leakage(frame: pd.DataFrame) -> None:
    from experiments.module2_vs_current import module1_features
    core = core_inputs(frame)
    m1 = module1_features()
    m1_x = m1.drop(columns=["target_return", "gold_close"])
    m1_x = m1_x.loc[:, m1_x.std() > 0]                         # the 3 news columns are all 0
    print("\n5. PHU THUOC GIUA CAC FEATURE")
    for label, x in (("8 feature core (ocl-xai)", core), ("22 feature data-pipeline (module-2, bo 3 cot tin = 0)", m1_x)):
        corr = x.corr()
        pairs = corr.where(np.triu(np.ones(corr.shape, dtype=bool), 1)).stack()
        z = (x - x.mean()) / x.std()
        cond = np.linalg.cond(z.to_numpy())
        v = vif(x).sort_values(ascending=False)
        print(f"   {label}: so dieu kien {cond:.1f}; VIF lon nhat " +
              ", ".join(f"{k} {val:.1f}" for k, val in v.head(4).items()))
        top = pairs.abs().sort_values(ascending=False).head(5)
        print("     cap tuong quan manh nhat: " +
              ", ".join(f"{a}~{b} {pairs[(a, b)]:+.2f}" for a, b in top.index))
        v.to_csv(ROOT / "results" / f"data_audit_vif_{'core' if x is core else 'module1'}.csv")

    print("\n6. RO RI (LEAKAGE)")
    import subprocess
    test = subprocess.run([sys.executable, "-m", "pytest", "-q", str(ROOT / "tests")],
                          capture_output=True, text=True, cwd=ROOT)
    print(f"   (a) tests/test_leakage.py: {test.stdout.strip().splitlines()[-1]}")
    r = np.log(frame["gold_price"]).diff()
    target = r.shift(-1)                                       # what day t's inputs forecast
    rows = []
    for label, x, y_next in (("core", core, target),
                             ("data-pipeline", m1_x, np.log1p(m1["target_return"]))):
        for col in x.columns:
            df = pd.DataFrame({"x": x[col], "next": y_next.reindex(x.index),
                               "after": y_next.reindex(x.index).shift(-1),
                               "same": r.reindex(x.index)}).dropna()
            rows.append({"bo": label, "feature": col, "corr cung ngay": df["x"].corr(df["same"]),
                         "corr ngay can du bao": df["x"].corr(df["next"]),
                         "corr ngay sau nua": df["x"].corr(df["after"])})
    leak = pd.DataFrame(rows)
    worst = leak.reindex(leak["corr ngay can du bao"].abs().sort_values(ascending=False).index).head(6)
    print("   (b) tuong quan voi loi suat (6 feature co |corr ngay can du bao| lon nhat):")
    print(worst.round(3).to_string(index=False))
    leak.to_csv(ROOT / "results" / "data_audit_leakage.csv", index=False)


def main() -> None:
    frame = load(ROOT / "data" / "processed" / "gold_daily.csv")
    print(f"1. PHU DU LIEU: {len(frame)} phien x {frame.shape[1]} cot, "
          f"{frame.index[0].date()} -> {frame.index[-1].date()}")
    per_year = frame.groupby(frame.index.year).size()
    gaps = frame.index.to_series().diff().dt.days
    print(f"   phien/nam: min {per_year.iloc[1:-1].min()} max {per_year.iloc[1:-1].max()} "
          f"(bo nam dau/cuoi); khoang trong dai nhat {int(gaps.max())} ngay ({gaps.idxmax().date()})")

    print("\n2. DUNG IM (gia tri bang phien truoc):")
    stale = []
    for col in frame.columns:
        s = frame[col]
        same = s.eq(s.shift())
        runs = same.groupby((~same).cumsum()).sum()
        stale.append({"cot": col, "ty le lap %": 100 * same.mean(), "chuoi lap dai nhat": int(runs.max())})
    stale = pd.DataFrame(stale).set_index("cot")
    print(stale.round(2).to_string())

    r = np.log(frame["gold_price"]).diff()
    z = r / r.rolling(250, min_periods=60).std().shift(1)
    out = r[z.abs() > 5]
    print(f"\n3. NGOAI LAI vang (|r| > 5 do lech chuan 250 phien truoc): {len(out)} phien")
    for day, val in out.items():
        print(f"   {day.date()}  r = {100 * val:+.2f}%  (z = {z[day]:+.1f})")

    gld = gld_close()
    both = pd.DataFrame({"gc": frame["gold_price"], "gld": gld.reindex(frame.index)}).dropna()
    d = (np.log(both["gc"]).diff() - np.log(both["gld"]).diff()).dropna()
    idx = d.index
    # the first sessions of a delivery month = the window in which Yahoo switches contract
    order = idx.to_series().groupby([idx.year, idx.month]).cumcount().to_numpy()
    roll_window = np.isin(idx.month, ROLL_MONTHS) & (order < ROLL_DAYS)
    print(f"\n4. NOI HOP DONG GC=F (doi chieu GLD, {len(d)} phien {idx[0].date()} -> {idx[-1].date()}):")
    print(f"   d = r(GC=F) - r(GLD): TB cua so roll {100 * d[roll_window].mean():+.4f}%/phien "
          f"({roll_window.sum()} phien) | TB ngay khac {100 * d[~roll_window].mean():+.4f}%/phien")
    big = d[d.abs() > 4 * d.std()]
    in_roll = roll_window[np.isin(idx, big.index)]
    print(f"   |d| > 4 sd: {len(big)} phien, trong do {int(in_roll.sum())} nam trong cua so roll "
          f"(cua so chiem {100 * roll_window.mean():.1f}% so phien)")
    by_year = pd.DataFrame({"roll": d[roll_window].groupby(idx[roll_window].year).sum(),
                            "khac": d[~roll_window].groupby(idx[~roll_window].year).sum()})
    print("   Tong d theo nam (% log): cot roll = phan 'nhay' do noi hop dong; cot khac = phan troi nguoc giua cac lan roll")
    print((100 * by_year).round(2).T.to_string())

    # size of each switch against the carry: sum d over each window, compare with EFFR x 2/12
    from data_io.drivers import load_effr
    effr = load_effr(ROOT / "data" / "raw" / "nguon_moi" / "fedfunds" / "effr_nyfed.csv")
    win = pd.Series(d[roll_window].to_numpy(), index=idx[roll_window])
    per_roll = win.groupby([win.index.year, win.index.month]).sum()
    first_day = [pd.Timestamp(y, m, 1) for y, m in per_roll.index]
    carry = np.array([effr.asof(t) for t in first_day]) / 100 * 2 / 12
    ok = np.isfinite(carry)
    slope = np.polyfit(carry[ok], per_roll.to_numpy()[ok], 1)
    corr = np.corrcoef(carry[ok], per_roll.to_numpy()[ok])[0, 1]
    high = carry > 0.006
    print(f"   Moi lan roll ({ok.sum()} lan): tong d trong cua so ~ {slope[0]:.2f} x carry + {100 * slope[1]:+.3f}% "
          f"(tuong quan {corr:.2f}); khi carry > 0.6%: TB tong d {100 * per_roll[high].mean():+.2f}% "
          f"so voi carry TB {100 * carry[high].mean():.2f}% ({high.sum()} lan)")

    dependence_and_leakage(frame)

    stale.to_csv(ROOT / "results" / "data_audit_stale.csv")
    by_year.to_csv(ROOT / "results" / "data_audit_roll.csv")
    print("\nWrote -> results/data_audit_stale.csv, results/data_audit_roll.csv")


if __name__ == "__main__":
    main()

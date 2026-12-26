"""Round 25: head to head with Gupta & Pierdzioch (2022, Resources Policy 77, 102681).

The one credible gold-volatility paper built on the same data source as rounds
21 and 24 — Risk Lab realized volatility of COMEX gold futures (5-minute
subsampled), 2000-01-05 to 2019-11-27. Their model is HAR-RV on volatility
*levels* with RV_w = mean over t-5..t-1 and RV_m = mean over t-22..t-1, the
target for h > 1 is the average over the horizon, and OLS is run on a rolling
window of 250 observations. Their Table 1 (gold, HAR plus five climate-risk
factors, full sample) reports adjusted R^2 of 0.5220 / 0.7049 / 0.7029 for
h = 1 / 5 / 22.

Part A rebuilds their HAR on the same sample and checks the R^2 — a data check.
Part B puts this project's models against their benchmark on THEIR target and
loss, over the overlap of their sample and this project's evaluation period
(2009-01 to 2019-11-27). Log-variance forecasts are converted to volatility as
sqrt(252 exp(y_hat)) and every model, the benchmark included, is multiplied by
the same causal level factor. Criteria were logged before running.

Post-hoc (after Part A missed the paper's R^2 by up to 0.065): Risk Lab's QMLE
column reproduces the paper's R^2 within 0.02, so the paper most likely used it.
``--column qmle`` reruns everything on that column as a robustness check.

    python experiments/vs_gupta_pierdzioch.py
    python experiments/vs_gupta_pierdzioch.py --column qmle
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

import experiments.literature_rv as L                              # noqa: E402
import experiments.m2_on_risklab as M                              # noqa: E402
from experiments.regime_library import task_setup                  # noqa: E402

PAPER_START, PAPER_END = pd.Timestamp("2000-01-05"), pd.Timestamp("2019-11-27")
PAPER_R2 = {1: 0.5220, 5: 0.7049, 22: 0.7029}
WINDOW = 250


def har_design(vol: np.ndarray, h: int):
    """Their HAR: RV_t, mean over t-5..t-1, mean over t-22..t-1; target mean over t+1..t+h."""
    n = len(vol)
    x = np.full((n, 4), np.nan)
    y = np.full(n, np.nan)
    for i in range(22, n):
        x[i] = [1.0, vol[i], vol[i - 5:i].mean(), vol[i - 22:i].mean()]
        if i + h < n:
            y[i] = vol[i + 1:i + 1 + h].mean()
    return x, y


def adj_r2(x, y):
    ok = np.all(np.isfinite(x), axis=1) & np.isfinite(y)
    a, b = x[ok], y[ok]
    beta = np.linalg.lstsq(a, b, rcond=None)[0]
    e = b - a @ beta
    r2 = 1 - (e @ e) / ((b - b.mean()) @ (b - b.mean()))
    n, k = a.shape
    return 1 - (1 - r2) * (n - 1) / (n - k), int(n)


def ols_forecast(x, y, h, eval_mask, window=None):
    """At each eval step, OLS on matured rows (j <= i - h), last ``window`` of them if given."""
    out = np.full(len(y), np.nan)
    rows = [j for j in range(len(y)) if np.all(np.isfinite(x[j])) and np.isfinite(y[j])]
    rows = np.array(rows)
    for i in np.flatnonzero(eval_mask):
        use = rows[rows <= i - h]
        if window is not None:
            use = use[-window:]
        if len(use) < 30 or not np.all(np.isfinite(x[i])):
            continue
        beta = np.linalg.lstsq(x[use], y[use], rcond=None)[0]
        out[i] = x[i] @ beta
    return out


def level_correct(actual, fc, h):
    c = pd.Series(actual / fc).expanding().mean().shift(h).fillna(1.0).to_numpy()
    return fc * c


def main() -> None:
    config = yaml.safe_load((ROOT / "config/online_config.yaml").read_text(encoding="utf-8"))
    column = sys.argv[sys.argv.index("--column") + 1] if "--column" in sys.argv else "rv5"
    suffix = "" if column == "rv5" else f"_{column}"
    print(f"Cot Risk Lab: {column}")

    # ---------------- Part A: their HAR on their sample ----------------------
    rl = pd.read_csv(ROOT / "data" / "raw" / "risklab_gc.csv", index_col=0, parse_dates=True)
    rl = rl[(rl.index >= PAPER_START - pd.Timedelta(days=45)) & (rl.index <= PAPER_END) & (rl[column] > 0)]
    vol_a = rl[column].to_numpy()
    print(f"Phan A -- HAR cua bai tren Risk Lab {PAPER_START.date()} -> {PAPER_END.date()}")
    rows_a = []
    for h in (1, 5, 22):
        x, y = har_design(vol_a, h)
        keep = rl.index >= PAPER_START
        r2, n = adj_r2(x[keep], y[keep])
        rows_a.append({"h": h, "adj_r2_ours": r2, "adj_r2_paper_with_climate": PAPER_R2[h], "n": n})
        print(f"  h={h:<2} adj R2 HAR (em dung lai) {r2:.4f}   bai bao (HAR + 5 bien khi hau) "
              f"{PAPER_R2[h]:.4f}   n={n}")

    # ---------------- Part B: head to head on their target -------------------
    cfg, names29, _, _, _, _ = task_setup("volatility", config)
    names32 = names29 + M.RV_FEATURES
    frame, _ = M.joined_frame(config, column)
    vol = np.sqrt(252.0 * frame["rl_v"].to_numpy())
    lv22 = frame["rlvm"].to_numpy()
    lv = {1: frame["rlvd"].to_numpy() + lv22, 5: frame["rlvw"].to_numpy() + lv22}
    v = frame["rl_v"].to_numpy()

    rows_b, tests = [], []
    print(f"\nPhan B -- doi dau tren nhan cua bai, 2009-01 -> {PAPER_END.date()}")
    for h in (1, 5, 22):
        x_lvl, y_lvl = har_design(vol, h)
        eval_mask = ((frame.index >= M.EVAL_START) & (frame.index <= PAPER_END)
                     & np.isfinite(y_lvl))
        fc = {"HAR muc, truot 250 (bai)": ols_forecast(x_lvl, y_lvl, h, eval_mask, WINDOW),
              "HAR muc, mo rong": ols_forecast(x_lvl, y_lvl, h, eval_mask)}

        y_log = np.full(len(frame), np.nan)
        for i in range(len(frame) - h):
            y_log[i] = np.log(v[i + 1:i + 1 + h].mean())
        mask_log = (frame.index >= M.EVAL_START) & np.isfinite(y_log)
        x_log = np.column_stack([np.ones(len(frame)), lv[1], lv[5], lv22])
        fc["HAR-log, mo rong"] = np.sqrt(252.0 * np.exp(L.ols_expanding(x_log, y_log, h, mask_log)))

        p32 = M.one_pass(frame, names32, h, cfg, config, {"M2": "M2-32"})
        r32 = M.one_pass(frame, names32, h, cfg, config, {"RLS": "RLS-32"}, freeze=M.FREEZE)
        for name, pred, col in (("M2-32", p32, "M2-32"), ("RLS-32", r32, "RLS-32")):
            s = (pred[col] + frame["rlvm"].reindex(pred.index)).reindex(frame.index)
            fc[name] = np.sqrt(252.0 * np.exp(s.to_numpy()))

        ok = eval_mask & np.all([np.isfinite(f) for f in fc.values()], axis=0)
        actual = y_lvl[ok]
        lag = max(5, h)
        losses = {}
        for name, f in fc.items():
            g = level_correct(actual, f[ok], h)
            e = actual - g
            q = actual ** 2 / g ** 2
            losses[name] = {"sq": e ** 2, "abs": np.abs(e), "qlike": q - np.log(q) - 1}
            rows_b.append({"h": h, "model": name, "n": int(ok.sum()),
                           "mse": float(np.mean(e ** 2)), "mae": float(np.mean(np.abs(e))),
                           "qlike": float(np.mean(q - np.log(q) - 1)),
                           "oos_r2": 1 - float(np.sum(e ** 2) / np.sum((actual - actual.mean()) ** 2))})
        bench = "HAR muc, truot 250 (bai)"
        print(f"\n  h = {h}  ({int(ok.sum())} phien)")
        print(f"  {'':<26} {'MSE':>9} {'MAE':>8} {'QLIKE':>8} {'R2 OOS':>7}   so voi HAR cua bai (MSE)")
        for r in [r for r in rows_b if r["h"] == h]:
            name = r["model"]
            if name == bench:
                note = ""
            else:
                gain = 1 - losses[name]["sq"].mean() / losses[bench]["sq"].mean()
                p = L.hac_dm(losses[name]["sq"], losses[bench]["sq"], lag)
                gq = 1 - losses[name]["qlike"].mean() / losses[bench]["qlike"].mean()
                pq = L.hac_dm(losses[name]["qlike"], losses[bench]["qlike"], lag)
                verdict = "THANG" if gain > 0 and p < 0.05 else "THUA" if gain < 0 and p < 0.05 else "ngang"
                note = f"{100 * gain:+6.2f}% (p={p:.4f}) {verdict}; QLIKE {100 * gq:+6.2f}% (p={pq:.4f})"
                tests.append({"h": h, "model": name, "gain_mse": gain, "p_mse": p,
                              "gain_qlike": gq, "p_qlike": pq, "verdict": verdict})
            print(f"  {name:<26} {r['mse'] * 1e4:9.3f} {r['mae'] * 100:8.4f} {r['qlike']:8.4f} "
                  f"{r['oos_r2']:7.3f}   {note}")
    print("\n  (MSE x 1e4; MAE tinh bang diem % vol nam hoa)")
    pd.DataFrame(rows_a).to_csv(ROOT / "results" / f"vs_gupta_pierdzioch_partA{suffix}.csv", index=False)
    pd.DataFrame(rows_b).to_csv(ROOT / "results" / f"vs_gupta_pierdzioch{suffix}.csv", index=False)
    pd.DataFrame(tests).to_csv(ROOT / "results" / f"vs_gupta_pierdzioch_dm{suffix}.csv", index=False)
    print("Wrote -> results/vs_gupta_pierdzioch*.csv")


if __name__ == "__main__":
    main()

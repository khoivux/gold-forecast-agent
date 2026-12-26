"""HAR-RV as a benchmark for the volatility task — the one the literature uses (round 20).

Every credible gold-volatility study read for the thesis (Demirer et al. 2019,
Bonato et al. 2021, Gupta & Pierdzioch 2022, Luo et al. 2022) measures its
model against HAR-RV (Corsi, 2009). This project had compared M2 with B1, B0
and the GARCH family only. The online models already *use* HAR components as
features; what was missing is the classical HAR itself: an OLS regression on
daily, weekly and monthly volatility, refitted on all past data.

Fairness, as in compare_garch.py:

* OLS on an **expanding window from 2003**, refitted **every session**, using
  only labels that have matured (emitted at least five sessions earlier).
* Scored on **exactly M2's target**, ln(sd of next 5 returns / sd of last 20),
  on the same sessions, against the same B1 and B0.
* Two forms, both reported, chosen before running (results/preregistration.log):
    HAR-log  ln sd_next5 ~ ln|r_t| + ln sd_5 + ln sd_22     (sd = root mean r^2)
    HAR-lvl  var_next5   ~ r_t^2   + mean r^2 (5) + mean r^2 (22)

Losses: MAE and RMSE on the log ratio (the project's metrics) and QLIKE on the
variance, raw and after a level correction that multiplies every model's
variance forecast by the expanding mean of realised/forecast (matured only).
QLIKE punishes under-prediction hard, and a model fitted on log volatility
forecasts the median, not the mean, of the variance — the correction removes
that level bias so QLIKE ranks the models on their dynamics.

    python experiments/compare_har.py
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
from metrics import inference                                      # noqa: E402

H, PAST, MIN_ROWS = 5, 20, 250


def har_rows(prices):
    """Features and labels for every emission step i, aligned with M2's target."""
    r = np.diff(np.log(prices), prepend=np.nan)          # r[i] = ln(P_i / P_{i-1})
    n = len(prices)
    rows = {}
    for i in range(22, n):
        past = r[i - PAST + 1:i + 1]
        sd20 = np.std(past, ddof=1)
        d, w, m = abs(r[i]), np.sqrt(np.mean(r[i - 4:i + 1] ** 2)), np.sqrt(np.mean(r[i - 21:i + 1] ** 2))
        row = {"sd20": sd20, "x_log": [1.0, np.log(max(d, 1e-4)), np.log(w), np.log(m)],
               "x_lvl": [1.0, d ** 2, w ** 2, m ** 2]}
        if i + H < n:
            sd_next = np.std(r[i + 1:i + H + 1], ddof=1)
            if sd_next > 1e-12 and sd20 > 1e-12:
                row.update(y_log=np.log(sd_next), y_lvl=sd_next ** 2,
                           y=np.log(sd_next / sd20))
        rows[i] = row
    return rows


def expanding_ols(rows, positions):
    """Forecast for each emission position, OLS on labels matured by then."""
    k = 4
    acc = {f: [np.zeros((k, k)), np.zeros(k), 0] for f in ("log", "lvl")}
    out = {"HAR-log": {}, "HAR-lvl": {}}
    targets = set(positions)
    for i in sorted(rows):
        j = i - H                                          # label of j matures at i
        if j in rows and "y" in rows[j]:
            for f in ("log", "lvl"):
                x = np.asarray(rows[j][f"x_{f}"])
                acc[f][0] += np.outer(x, x)
                acc[f][1] += x * rows[j][f"y_{f}"]
                acc[f][2] += 1
        if i not in targets:
            continue
        sd20 = rows[i]["sd20"]
        for f in ("log", "lvl"):
            xtx, xty, cnt = acc[f]
            if cnt < MIN_ROWS:
                continue
            beta = np.linalg.solve(xtx + 1e-12 * np.eye(k), xty)
            yhat = float(np.asarray(rows[i][f"x_{f}"]) @ beta)
            if f == "log":
                out["HAR-log"][i] = yhat - np.log(sd20)
            else:
                out["HAR-lvl"][i] = 0.5 * np.log(max(yhat, 1e-8)) - np.log(sd20)
    return out


def hac_dm(loss_a, loss_b, lag):
    """Diebold-Mariano on any loss differential, Newey-West variance."""
    d = np.asarray(loss_a) - np.asarray(loss_b)
    n, dbar = len(d), float(np.mean(d))
    c = d - dbar
    var = float(np.mean(c * c))
    for k in range(1, lag + 1):
        var += 2 * (1 - k / (lag + 1)) * float(np.mean(c[k:] * c[:-k]))
    from scipy.stats import norm
    stat = dbar / np.sqrt(var / n)
    return float(2 * (1 - norm.cdf(abs(stat)))), dbar


def qlike(rv, fv):
    q = rv / fv
    return q - np.log(q) - 1


def main() -> None:
    config = yaml.safe_load((ROOT / "config/online_config.yaml").read_text(encoding="utf-8"))
    frame = load(ROOT / config["data"]["processed_file"])
    pred, lag, _ = run("volatility", config, frame)
    pos = frame.index.get_indexer(pred.index)

    rows = har_rows(frame["gold_price"].to_numpy(dtype=float))
    har = expanding_ols(rows, pos)
    keep = np.array([p in har["HAR-log"] and p in har["HAR-lvl"] and "y" in rows[p] for p in pos])
    pred, pos = pred[keep], pos[keep]
    y = pred["y_true"].to_numpy()
    y_check = np.array([rows[p]["y"] for p in pos])
    assert np.allclose(y, y_check, atol=1e-9), "target mismatch with M2"

    fc = {a: pred[a].to_numpy() for a in ("B1", "B0", "M2")}
    fc["HAR-log"] = np.array([har["HAR-log"][p] for p in pos])
    fc["HAR-lvl"] = np.array([har["HAR-lvl"][p] for p in pos])

    sd20 = np.array([rows[p]["sd20"] for p in pos])
    rv = (sd20 * np.exp(y)) ** 2
    losses, table = {}, []
    for arm, f in fc.items():
        e = y - f
        fv = (sd20 * np.exp(f)) ** 2
        corr = pd.Series(rv / fv).expanding().mean().shift(H).to_numpy()
        ok = ~np.isnan(corr)
        losses[arm] = {"abs": np.abs(e), "sq": e ** 2, "qlike": qlike(rv, fv),
                       "qlike_c": np.where(ok, qlike(rv, fv * np.where(ok, corr, 1.0)), np.nan)}
        slope = np.polyfit(f, y, 1)[0] if np.std(f) > 0 else np.nan
        table.append({"model": arm, "n": len(y), "mae": float(np.mean(np.abs(e))),
                      "rmse": float(np.sqrt(np.mean(e ** 2))),
                      "qlike": float(np.mean(losses[arm]["qlike"])),
                      "qlike_corrected": float(np.nanmean(losses[arm]["qlike_c"])),
                      "mz_slope": float(slope)})
    out = pd.DataFrame(table).set_index("model")
    for col in ("mae", "rmse", "qlike", "qlike_corrected"):
        out[f"{col}_vs_B1"] = out[col] / out.loc["B1", col]

    print(f"\nBien dong h=5, {len(y)} phien {pred.index[0].date()} -> {pred.index[-1].date()}")
    print(f"{'':<8} {'MAE':>7} {'/B1':>6} {'RMSE':>7} {'/B1':>6} {'QLIKE':>7} {'/B1':>6} "
          f"{'QLIKE hc':>9} {'/B1':>6} {'MZ doc':>7}")
    for arm, r in out.iterrows():
        print(f"{arm:<8} {r.mae:7.4f} {r.mae_vs_B1:6.3f} {r.rmse:7.4f} {r.rmse_vs_B1:6.3f} "
              f"{r.qlike:7.4f} {r.qlike_vs_B1:6.3f} {r.qlike_corrected:9.4f} "
              f"{r.qlike_corrected_vs_B1:6.3f} {r.mz_slope:7.3f}")

    print("\nDiebold-Mariano (HAC lag %d), am = hang dau tot hon:" % lag)
    tests = []
    for a, b in (("M2", "HAR-log"), ("M2", "HAR-lvl"), ("HAR-log", "B1"), ("HAR-log", "B0")):
        line = {"a": a, "b": b}
        for loss in ("abs", "sq", "qlike", "qlike_c"):
            la, lb = losses[a][loss], losses[b][loss]
            ok = ~(np.isnan(la) | np.isnan(lb))
            p, dbar = hac_dm(la[ok], lb[ok], lag)
            line[f"p_{loss}"], line[f"d_{loss}"] = p, dbar
        p_abs = inference.diebold_mariano(pd.Series(y - fc[a]), pd.Series(y - fc[b]), lag)["p_value"]
        assert abs(p_abs - line["p_abs"]) < 1e-6
        tests.append(line)
        print(f"  {a:<8} vs {b:<8} " + "  ".join(
            f"{k}: d={line['d_' + k]:+.5f} p={line['p_' + k]:.4f}" for k in ("abs", "sq", "qlike", "qlike_c")))

    out.to_csv(ROOT / "results" / "compare_har.csv")
    pd.DataFrame(tests).to_csv(ROOT / "results" / "compare_har_dm.csv", index=False)
    print("\nWrote -> results/compare_har.csv, results/compare_har_dm.csv")


if __name__ == "__main__":
    main()

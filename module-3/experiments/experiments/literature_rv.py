"""Round 21: the method on the data the literature uses — 5-minute realized volatility.

Every credible gold-volatility study read for the thesis measures volatility
from intraday returns; this project's target uses five daily returns, a far
noisier proxy that pushes every loss ratio towards 1. Dacheng Xiu's Risk Lab
publishes the same kind of series for COMEX gold futures, and it is the source
Gupta & Pierdzioch (2022, Resources Policy) used. With it, three published
positive results can be checked directly and the project's online learner can
be put next to them on equal terms:

* HAR-RV (Corsi 2009) against a random walk — the literature's baseline fact;
* HAR + geopolitical risk (Gkillas, Gupta & Pierdzioch 2020, FRL);
* HAR + risk aversion of Bekaert, Engstrom & Xu (Demirer et al. 2019, NAJEF),
  who report 2.6% (absolute) / 4.0% (squared) lower loss than HAR at h = 5;
* ONL — the M2 recipe (SGD, Polyak 0.98, online shrinkage calibration, causal
  standardisation, seeded from a 2003-2008 batch fit) — and ONL with both
  extra predictors.

Target: y_h = ln(mean daily variance over t+1..t+h), h in {1, 5, 22}. OLS
models are refitted every session on an expanding window from 2003 using only
matured labels. Losses: squared error on the log target and QLIKE on the
variance; for QLIKE every model's variance forecast exp(y_hat) is multiplied by
the same causal level factor, so the ranking is about dynamics rather than the
log-normal bias. Criteria were logged in results/preregistration.log first.

    python experiments/literature_rv.py
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.stats import norm

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")

from data_io.download import fetch_bex, fetch_risklab              # noqa: E402
from learners.calibration import ShrinkageCalibrator                # noqa: E402
from learners.online import build_schema, make_learner, seed_linear_weights  # noqa: E402

START, EVAL_START = pd.Timestamp("2003-01-01"), pd.Timestamp("2009-01-01")
HORIZONS = (1, 5, 22)
HAR = ["lv1", "lv5", "lv22"]
EXTRA = {"HAR+GPR": ["lgpr"], "HAR+BEX": ["lbex"]}
RAW = ROOT / "data" / "raw"


def load_table() -> pd.DataFrame:
    """Risk Lab RV for GC, with GPR and BEX known by the previous calendar day."""
    rl_path, bex_path = RAW / "risklab_gc.csv", RAW / "bex.csv"
    if not rl_path.exists():
        fetch_risklab("GC").to_csv(rl_path, index_label="date")
    if not bex_path.exists():
        fetch_bex().to_csv(bex_path, index_label="date")
    rl = pd.read_csv(rl_path, index_col=0, parse_dates=True)
    bex = pd.read_csv(bex_path, index_col=0, parse_dates=True)["ra_bex"]
    gpr = pd.read_csv(RAW / "gpr.csv", index_col=0, parse_dates=True).iloc[:, 0]

    t = rl[rl.index >= START - pd.Timedelta(days=60)].copy()
    t = t[t["rv5"] > 0]
    v = t["rv5"] ** 2 / 252.0
    t["v"] = v
    t["lv1"] = np.log(v)
    t["lv5"] = np.log(v.rolling(5).mean())
    t["lv22"] = np.log(v.rolling(22).mean())
    prev = t.index - pd.Timedelta(days=1)
    t["lgpr"] = np.log1p(gpr.sort_index().asof(prev).to_numpy())
    t["lbex"] = np.log(bex.sort_index().asof(prev).to_numpy())
    t = t[t.index >= START].dropna(subset=HAR + ["lgpr", "lbex"])
    return t


def targets(t: pd.DataFrame, h: int) -> np.ndarray:
    v = t["v"].to_numpy()
    out = np.full(len(v), np.nan)
    for i in range(len(v) - h):
        out[i] = np.log(v[i + 1:i + 1 + h].mean())
    return out


def ols_expanding(x: np.ndarray, y: np.ndarray, h: int, eval_mask: np.ndarray) -> np.ndarray:
    """Forecast at each eval step from OLS on labels matured by then (j <= i - h)."""
    n, k = x.shape
    xtx, xty, cnt = np.zeros((k, k)), np.zeros(k), 0
    out = np.full(n, np.nan)
    for i in range(n):
        j = i - h
        if j >= 0 and np.isfinite(y[j]):
            xtx += np.outer(x[j], x[j])
            xty += x[j] * y[j]
            cnt += 1
        if eval_mask[i] and cnt > 250:
            out[i] = x[i] @ np.linalg.solve(xtx + 1e-10 * np.eye(k), xty)
    return out


def online_m2(t: pd.DataFrame, cols: list[str], y: np.ndarray, h: int,
              eval_mask: np.ndarray, config: dict) -> np.ndarray:
    """The M2 recipe on a relative target y - lv22, seeded from a 2003-2008 fit."""
    raw = t[cols].to_numpy(dtype=float)
    rel = y - t["lv22"].to_numpy()
    n, k = raw.shape

    # Causal standardisation: transform with statistics of rows before i.
    xs = np.zeros_like(raw)
    mean, m2, cnt = np.zeros(k), np.zeros(k), 0
    for i in range(n):
        sd = np.sqrt(m2 / max(cnt - 1, 1)) if cnt > 1 else np.ones(k)
        xs[i] = (raw[i] - mean) / np.where(sd > 1e-12, sd, 1.0) if cnt > 1 else 0.0
        cnt += 1
        delta = raw[i] - mean
        mean += delta / cnt
        m2 += delta * (raw[i] - mean)

    cfg = yaml.safe_load(yaml.safe_dump(config))
    tcfg = cfg["tasks"]["volatility"]
    cfg["learner"]["params"]["sgd"] = dict(tcfg.get("params", {}))
    cfg["learner"]["polyak"] = float(tcfg["polyak"])
    inner = make_learner("sgd", build_schema(cols), cfg, "ONL")
    model = ShrinkageCalibrator(inner, alpha=float(tcfg["calibration_alpha"]), name="ONL")

    first_eval = int(np.argmax(eval_mask))
    pre = [j for j in range(first_eval - h) if np.isfinite(rel[j])]
    a = np.column_stack([np.ones(len(pre)), xs[pre]])
    beta = np.linalg.lstsq(a, rel[pre], rcond=None)[0]
    seed_linear_weights(inner, beta[1:], beta[0])

    out = np.full(n, np.nan)
    for i in range(first_eval, n):
        j = i - h
        if j >= first_eval - h and np.isfinite(rel[j]):
            model.learn(xs[j], rel[j])
        if eval_mask[i]:
            out[i] = model.predict(xs[i]) + t["lv22"].iat[i]
    return out


def hac_dm(la, lb, lag):
    d = np.asarray(la) - np.asarray(lb)
    n, dbar = len(d), float(np.mean(d))
    c = d - dbar
    var = float(np.mean(c * c))
    for k in range(1, lag + 1):
        var += 2 * (1 - k / (lag + 1)) * float(np.mean(c[k:] * c[:-k]))
    return float(2 * (1 - norm.cdf(abs(dbar / np.sqrt(var / n)))))


def main() -> None:
    config = yaml.safe_load((ROOT / "config/online_config.yaml").read_text(encoding="utf-8"))
    t = load_table()
    print(f"Risk Lab GC: {len(t)} phien {t.index[0].date()} -> {t.index[-1].date()}")

    rows, tests = [], []
    for h in HORIZONS:
        y = targets(t, h)
        eval_mask = (t.index >= EVAL_START) & np.isfinite(y)
        fc = {"RW": t[{1: "lv1", 5: "lv5", 22: "lv22"}[h]].to_numpy()}
        ones = np.ones((len(t), 1))
        fc["HAR"] = ols_expanding(np.hstack([ones, t[HAR].to_numpy()]), y, h, eval_mask)
        for name, extra in EXTRA.items():
            fc[name] = ols_expanding(np.hstack([ones, t[HAR + extra].to_numpy()]), y, h, eval_mask)
        fc["ONL"] = online_m2(t, HAR, y, h, eval_mask, config)
        fc["ONL+GPR+BEX"] = online_m2(t, HAR + ["lgpr", "lbex"], y, h, eval_mask, config)

        ok = eval_mask & np.all([np.isfinite(f) for f in fc.values()], axis=0)
        yy, rv = y[ok], np.exp(y[ok])
        lag = max(5, h)
        losses = {}
        for name, f in fc.items():
            f = f[ok]
            e = yy - f
            fv = np.exp(f)
            c = pd.Series(rv / fv).expanding().mean().shift(h).fillna(1.0).to_numpy()
            q = rv / (fv * c)
            losses[name] = {"sq": e ** 2, "abs": np.abs(e), "qlike": q - np.log(q) - 1}
            rows.append({"h": h, "model": name, "n": int(ok.sum()),
                         "mse_log": float(np.mean(e ** 2)), "mae_log": float(np.mean(np.abs(e))),
                         "qlike": float(np.mean(losses[name]["qlike"])),
                         "mz_r2": float(np.corrcoef(f, yy)[0, 1] ** 2)})
        for a, b in (("HAR", "RW"), ("HAR+GPR", "HAR"), ("HAR+BEX", "HAR"),
                     ("ONL", "HAR"), ("ONL+GPR+BEX", "ONL"), ("ONL+GPR+BEX", "HAR")):
            line = {"h": h, "a": a, "b": b}
            for loss in ("sq", "qlike", "abs"):
                la, lb = losses[a][loss], losses[b][loss]
                line[f"gain_{loss}"] = 1 - float(np.mean(la)) / float(np.mean(lb))
                line[f"p_{loss}"] = hac_dm(la, lb, lag)
            line["verdict"] = ("thang" if line["gain_sq"] > 0 and line["gain_qlike"] > 0
                               and line["p_sq"] < 0.05 and line["p_qlike"] < 0.05 else
                               "thua" if line["gain_sq"] < 0 and line["gain_qlike"] < 0
                               and line["p_sq"] < 0.05 and line["p_qlike"] < 0.05 else "ngang")
            tests.append(line)

    res, dm = pd.DataFrame(rows), pd.DataFrame(tests)
    first = t.index[t.index >= EVAL_START][0].date()
    print(f"Danh gia tu {first}, n moi h: {res.groupby('h')['n'].first().to_dict()}\n")
    for h in HORIZONS:
        r = res[res.h == h].set_index("model")
        print(f"h = {h}")
        print(f"  {'':<12} {'MSE log':>8} {'MAE log':>8} {'QLIKE':>8} {'MZ-R2':>7}")
        for m, x in r.iterrows():
            print(f"  {m:<12} {x.mse_log:8.4f} {x.mae_log:8.4f} {x.qlike:8.4f} {x.mz_r2:7.4f}")
        for _, x in dm[dm.h == h].iterrows():
            print(f"  {x.a:>11} vs {x.b:<4}  giam MSE {100 * x.gain_sq:+6.2f}% (p={x.p_sq:.4f})  "
                  f"QLIKE {100 * x.gain_qlike:+6.2f}% (p={x.p_qlike:.4f})  "
                  f"MAE {100 * x.gain_abs:+6.2f}% (p={x.p_abs:.4f})  -> {x.verdict}")
        print()
    res.to_csv(ROOT / "results" / "literature_rv.csv", index=False)
    dm.to_csv(ROOT / "results" / "literature_rv_dm.csv", index=False)
    print("Wrote -> results/literature_rv.csv, results/literature_rv_dm.csv")


if __name__ == "__main__":
    main()

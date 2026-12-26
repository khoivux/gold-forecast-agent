"""Round 32: daily direction, forecast only on the days the model is surest.

Every day the log-return models are right about the direction 51-53% of the
time, which is what "always up" gets on gold. The question here is whether the
days with the *strongest* signal are more predictable than the rest - a
forecaster that abstains on weak days and is judged on the days it speaks.

Signals (existing forecasts, nothing retrained), each divided by vol20:
    M2   the chosen log-return model        RF   RF-OL from round 31 (seed 1)
    ENS  z(M2) + z(RF)                      TR   504-session mean return (R504)
Direction = sign of the signal. Day t is forecast only if |s_t| is at or above
the q-quantile of |s| over the evaluation days *before* t (causal, at least 250
of them); q in {0, .5, .7, .8} = coverage 100/50/30/20%.

The one tuned choice - which signal and which coverage - is made on gold's
validation years only (end of warm-up -> 2017), by the highest one-sided 95%
Wilson lower bound on selective accuracy. That configuration is then tested
once: gold 2018 -> 2026, and pooled over the ten assets of round 29. The bar is
the majority-direction rule on every day of the same period, max(up share,
1 - up share), which is stricter than "always up". Rules:
results/preregistration.log, round 32.

    python experiments/selective_direction.py
"""

from __future__ import annotations

import math
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.stats import binomtest, norm

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")

from data_io.align import load                                     # noqa: E402
from experiments.fix_scaling import run_task                       # noqa: E402
from experiments.rf_online_continual import run_rf                 # noqa: E402
from experiments.select_return_model import ASSETS, ORIGINAL, WINDOW, asset_frame  # noqa: E402

SIGNALS = ("M2", "RF", "ENS", "TR")
QUANTILES = (0.0, 0.5, 0.7, 0.8)
WARMUP = 250
VALID_END = pd.Timestamp("2017-12-31")
TEST_START = pd.Timestamp("2018-01-01")
EXCLUDE_STALE = ("bach kim", "palladium")


def signals(file: str | None) -> pd.DataFrame:
    """Realised return and the four signals for one asset, on the evaluation days."""
    config = yaml.safe_load((ROOT / "config/online_config.yaml").read_text(encoding="utf-8"))
    frame = asset_frame(load(ORIGINAL), file)
    pred, _ = run_task("return", config, frame, None)
    rf, _ = run_rf("return", list(config["features"]["core_set"]), 1, frame)
    r = np.log(frame["gold_price"]).diff()
    sigma = r.rolling(20).std(ddof=1).clip(lower=1e-4).reindex(pred.index)
    out = pd.DataFrame({"y": pred["y_true"], "B0": pred["B0"],
                        "M2": pred["M2"] / sigma,
                        "RF": rf["RF-OL"].reindex(pred.index) / sigma,
                        "TR": r.rolling(WINDOW).mean().reindex(pred.index) / sigma})
    scale = lambda s: s / s.expanding(min_periods=20).std()     # causal: values up to t
    out["ENS"] = scale(out["M2"]) + scale(out["RF"])
    return out.dropna()


def chosen_days(s: np.ndarray, q: float) -> np.ndarray:
    """True where the signal clears the q-quantile of the previous |signal| values."""
    a = np.abs(s)
    keep = np.zeros(len(a), dtype=bool)
    for i in range(WARMUP, len(a)):
        keep[i] = q == 0.0 or a[i] >= np.quantile(a[:i], q)
    return keep


def score(frame: pd.DataFrame, signal: str, q: float, period: np.ndarray) -> dict:
    up = frame["y"].to_numpy() > 0
    s = frame[signal].to_numpy()
    keep = chosen_days(s, q) & period
    days = period & (np.arange(len(s)) >= WARMUP)
    hits = int(((s[keep] > 0) == up[keep]).sum())
    n = int(keep.sum())
    share_up = float(up[days].mean())
    p0 = max(share_up, 1 - share_up)
    return {"n": n, "hits": hits, "coverage": n / max(int(days.sum()), 1), "p0": p0,
            "up_on_chosen": float(up[keep].mean()) if n else float("nan")}


def wilson_lower(hits: int, n: int, z: float = 1.645) -> float:
    if n == 0:
        return 0.0
    p = hits / n
    centre = p + z * z / (2 * n)
    margin = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (centre - margin) / (1 + z * z / n)


def line(label: str, m: dict) -> str:
    da = m["hits"] / m["n"] if m["n"] else float("nan")
    p = binomtest(m["hits"], m["n"], m["p0"], alternative="greater").pvalue if m["n"] else float("nan")
    return (f"  {label:<26} n={m['n']:>5} phu {100 * m['coverage']:5.1f}% | DA {100 * da:6.2f}% | "
            f"moc da so {100 * m['p0']:5.2f}% p={p:.4f} | 'luon tang' tren ngay chon {100 * m['up_on_chosen']:5.2f}%")


def pooled(rows: list[dict]) -> dict:
    n = sum(r["n"] for r in rows)
    hits = sum(r["hits"] for r in rows)
    expected = sum(r["n"] * r["p0"] for r in rows)
    var = sum(r["n"] * r["p0"] * (1 - r["p0"]) for r in rows)
    z = (hits - expected) / math.sqrt(var) if var > 0 else float("nan")
    return {"n": n, "hits": hits, "da": hits / n if n else float("nan"),
            "p0": expected / n if n else float("nan"), "p": float(1 - norm.cdf(z))}


def main() -> None:
    items = [("vang", None)] + list(ASSETS.items())
    with ProcessPoolExecutor(max_workers=4) as pool:
        futures = {name: pool.submit(signals, file) for name, file in items}
        frames = {name: f.result() for name, f in futures.items()}

    gold = frames["vang"]
    valid = (gold.index <= VALID_END)
    print(f"VANG kiem dinh: {gold.index[WARMUP].date()} -> {VALID_END.date()} (chon cau hinh tai day)")
    grid = []
    for sig in SIGNALS:
        for q in QUANTILES:
            m = score(gold, sig, q, valid)
            grid.append({"signal": sig, "q": q, **m, "da": m["hits"] / m["n"],
                         "wilson_lb": wilson_lower(m["hits"], m["n"])})
            print(line(f"{sig} phu {100 * (1 - q):.0f}%", m) + f" | can duoi {100 * grid[-1]['wilson_lb']:.2f}%")
    best = max(grid, key=lambda g: g["wilson_lb"])
    sig, q = best["signal"], best["q"]
    print(f"\n=> CAU HINH CHON (tren kiem dinh): {sig}, do phu {100 * (1 - q):.0f}%")

    print(f"\nKIEM TRA MOT LAN:")
    test_gold = score(gold, sig, q, gold.index >= TEST_START)
    print(line(f"(a) vang {TEST_START.year} -> {gold.index[-1].year}", test_gold))
    p_a = binomtest(test_gold["hits"], test_gold["n"], test_gold["p0"], alternative="greater").pvalue
    per_asset = {}
    for name, frame in frames.items():
        if name == "vang":
            continue
        per_asset[name] = score(frame, sig, q, np.ones(len(frame), dtype=bool))
        print(line(f"    {name}", per_asset[name]))
    b = pooled(list(per_asset.values()))
    print(f"  (b) gop 10 tai san: n={b['n']} DA {100 * b['da']:.2f}% vs moc {100 * b['p0']:.2f}% p={b['p']:.4f}")
    b2 = pooled([m for k, m in per_asset.items() if k not in EXCLUDE_STALE])
    print(f"      do nhay bo bach kim+palladium: n={b2['n']} DA {100 * b2['da']:.2f}% vs moc "
          f"{100 * b2['p0']:.2f}% p={b2['p']:.4f}")
    ok = p_a < 0.05 and b["p"] < 0.05
    print(f"\n=> CAI TIEN THAT (dang ky: p<0.05 o ca (a) va (b))? {'DAT' if ok else 'KHONG DAT'}")

    # After the registered test, at the user's request: a forecast EVERY day.
    # Strong days follow the chosen signal, every other day the sign of B0 (the
    # historical mean) - the benchmark forecaster, so no new choice is made.
    print("\nSAU DANG KY -- DU BAO MOI NGAY (ngay manh theo tin hieu, ngay khac theo dau B0):")
    every = []
    for name, frame in frames.items():
        up = frame["y"].to_numpy() > 0
        s = frame[sig].to_numpy()
        b0_up = frame["B0"].to_numpy() > 0
        call_up = np.where(chosen_days(s, q), s > 0, b0_up)
        live = np.arange(len(s)) >= WARMUP
        parts = ([("kiem dinh", live & (frame.index <= VALID_END)),
                  ("test", live & (frame.index >= TEST_START))]
                 if name == "vang" else [("toan bo", live)])
        for label, m in parts:
            n, hits, b0_hits = int(m.sum()), int((call_up == up)[m].sum()), int((b0_up == up)[m].sum())
            w = int(((call_up == up) & (b0_up != up) & m).sum())     # right where B0 is wrong
            l = int(((call_up != up) & (b0_up == up) & m).sum())
            p_vs_b0 = binomtest(w, w + l, 0.5, alternative="greater").pvalue if w + l else float("nan")
            every.append({"asset": name, "period": label, "n": n, "hits": hits, "b0_hits": b0_hits,
                          "always_up": float(up[m].mean()), "p_vs_b0": p_vs_b0})
            print(f"  {name:<13} {label:<9} n={n:>5} DA {100 * hits / n:6.2f}% | dau B0 {100 * b0_hits / n:6.2f}% "
                  f"| luon tang {100 * up[m].mean():6.2f}% | p vs B0 {p_vs_b0:.3f}")
    ev = pd.DataFrame(every)
    rest = ev[ev["asset"] != "vang"]
    print(f"  gop 10 tai san: DA {100 * rest.hits.sum() / rest.n.sum():.2f}% | dau B0 "
          f"{100 * rest.b0_hits.sum() / rest.n.sum():.2f}%")
    ev.to_csv(ROOT / "results" / "selective_direction_every_day.csv", index=False)

    print("\nCHAN DOAN (khong dung de chon): moi cau hinh tren (a) vang test va (b) gop 10 tai san")
    diag = []
    for g in grid:
        ta = score(gold, g["signal"], g["q"], gold.index >= TEST_START)
        tb = pooled([score(f, g["signal"], g["q"], np.ones(len(f), dtype=bool))
                     for k, f in frames.items() if k != "vang"])
        diag.append({"signal": g["signal"], "coverage": 1 - g["q"], "valid_da": g["da"],
                     "test_gold_da": ta["hits"] / ta["n"], "test_gold_p0": ta["p0"],
                     "assets_da": tb["da"], "assets_p0": tb["p0"], "assets_p": tb["p"]})
    diag = pd.DataFrame(diag)
    shown = diag.set_index(["signal", "coverage"])
    pct = [c for c in shown.columns if c != "assets_p"]
    shown[pct] = 100 * shown[pct]
    print(shown.round(4).to_string())
    pd.DataFrame(grid).to_csv(ROOT / "results" / "selective_direction_valid.csv", index=False)
    diag.to_csv(ROOT / "results" / "selective_direction_diag.csv", index=False)
    print("\nWrote -> results/selective_direction_valid.csv, results/selective_direction_diag.csv")


if __name__ == "__main__":
    main()

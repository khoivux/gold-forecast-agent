"""Round 21, post-hoc: why the M2 recipe loses to HAR on 5-minute realized volatility.

NOT pre-registered and not used to change any configuration — it explains a
pre-registered result. On Risk Lab RV the online learner (ONL) lost to HAR by
about 6% at h = 1 and 5. Two suspects: the online algorithm itself (first-order
SGD) or the causal standardisation, which rescales each feature with running
statistics so that the same raw value maps to a different input as years pass,
leaving earlier weights miscalibrated.

They are separated by crossing two online learners with three feature scalings:

* RLS — recursive least squares, an exact online form of expanding OLS that
  keeps only a k x k matrix, so any gap from HAR is caused by the scaling;
* M2  — the project's SGD recipe (Polyak 0.98, shrinkage calibration);
* raw features / standardisation frozen at the pretrain window / causal
  (expanding) standardisation as used by the project's feature builder.

    python experiments/literature_rv_diagnose.py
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
from learners.calibration import ShrinkageCalibrator                # noqa: E402
from learners.online import build_schema, make_learner, seed_linear_weights  # noqa: E402


def features(t, cols, scheme, first):
    raw = t[cols].to_numpy(dtype=float)
    if scheme == "raw":
        return raw
    if scheme == "frozen":
        return (raw - raw[:first].mean(0)) / raw[:first].std(0, ddof=1)
    n, k = raw.shape
    xs, mean, m2, cnt = np.zeros_like(raw), np.zeros(k), np.zeros(k), 0
    for i in range(n):
        sd = np.sqrt(m2 / max(cnt - 1, 1)) if cnt > 1 else np.ones(k)
        xs[i] = (raw[i] - mean) / np.where(sd > 1e-12, sd, 1.0) if cnt > 1 else 0.0
        cnt += 1
        delta = raw[i] - mean
        mean += delta / cnt
        m2 += delta * (raw[i] - mean)
    return xs


def run(t, y, h, mask, scheme, learner, config):
    first = int(np.argmax(mask))
    xs = features(t, L.HAR, scheme, first)
    rel = y - t["lv22"].to_numpy()
    pre = [j for j in range(first - h) if np.isfinite(rel[j])]
    a = np.column_stack([np.ones(len(pre)), xs[pre]])
    beta = np.linalg.lstsq(a, rel[pre], rcond=None)[0]
    out = np.full(len(t), np.nan)

    if learner == "RLS":
        p, w = np.linalg.inv(a.T @ a), beta.copy()
        for i in range(first, len(t)):
            j = i - h
            if j >= first - h and np.isfinite(rel[j]):
                x = np.r_[1.0, xs[j]]
                px = p @ x
                g = px / (1.0 + x @ px)
                w += g * (rel[j] - x @ w)
                p -= np.outer(g, px)
            if mask[i]:
                out[i] = np.r_[1.0, xs[i]] @ w + t["lv22"].iat[i]
        return out

    cfg = yaml.safe_load(yaml.safe_dump(config))
    tcfg = cfg["tasks"]["volatility"]
    cfg["learner"]["params"]["sgd"] = dict(tcfg["params"])
    cfg["learner"]["polyak"] = float(tcfg["polyak"])
    inner = make_learner("sgd", build_schema(L.HAR), cfg, "M2")
    seed_linear_weights(inner, beta[1:], beta[0])
    model = ShrinkageCalibrator(inner, alpha=float(tcfg["calibration_alpha"]))
    for i in range(first, len(t)):
        j = i - h
        if j >= first - h and np.isfinite(rel[j]):
            model.learn(xs[j], rel[j])
        if mask[i]:
            out[i] = model.predict(xs[i]) + t["lv22"].iat[i]
    return out


def main() -> None:
    config = yaml.safe_load((ROOT / "config/online_config.yaml").read_text(encoding="utf-8"))
    t = L.load_table()
    rows = []
    for h in (1, 5):
        y = L.targets(t, h)
        mask = (t.index >= L.EVAL_START) & np.isfinite(y)
        har = L.ols_expanding(np.hstack([np.ones((len(t), 1)), t[L.HAR].to_numpy()]), y, h, mask)
        fc = {(lrn, sch): run(t, y, h, mask, sch, lrn, config)
              for lrn, schemes in (("RLS", ("raw", "frozen", "causal")), ("M2", ("frozen", "causal")))
              for sch in schemes}
        ok = mask & np.isfinite(har) & np.all([np.isfinite(f) for f in fc.values()], axis=0)
        base = (y[ok] - har[ok]) ** 2
        print(f"h = {h}  (MSE tren log, so voi HAR OLS mo rong)")
        for (lrn, sch), f in fc.items():
            loss = (y[ok] - f[ok]) ** 2
            gain = 1 - loss.mean() / base.mean()
            p = L.hac_dm(loss, base, max(5, h))
            rows.append({"h": h, "learner": lrn, "scaling": sch, "gain_vs_har": gain, "p": p})
            print(f"  {lrn:<4} chuan hoa {sch:<7} {100 * gain:+6.2f}%  p={p:.4f}")
    pd.DataFrame(rows).to_csv(ROOT / "results" / "literature_rv_diagnose.csv", index=False)
    print("Wrote -> results/literature_rv_diagnose.csv")


if __name__ == "__main__":
    main()

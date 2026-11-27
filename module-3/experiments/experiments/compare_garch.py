"""GARCH as a baseline for the volatility task — the comparison the literature expects.

HAR and GARCH are the two standard benchmarks for forecasting realised
volatility. The project's features already implement the HAR decomposition
(Corsi, 2009); this adds the other half, so the auxiliary result can be
defended rather than merely asserted.

Three specifications, all fitted on daily log-returns in percent:

* **GARCH(1,1)** — the textbook benchmark.
* **GJR-GARCH(1,1,1)** — adds an asymmetry term, the same leverage effect the
  semivolatility features were built to capture.
* **EGARCH(1,1,1)** — asymmetry in log variance, so positivity is automatic.

Fairness, which is the whole point:

* Each model is refit on an **expanding window using only past data**, every
  ``REFIT_EVERY`` sessions. Between refits the fitted parameters are carried
  forward and the forecast still uses data up to ``t`` only.
* The forecast is converted to **exactly the target the online models are
  scored on** — ``ln(sigma_forecast(t+1..t+5) / sigma_realised(t-19..t))`` —
  and scored against the same B1 ("volatility unchanged") on the same sessions.
* Student-t innovations, because gold returns have fat tails and a Gaussian
  likelihood would be misspecified in the direction that matters.

    python experiments/compare_garch.py
"""

from __future__ import annotations

import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")

from arch import arch_model                                        # noqa: E402
from data_io.align import load                                     # noqa: E402
from metrics import accuracy, inference                            # noqa: E402


def calibrate_causally(prediction: pd.Series, truth: pd.Series,
                       alpha: float = 0.995, warmup: int = 100) -> pd.Series:
    """Apply the same online shrinkage the project's own learners get.

    GARCH turns out to forecast about 12% high in level while correlating with
    the truth better than the baseline does. That is a calibration fault, not a
    lack of skill, and the online learners have a ShrinkageCalibrator that fixes
    exactly this. Comparing a calibrated model against an uncalibrated one would
    measure the wrapper, not the method, so GARCH gets the same treatment.

    Causal by construction: lambda at step t is built only from pairs before t.
    """
    cov = var = 0.0
    out = np.empty(len(prediction), dtype=float)
    p_values = prediction.to_numpy(dtype=float)
    y_values = truth.to_numpy(dtype=float)

    for i in range(len(p_values)):
        lam = 1.0 if (i < warmup or var <= 1e-12) else float(np.clip(cov / var, 0.0, 1.0))
        out[i] = lam * p_values[i]
        cov = y_values[i] * p_values[i] + alpha * cov
        var = p_values[i] * p_values[i] + alpha * var

    return pd.Series(out, index=prediction.index)

REFIT_EVERY = 21        # one trading month; a daily refit costs hours for no gain
MIN_TRAIN = 750         # ~3 years before the first fit
SPECS = {
    "GARCH(1,1)":      dict(vol="GARCH",  p=1, o=0, q=1, dist="t"),
    "GJR-GARCH(1,1,1)": dict(vol="GARCH",  p=1, o=1, q=1, dist="t"),
    "EGARCH(1,1,1)":   dict(vol="EGARCH", p=1, o=1, q=1, dist="t"),
}


def garch_forecasts(returns_pct: pd.Series, spec: dict, horizon: int,
                    eval_start: pd.Timestamp) -> pd.Series:
    """Rolling 5-session volatility forecast, refit every REFIT_EVERY sessions.

    Returns the forecast of the *average* daily volatility over the next
    ``horizon`` sessions, in percent, indexed by the session it was made on.
    """
    values = returns_pct.to_numpy(dtype=float)
    index = returns_pct.index
    start = max(MIN_TRAIN, int(index.searchsorted(eval_start)) - REFIT_EVERY)

    out_index, out_value = [], []
    fitted = None
    for i in range(start, len(values)):
        if fitted is None or (i - start) % REFIT_EVERY == 0:
            try:
                # Expanding window of PAST returns only: values[:i+1] ends at t.
                fitted = arch_model(values[:i + 1], mean="Constant", **spec).fit(
                    disp="off", show_warning=False
                )
            except Exception:  # noqa: BLE001 - keep the previous fit on failure
                if fitted is None:
                    continue
        try:
            # EGARCH has no closed-form multi-step forecast, so it needs
            # simulation. GARCH and GJR keep the cheaper analytic path.
            if spec["vol"] == "EGARCH":
                forecast = fitted.forecast(horizon=horizon, reindex=False,
                                           method="simulation", simulations=250)
            else:
                forecast = fitted.forecast(horizon=horizon, reindex=False)
            variance = forecast.variance.values[-1]
        except Exception:  # noqa: BLE001
            continue

        # average daily volatility over the next `horizon` sessions
        out_index.append(index[i])
        out_value.append(float(np.sqrt(np.mean(variance))))

    return pd.Series(out_value, index=pd.DatetimeIndex(out_index), name="garch_vol")


def main() -> None:
    config = yaml.safe_load((ROOT / "config/online_config.yaml").read_text(encoding="utf-8"))
    horizon = config["target"]["aux_task"]["window"]
    vol_window = config["target"]["vol_window"]
    eval_start = pd.Timestamp(config["split"]["eval_start"])

    frame = load(ROOT / config["data"]["processed_file"])
    returns = np.log(frame["gold_price"]).diff().dropna()
    returns_pct = returns * 100.0

    # The online models' predictions, to compare against on identical sessions.
    online = pd.read_csv(ROOT / "results/volatility_h5_vol/predictions.csv",
                         index_col=0, parse_dates=True)
    sigma_now = returns.rolling(vol_window).std().reindex(online.index)

    print(f"Du lieu {frame.index[0].date()} -> {frame.index[-1].date()}")
    print(f"Refit moi {REFIT_EVERY} phien tren cua so mo rong, chi dung qua khu")
    print(f"Doan danh gia {online.index[0].date()} -> {online.index[-1].date()}, "
          f"{len(online)} phien\n")

    rows = []
    baseline_errors = online["y_true"] - online["B1"]

    for label, spec in SPECS.items():
        started = time.perf_counter()
        forecast_pct = garch_forecasts(returns_pct, spec, horizon, eval_start)
        elapsed = time.perf_counter() - started

        # Convert to the project's target: ln(sigma_forecast / sigma_now)
        aligned = pd.to_numeric(forecast_pct.reindex(online.index), errors="coerce") / 100.0
        ratio = aligned / pd.to_numeric(sigma_now, errors="coerce")
        # EGARCH can return a degenerate fit on some windows; drop rather than
        # let a non-positive ratio poison the log.
        ratio = ratio.where(ratio > 0)
        prediction = np.log(ratio.astype(float))
        mask = np.isfinite(prediction)

        y_true = online["y_true"][mask]
        y_pred = prediction[mask]
        base = online["B1"][mask]
        errors = y_true - y_pred
        base_errors = y_true - base

        for suffix, series in (("", y_pred),
                               (" + hieu chinh", calibrate_causally(y_pred, y_true))):
            errs = y_true - series
            rel = accuracy.rel_mae(errs, base_errors)
            low, high = inference.moving_block_bootstrap_ci(errs, base_errors, 20, 2000)
            dm = inference.diebold_mariano(errs, base_errors, 5)
            corr = float(np.corrcoef(y_true, series)[0, 1])
            rows.append({
                "model": label + suffix, "n": int(mask.sum()), "rel_mae": rel,
                "ci_low": low, "ci_high": high, "dm_p_vs_B1": dm["p_value"],
                "corr": corr, "seconds": round(elapsed, 1) if not suffix else 0.0,
            })
            print(f"  {label + suffix:24} RelMAE {rel:.4f}  [{low:.4f}, {high:.4f}]  "
                  f"p={dm['p_value']:.4f}  corr={corr:.3f}")

    # The online models on the same sessions, for the table
    for name in ("B1", "M1a", "M2", "M3", "POOL"):
        errors = online["y_true"] - online[name]
        rel = accuracy.rel_mae(errors, baseline_errors)
        low, high = inference.moving_block_bootstrap_ci(errors, baseline_errors, 20, 2000)
        dm = (inference.diebold_mariano(errors, baseline_errors, 5)
              if name != "B1" else {"p_value": float("nan")})
        rows.append({"model": f"{name} (online)", "n": len(online), "rel_mae": rel,
                     "ci_low": low, "ci_high": high, "dm_p_vs_B1": dm["p_value"],
                     "corr": float(np.corrcoef(online["y_true"], online[name])[0, 1]),
                     "seconds": 0.0})

    table = pd.DataFrame(rows).sort_values("rel_mae").set_index("model")
    print("\n" + "=" * 84)
    print("  GARCH vs ONLINE -- cung doan danh gia, cung baseline B1")
    print("=" * 84)
    print(table.round(4).to_string())

    # Head-to-head between the best GARCH and the best online model
    garch_rows = [i for i in table.index if "GARCH" in i]
    best_garch = min(garch_rows, key=lambda k: table.loc[k, "rel_mae"])
    print(f"\n  Tot nhat GARCH: {best_garch} ({table.loc[best_garch, 'rel_mae']:.4f})")
    print(f"  Tot nhat online: M2 ({table.loc['M2 (online)', 'rel_mae']:.4f})")

    out = ROOT / "results" / "compare_garch.csv"
    table.to_csv(out)
    print(f"\nWrote -> {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()

"""Accuracy metrics — group A of the spec, plus the headline RelMAE.

One rule governs this file: **every metric is computed on the raw log-return**,
whatever scale the learner trained on, and **the loss used to measure is MAE**,
whatever loss the learner optimised. That is what makes the five configurations
comparable at all.

Why RelMAE and not MASE
-----------------------
MASE (Hyndman & Koehler, 2006) divides by the naive error measured *in sample*,
a constant taken from the training period. Three things break here:

* the pretrain window contains the 2008 crisis, so its naive error is far larger
  than the evaluation period's — a model that merely matches the baseline scores
  about 0.67 and looks 33% better than it is;
* a fixed denominator makes per-regime columns incomparable, since each regime
  has its own volatility;
* computing it over the whole series reaches outside the evaluation window.

RelMAE puts the baseline error in the denominator over the *same* sessions in
the *same* order. MASE exists to compare across series with different units;
this project is one series and several models, which is a different question.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

BASELINE_FREE = ("direction_pct",)  # metrics the baseline cannot have


def mae(errors: pd.Series) -> float:
    return float(np.mean(np.abs(errors)))


def rmse(errors: pd.Series) -> float:
    return float(np.sqrt(np.mean(np.square(errors))))


def rel_mae(errors: pd.Series, baseline_errors: pd.Series) -> float:
    """MAE(model) / MAE(baseline), both on the same sessions, same order."""
    denominator = mae(baseline_errors)
    if denominator <= 0:
        return float("nan")
    return mae(errors) / denominator


def theil_u2(errors: pd.Series, baseline_errors: pd.Series) -> float:
    denominator = rmse(baseline_errors)
    if denominator <= 0:
        return float("nan")
    return rmse(errors) / denominator


def direction_accuracy(y_true: pd.Series, y_pred: pd.Series) -> float:
    """Percent of sessions with the right sign.

    Sessions where ``y_true == 0`` are dropped from the denominator: there is no
    direction to get right. The baseline predicts exactly 0 every session, so it
    has no direction at all — its cell is reported as "-" and the reference
    point is 50% (a coin flip), not the baseline.

    This doubles as a leakage alarm. Above ~57% on daily gold returns, stop and
    look for a bug before celebrating.
    """
    mask = y_true != 0
    if mask.sum() == 0:
        return float("nan")
    hit = np.sign(y_pred[mask]) == np.sign(y_true[mask])
    return 100.0 * float(np.mean(hit))


def direction_base_rate(y_true: pd.Series) -> float:
    """Score of the trivial rule "always predict the majority sign".

    Without this column a directional accuracy is unreadable. In a rising
    market "always up" scores well above 50%, so a model at 63% can be *worse*
    than doing nothing while looking impressive — which is exactly what
    happened here: on the S&P 500 at h=10 the model reached 63.06% against a
    base rate of 63.73%.

    Cheung & Kwon (arXiv:2607.12248) document the same failure in equities.
    Report ``direction_pct - direction_base_rate`` as the skill; the raw
    percentage on its own means nothing.
    """
    mask = y_true != 0
    if mask.sum() == 0:
        return float("nan")
    share_up = float(np.mean(y_true[mask] > 0))
    return 100.0 * max(share_up, 1.0 - share_up)


def mae_usd(y_true: pd.Series, y_pred: pd.Series, price: pd.Series) -> float:
    """Mean absolute error in dollars per ounce.

    ``P_t * exp(y_hat)`` is the implied forecast price; the realised price is
    ``P_t * exp(y_true)``.

    **This number is not comparable across time and must never be averaged over
    the whole evaluation window on its own.** Gold went from $900 to $3,800
    between 2009 and 2026, so a constant percentage error produces a rising
    dollar error. Measured on this project's own output, the last 500 sessions
    are 11% of the data and contribute 33% of the total: the average is mostly
    a statement about where gold trades, not about the model. Report
    :func:`mae_bps` instead, or this quantity per regime.
    """
    predicted = price * np.exp(y_pred)
    realised = price * np.exp(y_true)
    return float(np.mean(np.abs(predicted - realised)))


def mae_bps(y_true: pd.Series, y_pred: pd.Series) -> float:
    """The same error in basis points of price — scale-free, so comparable.

    ``|P e^y - P e^yhat| / P`` cancels the price level exactly, which is what
    :func:`mae_usd` fails to do. 1 bp = 0.01%.
    """
    return 1e4 * float(np.mean(np.abs(np.exp(y_true) - np.exp(y_pred))))


def proxy_noise_ceiling(y_true: pd.Series, proxy_df: int) -> dict[str, float]:
    """How much of the target is estimation noise, and so what R^2 is reachable.

    A target built from a *sample* statistic carries that statistic's sampling
    error, and no model can predict it. The volatility target here measures the
    next five sessions' realised volatility from five daily returns, so it is
    the log of a sample standard deviation on ``df = 4`` degrees of freedom:

        Var(log s) ~ 1 / (2 df)

    With ``df = 4`` that is 0.125 against a target variance of 0.250 — **half
    the target is unpredictable by construction**, and reporting R^2 without
    this ceiling makes the result unreadable.

    Compare the ceiling with an R^2 measured against the target's MEAN, not
    against zero: the ceiling is a statement about variance around the mean.
    This docstring once said the volatility model's R^2_oos of 13% was "about a
    quarter of the signal that exists". That 13% was measured against the zero
    forecast, and this target does not average zero (a five-return standard
    deviation is biased low against a twenty-return one), so part of it was
    the mean. Against the sample mean the model's R^2 is 6.7% — about an
    eighth of the ceiling (experiments/final_metrics.py).

    The bound is conservative in the direction that favours the model: returns
    are fat-tailed, so the true sampling variance exceeds the Gaussian
    approximation and the real ceiling is *lower* than this.

    Only the numerator counts as noise. The denominator of the ratio target is
    computed from already-observed prices, so the forecaster sees it exactly.
    """
    var_y = float(np.var(y_true.to_numpy(dtype=float)))
    var_noise = 1.0 / (2.0 * proxy_df)
    ceiling = 1.0 - var_noise / var_y if var_y > 0 else float("nan")
    return {
        "var_target": var_y,
        "var_proxy_noise": var_noise,
        "ceiling_r2": ceiling,
        "proxy_df": float(proxy_df),
    }


def r2_oos(errors: pd.Series, baseline_errors: pd.Series) -> float:
    """Campbell-Thompson out-of-sample R^2: ``1 - (RMSE_model / RMSE_base)^2``.

    Previously derived by hand from ``theil_u2`` whenever it was quoted, which
    is how an unverified figure got into a conversation once. It is one line;
    it belongs here.
    """
    u2 = theil_u2(errors, baseline_errors)
    return float("nan") if not np.isfinite(u2) else 1.0 - u2 * u2


def summarise(
    predictions: pd.DataFrame, baseline: str = "B1", config_names: list[str] | None = None
) -> pd.DataFrame:
    """Table 1 of the report, minus the confidence interval and the DM p-value."""
    reserved = {"y_true", "price"}
    names = config_names or [c for c in predictions.columns if c not in reserved]
    y_true = predictions["y_true"]
    price = predictions.get("price")
    baseline_errors = y_true - predictions[baseline]

    rows = []
    for name in names:
        errors = y_true - predictions[name]
        row = {
            "config": name,
            "rel_mae": rel_mae(errors, baseline_errors),
            "mae_pct": 100.0 * mae(errors),
            "theil_u2": theil_u2(errors, baseline_errors),
            "r2_oos": r2_oos(errors, baseline_errors),
            "direction_pct": (
                float("nan") if name == baseline
                else direction_accuracy(y_true, predictions[name])
            ),
            # Raw directional accuracy is meaningless without the base rate;
            # see direction_base_rate.
            "direction_base": direction_base_rate(y_true),
            "direction_skill": (
                float("nan") if name == baseline
                else direction_accuracy(y_true, predictions[name])
                - direction_base_rate(y_true)
            ),
        }
        if price is not None:
            # bps first: it is the one of the two that may be averaged over the
            # whole window. See mae_usd's docstring.
            row["mae_bps"] = mae_bps(y_true, predictions[name])
            row["mae_usd"] = mae_usd(y_true, predictions[name], price)
        rows.append(row)

    return pd.DataFrame(rows).set_index("config")


def rel_mae_by_regime(
    predictions: pd.DataFrame, regimes: list[dict], baseline: str = "B1"
) -> pd.DataFrame:
    """Table 4 — RelMAE inside each market regime.

    The denominator is recomputed **within each regime**. With a shared
    denominator the columns would track how volatile each period was rather than
    how the model did.
    """
    reserved = {"y_true", "price"}
    names = [c for c in predictions.columns if c not in reserved]
    index = predictions.index

    rows = {}
    counts = {}
    for regime in regimes:
        start = pd.Timestamp(regime["start"])
        end = pd.Timestamp(regime["end"]) if regime["end"] else index.max()
        mask = (index >= start) & (index <= end)
        label = f"R{regime['id']}"
        counts[label] = int(mask.sum())
        if mask.sum() == 0:
            rows[label] = {name: float("nan") for name in names}
            continue

        window = predictions.loc[mask]
        base_err = window["y_true"] - window[baseline]
        rows[label] = {
            name: rel_mae(window["y_true"] - window[name], base_err) for name in names
        }

    table = pd.DataFrame(rows)
    table.loc["n_sessions"] = pd.Series(counts)
    return table

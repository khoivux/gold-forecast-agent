"""Statistical inference — group E, plus the confidence interval for RelMAE.

Both tools here exist because a difference in RelMAE of one or two percent is
easy to produce by luck on 4,481 autocorrelated sessions. The headline number
without one of these next to it is not evidence.

The block structure matters in both. Financial errors cluster — quiet months
and violent months arrive in runs — so resampling individual sessions would
pretend there is far more independent information than there is.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


def moving_block_bootstrap_ci(
    errors: pd.Series,
    baseline_errors: pd.Series,
    block_length: int = 20,
    n_resamples: int = 2000,
    confidence: float = 0.95,
    seed: int = 42,
) -> tuple[float, float]:
    """Percentile CI for RelMAE from a paired moving block bootstrap.

    The pairing is the important detail: each resampled block carries the model
    error and the baseline error from the *same* sessions. Drawing them
    independently would destroy the correlation between the two series and
    inflate the interval, because most of the variance in RelMAE is common to
    numerator and denominator and cancels.
    """
    model = np.abs(errors.to_numpy(dtype=float))
    base = np.abs(baseline_errors.to_numpy(dtype=float))
    n = len(model)
    if n < block_length * 2:
        return (float("nan"), float("nan"))

    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(n / block_length))
    max_start = n - block_length

    ratios = np.empty(n_resamples, dtype=float)
    for b in range(n_resamples):
        starts = rng.integers(0, max_start + 1, size=n_blocks)
        idx = (starts[:, None] + np.arange(block_length)[None, :]).ravel()[:n]
        denominator = base[idx].mean()
        ratios[b] = model[idx].mean() / denominator if denominator > 0 else np.nan

    alpha = (1.0 - confidence) / 2.0
    lower, upper = np.nanpercentile(ratios, [100 * alpha, 100 * (1 - alpha)])
    return float(lower), float(upper)


def diebold_mariano(
    errors_a: pd.Series, errors_b: pd.Series, newey_west_lag: int = 5
) -> dict[str, float]:
    """Diebold-Mariano test on absolute-error differences.

    ``d_t = |e_A| - |e_B|``; a negative mean means A is the better forecaster.
    The variance of the mean uses a Newey-West (HAC) estimator.

    On the lag choice: with ``h = 1`` the theory permits lag 0, but the realised
    loss-differential series is autocorrelated in practice, so a positive lag is
    the conservative option. The spec fixes it at 5.
    """
    d = (np.abs(errors_a.to_numpy(dtype=float)) - np.abs(errors_b.to_numpy(dtype=float)))
    n = len(d)
    if n < 10:
        return {"dm_stat": float("nan"), "p_value": float("nan"), "mean_diff": float("nan")}

    d_bar = float(np.mean(d))
    centred = d - d_bar

    gamma_0 = float(np.mean(centred * centred))
    variance = gamma_0
    for lag in range(1, min(newey_west_lag, n - 1) + 1):
        gamma = float(np.mean(centred[lag:] * centred[:-lag]))
        bartlett = 1.0 - lag / (newey_west_lag + 1.0)
        variance += 2.0 * bartlett * gamma

    if variance <= 0:
        return {"dm_stat": float("nan"), "p_value": float("nan"), "mean_diff": d_bar}

    dm_stat = d_bar / np.sqrt(variance / n)
    p_value = 2.0 * (1.0 - stats.norm.cdf(abs(dm_stat)))
    return {"dm_stat": float(dm_stat), "p_value": float(p_value), "mean_diff": d_bar}


def pairwise_table(
    predictions: pd.DataFrame, pairs: list[tuple[str, str]], newey_west_lag: int = 5
) -> pd.DataFrame:
    """Table 5 — the five mandatory comparisons."""
    y_true = predictions["y_true"]
    rows = []
    for a, b in pairs:
        if a not in predictions.columns or b not in predictions.columns:
            continue
        errors_a = y_true - predictions[a]
        errors_b = y_true - predictions[b]
        base = y_true - predictions["B1"]
        base_mae = float(np.mean(np.abs(base)))

        result = diebold_mariano(errors_a, errors_b, newey_west_lag)
        rows.append({
            "pair": f"{a} - {b}",
            "delta_rel_mae": (
                float(np.mean(np.abs(errors_a)) - np.mean(np.abs(errors_b))) / base_mae
                if base_mae > 0 else float("nan")
            ),
            "dm_stat": result["dm_stat"],
            "p_value": result["p_value"],
            "better": a if result["mean_diff"] < 0 else b,
            "significant": bool(result["p_value"] < 0.05),
        })
    return pd.DataFrame(rows).set_index("pair") if rows else pd.DataFrame()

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


def romano_wolf_stepdown(
    predictions: pd.DataFrame,
    candidates: list[str],
    baseline: str = "B1",
    block_length: int = 20,
    n_resamples: int = 2000,
    seed: int = 42,
    loss: str = "abs",
) -> pd.DataFrame:
    """Family-wise error control across several configurations at once.

    ``loss`` is "abs" (the project's pre-registered MAE) or "sq" (squared
    error, which is what Clark-West and the R^2_oos literature are about).

    A Diebold-Mariano p-value controls the error rate of *one* comparison. This
    project makes many: six configurations, two tasks, four horizons, eight
    regimes, and a dozen ablation scripts. Reporting the smallest of those
    p-values against 0.05 is the oldest way to manufacture a result, and the
    only defence that is not hopelessly conservative is a stepdown procedure
    that resamples the whole family together.

    Romano & Wolf (2005). The two ideas that make it work:

    * the **studentised** statistic for each candidate is bootstrapped under a
      common resampling of the sessions, so the correlation between candidates
      is preserved — M2 and M3 differ by one component and their errors are
      nearly identical, which Bonferroni cannot know and therefore over-corrects
      for by a wide margin;
    * the procedure **steps down**: once the strongest candidate is rejected it
      leaves the family, and the remaining ones are judged against the maximum
      over a smaller set, which recovers power that a single-step max would lose.

    Blocks, not individual sessions, for the same reason as everywhere else in
    this file.

    Returns one row per candidate with its DM statistic, the unadjusted p-value,
    and ``p_fwer`` — the family-wise adjusted p-value, which is the one to read.
    """
    y_true = predictions["y_true"]
    lossf = (np.abs if loss == "abs" else np.square)
    base = lossf((y_true - predictions[baseline]).to_numpy(dtype=float))

    # d_t < 0 means the candidate beats the baseline, so test against -d_bar.
    diffs, stats_obs = {}, {}
    for name in candidates:
        d = lossf((y_true - predictions[name]).to_numpy(dtype=float)) - base
        diffs[name] = d
        se = np.std(d, ddof=1) / np.sqrt(len(d))
        stats_obs[name] = -float(np.mean(d)) / se if se > 0 else 0.0

    n = len(base)
    if n < block_length * 2 or not candidates:
        return pd.DataFrame()

    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(n / block_length))
    max_start = n - block_length

    # One shared index per resample: this is what preserves cross-candidate
    # correlation. Drawing per candidate would destroy it.
    boot = {name: np.empty(n_resamples) for name in candidates}
    for b in range(n_resamples):
        starts = rng.integers(0, max_start + 1, size=n_blocks)
        idx = (starts[:, None] + np.arange(block_length)[None, :]).ravel()[:n]
        for name in candidates:
            sample = diffs[name][idx]
            se = np.std(sample, ddof=1) / np.sqrt(n)
            # Centre on the observed mean: the null is "no better than baseline".
            boot[name][b] = (
                -(float(np.mean(sample)) - float(np.mean(diffs[name]))) / se
                if se > 0 else 0.0
            )

    order = sorted(candidates, key=lambda c: stats_obs[c], reverse=True)
    rows, remaining, running_max = [], list(order), 0.0
    for name in order:
        null_max = np.max(np.column_stack([boot[c] for c in remaining]), axis=1)
        p_fwer = float(np.mean(null_max >= stats_obs[name]))
        # Monotonicity: an adjusted p-value may never fall below an earlier one.
        running_max = max(running_max, p_fwer)
        single = diebold_mariano(
            y_true - predictions[name], y_true - predictions[baseline]
        )
        rows.append({
            "config": name,
            "dm_stat": single["dm_stat"],
            "p_single": single["p_value"],
            "p_fwer": running_max,
            "significant_fwer": bool(running_max < 0.05),
        })
        remaining.remove(name)

    return pd.DataFrame(rows).set_index("config")


def clark_west(y: np.ndarray, f_benchmark: np.ndarray, f_model: np.ndarray,
               newey_west_lag: int = 5) -> dict[str, float]:
    """MSPE-adjusted test for nested models (Clark & West 2007).

    The standard test in the return-predictability literature whenever the
    benchmark is the historical mean, which is the case it was built for.
    Diebold-Mariano is undersized there: under the null the larger model only
    adds noise to a forecast the smaller one already makes, so its MSPE is
    expected to be *higher* even when the extra predictors are worthless, and
    the plain comparison is biased toward the benchmark. Clark-West removes
    that bias by adding back the term ``(f_benchmark - f_model)^2``:

        f_t = (y - f0)^2 - [ (y - f1)^2 - (f0 - f1)^2 ]

    One-sided t-test that the mean of ``f_t`` is positive. Newey-West variance
    because the series is autocorrelated whenever the horizon exceeds one.

    **Stated plainly, because it was added after the DM results came back
    negative:** this is not a new test chosen for being kinder. Welch & Goyal
    (2008), Campbell & Thompson (2008) and Rapach, Strauss & Zhou (2010) all
    report it against exactly this benchmark, and leaving it out would hold the
    models to a stricter standard than the literature they are compared with.
    Both are reported side by side; neither replaces the other.
    """
    y = np.asarray(y, dtype=float)
    f0 = np.asarray(f_benchmark, dtype=float)
    f1 = np.asarray(f_model, dtype=float)
    adjusted = (y - f0) ** 2 - ((y - f1) ** 2 - (f0 - f1) ** 2)
    n = len(adjusted)
    if n < 10:
        return {"cw_stat": float("nan"), "p_value": float("nan")}

    mean = float(np.mean(adjusted))
    centred = adjusted - mean
    variance = float(np.mean(centred * centred))
    for lag in range(1, min(newey_west_lag, n - 1) + 1):
        bartlett = 1.0 - lag / (newey_west_lag + 1.0)
        variance += 2.0 * bartlett * float(np.mean(centred[lag:] * centred[:-lag]))
    if variance <= 0:
        return {"cw_stat": float("nan"), "p_value": float("nan")}

    stat = mean / np.sqrt(variance / n)
    return {"cw_stat": float(stat),
            "p_value": float(1.0 - stats.norm.cdf(stat))}


def r2_oos_vs(y: np.ndarray, f_benchmark: np.ndarray,
              f_model: np.ndarray) -> float:
    """Campbell-Thompson out-of-sample R^2 against any benchmark.

    ``1 - MSE(model) / MSE(benchmark)``. With the historical mean as the
    benchmark this is the headline statistic of the equity-premium literature,
    so it is the number that makes a result here comparable with theirs.
    """
    y = np.asarray(y, dtype=float)
    denominator = float(np.mean((y - np.asarray(f_benchmark, dtype=float)) ** 2))
    if denominator <= 0:
        return float("nan")
    return 1.0 - float(np.mean((y - np.asarray(f_model, dtype=float)) ** 2)) / denominator

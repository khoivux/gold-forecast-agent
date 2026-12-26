"""Density forecasts — combining the direction task and the volatility task.

The two tasks in this project are not two attempts at the same thing, one of
which failed. They are the two parameters of a single forecast:

    y_{t+5} ~ D( mu_hat , sigma_hat^2 )
              ^^^^^^^^   ^^^^^^^^^^^^
              direction  magnitude
              no skill   real skill (~1/8 of the attainable R^2 ceiling)

A forecast that cannot say which way gold moves but can say how far it moves is
not a failure. It is an interval, and an interval is a complete, usable,
scoreable product. This module scores it.

The two targets align exactly, which is what makes the combination legitimate
rather than a retrofit:

    return h=5  :  y = log(P_{t+5} / P_t)                 (core/prequential)
    volatility  :  y = ln( RV_5_future / RV_20_past )      same five sessions

so the predictive scale follows without any free parameter:

    sigma_hat_daily = RV_20_past * exp(y_hat_vol)
    sigma_hat_5day  = sigma_hat_daily * sqrt(5)

What is here, in order of how much it settles:

``crps``                one number for location and scale together, strictly
                        proper, reduces to MAE as sigma -> 0
``interval_report``     coverage (Kupiec), clustering (Christoffersen),
                        sharpness, Winkler interval score
``log_score_parts``     the additive split into a pure-scale term and a
                        pure-location term, which is the direct answer to "how
                        much came from direction and how much from the interval"
``cumby_modest``        directional accuracy that weights by magnitude, with a
                        p-value, unlike plain hit rate
``variance_calibration``  fixes the under-coverage the split exposes
``fhs_draws``           the same intervals without assuming a distribution

On the distributional assumption: five-session gold returns are fat-tailed, so
Gaussian intervals under-cover at 95% and Kupiec will reject — blaming the
model for a failure of the normal distribution. Everything here therefore runs
under both a Gaussian and a filtered-historical-simulation law, and a
conclusion is only reported as a conclusion when it holds under both. That is
the same robustness logic as checking the MAE ranking against the RMSE ranking.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

SQRT_PI = float(np.sqrt(np.pi))


# --------------------------------------------------------------------- CRPS

def crps_gaussian(y: np.ndarray, mu: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    """Per-session CRPS of ``N(mu, sigma^2)``, closed form (Gneiting & Raftery 2007).

        CRPS = sigma * [ z(2 Phi(z) - 1) + 2 phi(z) - 1/sqrt(pi) ],  z = (y-mu)/sigma

    Two properties earn it the headline slot. It is **strictly proper**, so a
    forecaster cannot improve its score by widening the interval to be safe or
    narrowing it to look sharp — the only way to score better is to be closer to
    the truth. And it is the integral of the pinball loss over all quantiles,

        CRPS = \\int_0^1 2 * PinballLoss_alpha  d alpha

    so it is literally every interval at once, which is why it answers the
    question a single interval cannot.

    As ``sigma -> 0`` it converges to ``|y - mu|``, so it is a strict
    generalisation of the MAE this project already reports rather than a
    different kind of measurement.
    """
    sigma = np.maximum(np.asarray(sigma, dtype=float), 1e-12)
    z = (np.asarray(y, dtype=float) - np.asarray(mu, dtype=float)) / sigma
    return sigma * (z * (2.0 * stats.norm.cdf(z) - 1.0)
                    + 2.0 * stats.norm.pdf(z) - 1.0 / SQRT_PI)


def crps_ensemble(y: np.ndarray, samples: np.ndarray) -> np.ndarray:
    """CRPS from an empirical predictive sample — the distribution-free version.

    Uses the energy form, which needs no density:

        CRPS = E|X - y| - 0.5 * E|X - X'|

    ``samples`` is ``(n_sessions, n_draws)``. The second term is computed from
    the sorted draws in O(n log n) rather than by forming the pairwise matrix,
    which would be 8 GB at 4,469 sessions x 1,000 draws.
    """
    y = np.asarray(y, dtype=float)
    draws = np.sort(np.asarray(samples, dtype=float), axis=1)
    m = draws.shape[1]

    term1 = np.mean(np.abs(draws - y[:, None]), axis=1)
    # E|X - X'| for a sorted sample equals (2/m^2) * sum_i (2i - m + 1) x_i.
    weights = (2.0 * np.arange(m) - m + 1.0)
    term2 = (2.0 / (m * m)) * np.sum(draws * weights, axis=1)
    return term1 - 0.5 * term2


def rel_crps(crps_model: np.ndarray, crps_base: np.ndarray) -> float:
    """``CRPS(model) / CRPS(baseline)`` — same shape as RelMAE, same reading.

    Below 1 beats the baseline. Deliberately the same scale as the project's
    headline metric so the two sit in one table, and so the existing
    Diebold-Mariano and block-bootstrap machinery applies to the per-session
    CRPS series without modification.
    """
    denominator = float(np.mean(crps_base))
    if denominator <= 0:
        return float("nan")
    return float(np.mean(crps_model)) / denominator


# ----------------------------------------------------------------- intervals

def kupiec_pof(violations: np.ndarray, alpha: float) -> dict[str, float]:
    """Unconditional coverage: does the interval miss at the rate it claims?

    Likelihood-ratio test (Kupiec 1995), chi-square with 1 df. A 95% interval
    that is violated 8% of the time is not a 95% interval.
    """
    n = len(violations)
    x = int(np.sum(violations))
    rate = x / n if n else float("nan")
    if x == 0 or x == n:
        return {"rate": rate, "lr": float("nan"), "p_value": float("nan")}

    ll_null = x * np.log(alpha) + (n - x) * np.log(1 - alpha)
    ll_alt = x * np.log(rate) + (n - x) * np.log(1 - rate)
    lr = -2.0 * (ll_null - ll_alt)
    return {"rate": rate, "lr": float(lr),
            "p_value": float(1.0 - stats.chi2.cdf(lr, 1))}


def christoffersen_independence(violations: np.ndarray) -> dict[str, float]:
    """Do the misses cluster? (Christoffersen 1998, independence component.)

    **This is the test that makes the volatility result worth something.** A
    static-sigma interval can hold the correct average coverage while failing
    almost exclusively during crises — correct on average, useless exactly when
    it matters. An interval driven by an adapting volatility forecast should
    widen before the cluster forms, leaving violations scattered.

    Kupiec cannot see this: it only counts. This tests the first-order Markov
    transition structure of the violation sequence, chi-square with 1 df. A low
    p-value means the misses arrive in runs.
    """
    v = np.asarray(violations, dtype=int)
    if len(v) < 2:
        return {"lr": float("nan"), "p_value": float("nan")}

    prev, curr = v[:-1], v[1:]
    n00 = int(np.sum((prev == 0) & (curr == 0)))
    n01 = int(np.sum((prev == 0) & (curr == 1)))
    n10 = int(np.sum((prev == 1) & (curr == 0)))
    n11 = int(np.sum((prev == 1) & (curr == 1)))

    if (n00 + n01) == 0 or (n10 + n11) == 0 or (n01 + n11) == 0:
        return {"lr": float("nan"), "p_value": float("nan")}

    pi01 = n01 / (n00 + n01)
    pi11 = n11 / (n10 + n11)
    pi = (n01 + n11) / (n00 + n01 + n10 + n11)
    if pi in (0.0, 1.0) or pi01 in (0.0,) or pi11 in (0.0, 1.0):
        return {"lr": float("nan"), "p_value": float("nan")}

    ll_null = (n00 + n10) * np.log(1 - pi) + (n01 + n11) * np.log(pi)
    ll_alt = (n00 * np.log(1 - pi01) + n01 * np.log(pi01)
              + n10 * np.log(1 - pi11) + n11 * np.log(pi11))
    lr = -2.0 * (ll_null - ll_alt)
    return {"lr": float(lr), "p_value": float(1.0 - stats.chi2.cdf(lr, 1))}


def interval_score(y: np.ndarray, lower: np.ndarray, upper: np.ndarray,
                   alpha: float) -> np.ndarray:
    """Winkler interval score — width and misses in one proper number.

        IS = (u - l) + (2/alpha)(l - y) 1{y<l} + (2/alpha)(y - u) 1{y>u}

    Needed because coverage on its own cannot be read: an infinitely wide
    interval covers everything. Reporting coverage without sharpness, or
    sharpness without coverage, is always misleading; this combines them with
    the trade-off fixed by the nominal level rather than by taste.
    """
    y = np.asarray(y, dtype=float)
    width = np.asarray(upper, dtype=float) - np.asarray(lower, dtype=float)
    below = np.maximum(lower - y, 0.0)
    above = np.maximum(y - upper, 0.0)
    return width + (2.0 / alpha) * (below + above)


def interval_report(y: np.ndarray, lower: np.ndarray, upper: np.ndarray,
                    level: float, horizon: int = 1) -> dict[str, float]:
    """Coverage, clustering, sharpness and interval score for one nominal level.

    ``horizon`` must be set to the label's horizon, and this is not a detail.
    A five-session target measured every session **overlaps by four sessions**,
    so consecutive violations share most of their information and arrive in runs
    whatever the model does. Run naively, Christoffersen's independence test
    returned ``p = 0.0000`` for every configuration including the baseline —
    rejecting independence because of the label construction, not because of
    any forecast. Both likelihood-ratio tests are therefore computed on the
    ``horizon``-strided, non-overlapping subsample, where the independence null
    is actually true under a correct forecast.

    The coverage *rate* and the interval score stay on the full sample: overlap
    inflates the variance of a test statistic but does not bias a mean.
    """
    alpha = 1.0 - level
    y = np.asarray(y, dtype=float)
    violations = ((y < lower) | (y > upper)).astype(int)
    independent = violations[::max(int(horizon), 1)]

    full = kupiec_pof(violations, alpha)
    pof = kupiec_pof(independent, alpha)
    indep = christoffersen_independence(independent)
    return {
        "nominal": 100.0 * level,
        "coverage": 100.0 * (1.0 - full["rate"]),
        "kupiec_p": pof["p_value"],
        "christoffersen_p": indep["p_value"],
        "mean_width": float(np.mean(upper - lower)),
        "interval_score": float(np.mean(interval_score(y, lower, upper, alpha))),
        "n_violations": int(np.sum(violations)),
        "n_independent": int(len(independent)),
    }


def variance_calibration(y: np.ndarray, sigma: np.ndarray,
                         alpha: float = 0.995, warmup: int = 250) -> np.ndarray:
    """Rescale a volatility forecast so its intervals cover what they claim.

    The point forecast of the volatility ratio can be accurate while the
    *interval* built from it is wrong, because the two are scored differently.
    Measured on this project's own output, ``mean_z2`` was 1.29 for volatility
    persistence and rose to 1.47 for the volatility models: the models produce
    sharper intervals that under-cover **more**, which is why their CRPS
    improves while their log score does not. That is a calibration fault of the
    same family the point forecast already corrects with
    :class:`ShrinkageCalibrator`, one level up — and it has the same closed form:

        sigma_tilde_t = sigma_hat_t * sqrt( E[ z^2 ]_{<t} )

    Causal by construction: the expectation is a fading mean over standardised
    errors observed strictly before ``t``, with the same alpha the reporting
    metric uses. Before ``warmup`` the forecast passes through unscaled.

    This cannot create sharpness. If the scale forecast is already correct the
    factor goes to 1 and nothing happens, which is the right behaviour.
    """
    y = np.asarray(y, dtype=float)
    sigma = np.maximum(np.asarray(sigma, dtype=float), 1e-12)
    out = sigma.copy()

    s = n = 0.0
    for t in range(len(sigma)):
        if n > 0 and t >= warmup:
            out[t] = sigma[t] * np.sqrt(max(s / n, 1e-12))
        z = y[t] / sigma[t]
        s = z * z + alpha * s
        n = 1.0 + alpha * n
    return out


# -------------------------------------------------------- the two-term split

def log_score_parts(y: np.ndarray, mu: np.ndarray,
                    sigma: np.ndarray) -> dict[str, float]:
    """Split the Gaussian log score into a scale term and a location term.

        -log p(y) = 0.5 log(2 pi sigma^2)  +  (y - mu)^2 / (2 sigma^2)
                    \\_____ scale _____/      \\______ location ______/

    The whole point of the split: the first term depends only on the magnitude
    forecast and the second only on how far the standardised error is from
    zero. Reporting them separately shows **where the forecast's value comes
    from** instead of requiring it to be argued in prose. For this project the
    expectation is that essentially all of the gain sits in the scale term and
    the location term is indistinguishable from the baseline's, which is the
    quantitative form of "we can forecast how far but not which way".

    A well-calibrated forecast has ``mean_z2`` near 1: above 1 means the
    intervals are too narrow, below 1 too wide.
    """
    sigma = np.maximum(np.asarray(sigma, dtype=float), 1e-12)
    z = (np.asarray(y, dtype=float) - np.asarray(mu, dtype=float)) / sigma
    scale_term = 0.5 * np.log(2.0 * np.pi * sigma ** 2)
    location_term = 0.5 * z ** 2
    return {
        "log_score": float(np.mean(scale_term + location_term)),
        "scale_term": float(np.mean(scale_term)),
        "location_term": float(np.mean(location_term)),
        "mean_z2": float(np.mean(z ** 2)),
    }


# ------------------------------------------------------------ direction, again

def cumby_modest(y: np.ndarray, y_hat: np.ndarray,
                 newey_west_lag: int = 5) -> dict[str, float]:
    """Market-timing test that weights by magnitude (Cumby & Modest 1987).

        y_t = a + b * sign(y_hat_t) + e_t,      test b > 0

    The hit rate treats a correct call on a 2% session and on a 0.05% session as
    the same event. They are not the same event, and the difference is the whole
    economic content of a directional forecast. This regression weights each
    call by the size of the move that followed it, and returns a p-value —
    which the hit rate, as currently reported, does not have at all.

    Newey-West standard errors, same lag as the Diebold-Mariano tests, because
    the residuals of this regression are as autocorrelated as everything else
    here.

    Expected outcome for this project: insignificant. That is precisely why it
    is worth running — it converts "the model has no directional skill" from an
    eyeballed observation into a tested claim.
    """
    y = np.asarray(y, dtype=float)
    signal = np.sign(np.asarray(y_hat, dtype=float))
    mask = signal != 0
    if mask.sum() < 20:
        return {"b": float("nan"), "t_stat": float("nan"), "p_value": float("nan")}

    y, signal = y[mask], signal[mask]
    X = np.column_stack([np.ones(len(signal)), signal])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    residuals = y - X @ beta

    # Newey-West sandwich.
    n = len(y)
    xtx_inv = np.linalg.pinv(X.T @ X)
    s = (X * residuals[:, None]).T @ (X * residuals[:, None])
    for lag in range(1, min(newey_west_lag, n - 1) + 1):
        bartlett = 1.0 - lag / (newey_west_lag + 1.0)
        a = (X[lag:] * residuals[lag:, None])
        b_ = (X[:-lag] * residuals[:-lag, None])
        gamma = a.T @ b_
        s = s + bartlett * (gamma + gamma.T)
    cov = xtx_inv @ s @ xtx_inv

    se = float(np.sqrt(max(cov[1, 1], 1e-30)))
    t_stat = float(beta[1]) / se
    return {
        "b": float(beta[1]),
        "t_stat": t_stat,
        "p_value": float(2.0 * (1.0 - stats.norm.cdf(abs(t_stat)))),
    }


# ----------------------------------------------- distribution-free intervals

def fhs_draws(standardised: np.ndarray, sigma: np.ndarray, mu: np.ndarray,
              n_draws: int = 1000, warmup: int = 250,
              seed: int = 42) -> np.ndarray:
    """Filtered historical simulation: predictive draws with no assumed law.

    Standardised past residuals carry the real shape of the return
    distribution — fat tails, asymmetry and all — while the sigma forecast
    carries the time-varying scale. Resampling the former and rescaling by the
    latter gives a predictive distribution that assumes nothing about the law
    and still adapts session by session. This is the standard practitioner
    construction and it is the right control for the Gaussian version here,
    because a Gaussian 95% interval on five-session gold returns will
    under-cover for reasons that have nothing to do with the model.

    Causality is enforced by drawing only from residuals observed strictly
    before the session being forecast; ``warmup`` sessions have no pool yet and
    are returned as NaN for the caller to drop.
    """
    rng = np.random.default_rng(seed)
    standardised = np.asarray(standardised, dtype=float)
    n = len(standardised)
    out = np.full((n, n_draws), np.nan)

    for t in range(warmup, n):
        pool = standardised[:t]
        pool = pool[np.isfinite(pool)]
        if pool.size < warmup:
            continue
        idx = rng.integers(0, pool.size, n_draws)
        out[t] = mu[t] + sigma[t] * pool[idx]
    return out

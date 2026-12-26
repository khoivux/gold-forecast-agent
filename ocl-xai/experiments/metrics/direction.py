"""Metrics for the direction task.

Nothing in :mod:`metrics.accuracy` applies to a probability. RelMAE compares a
forecast to a persistence baseline on a continuous scale; a direction forecast
is a number in [0, 1] attached to a Bernoulli outcome, and it needs a proper
scoring rule, a calibration check and a reference that is not "predict zero".

Three decisions worth stating, because each is a place the result could have
been inflated:

**The reference is the causal base rate, not 50% and not 55.2%.**
Gold rose in 55.2% of five-session windows over the evaluation period, so a
coin-flip reference would credit any model with five points of free skill. But
55.2% is a full-sample quantity, and scoring against it is look-ahead: it uses
2026 to judge a forecast made in 2009. The reference here is the running share
of up-moves observed strictly before each session, which is what a forecaster
could actually have known.

**Hit rate is reported but never read on its own.**
With a base rate of 55.2%, "always up" scores 55.2%. Any forecast whose
probability stays on one side of 0.5 therefore scores *exactly* the same hit
rate no matter how much genuine information it contains, and any forecast that
crosses 0.5 at the wrong moment scores worse while being better informed. The
hit rate is a lossy summary of a probability and it is kept only because
readers expect it.

**Calibration is reported separately from discrimination.**
They fail independently and the fix is different in each case. A model can rank
sessions correctly (good AUC) while stating absurd confidence (bad reliability),
which is a scaling problem; or be perfectly calibrated and carry no information
at all, which is the base rate.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


def causal_base_rate(y: pd.Series, prior: float = 0.5) -> pd.Series:
    """Running share of up-moves using only sessions strictly before ``t``.

    This is the reference every skill score below is computed against. Shifted
    by one so the value at ``t`` cannot contain the outcome at ``t``.
    """
    values = np.asarray(y, dtype=float)
    cumulative = np.cumsum(values)
    counts = np.arange(1, len(values) + 1, dtype=float)
    running = np.concatenate([[prior], (cumulative / counts)[:-1]])
    return pd.Series(np.clip(running, 1e-6, 1 - 1e-6), index=y.index,
                     name="causal_base_rate")


def brier(y: np.ndarray, p: np.ndarray) -> float:
    """Mean squared error of the probability — a strictly proper scoring rule."""
    return float(np.mean((np.asarray(p, dtype=float)
                          - np.asarray(y, dtype=float)) ** 2))


def brier_skill_score(y: np.ndarray, p: np.ndarray,
                      p_reference: np.ndarray) -> float:
    """``1 - BS(model) / BS(reference)``. Zero means no skill, negative is worse.

    The headline number for this task, and the direct analogue of ``1 - RelMAE``
    on the regression side. Because the reference is the causal base rate, a
    value of zero is the honest outcome for a forecast that knows only that gold
    tends to rise.
    """
    denominator = brier(y, p_reference)
    if denominator <= 0:
        return float("nan")
    return 1.0 - brier(y, p) / denominator


def log_loss(y: np.ndarray, p: np.ndarray, eps: float = 1e-6) -> float:
    """Mean negative log-likelihood. Also strictly proper, and far harsher.

    Reported alongside Brier because the two disagree in an informative way:
    the log loss is unbounded as a confident forecast approaches being wrong, so
    a model that improves on Brier while worsening on log loss has bought
    accuracy with overconfidence. That is a calibration fault, and the
    reliability table below locates it.
    """
    p = np.clip(np.asarray(p, dtype=float), eps, 1 - eps)
    y = np.asarray(y, dtype=float)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def auc(y: np.ndarray, p: np.ndarray) -> float:
    """Area under the ROC curve, computed from ranks (Mann-Whitney identity).

    Measures discrimination only — whether up-sessions are given higher
    probabilities than down-sessions — and is completely blind to calibration.
    That blindness is the point: a model can be rescaled into calibration
    afterwards, but it cannot be rescaled into having information. AUC is
    therefore the test of whether any signal exists at all, independent of
    whether it is yet expressed sensibly.
    """
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    n_pos, n_neg = float(np.sum(y == 1)), float(np.sum(y == 0))
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = stats.rankdata(p)
    return float((np.sum(ranks[y == 1]) - n_pos * (n_pos + 1) / 2.0)
                 / (n_pos * n_neg))


def pesaran_timmermann(y: np.ndarray, p: np.ndarray,
                       threshold: float = 0.5) -> dict[str, float]:
    """Test of directional predictability (Pesaran & Timmermann 1992).

    Compares the observed hit rate against the hit rate that independence
    between forecast and outcome would produce, which is **not** 50% and not the
    base rate either: it is ``P*P_hat + (1-P)(1-P_hat)``, where ``P`` is the
    share of actual ups and ``P_hat`` the share of predicted ups. A model that
    predicts up 90% of the time in a market that rises 55% of the time is
    expected to be right 52% of the time by luck alone, and the naive
    base-rate comparison does not account for that.

    This is the standard test the direction column has been missing: it turns
    a hit rate into a statistic with a null distribution.
    """
    y = np.asarray(y, dtype=float)
    signal = (np.asarray(p, dtype=float) > threshold).astype(float)
    n = len(y)
    if n < 20:
        return {"hit": float("nan"), "expected": float("nan"),
                "stat": float("nan"), "p_value": float("nan")}

    hit = float(np.mean(signal == y))
    py = float(np.mean(y))
    pf = float(np.mean(signal))
    expected = py * pf + (1 - py) * (1 - pf)

    var_hit = hit * (1 - hit) / n
    var_expected = (
        ((2 * py - 1) ** 2) * pf * (1 - pf) / n
        + ((2 * pf - 1) ** 2) * py * (1 - py) / n
        + 4 * py * pf * (1 - py) * (1 - pf) / (n * n)
    )
    variance = var_hit - var_expected
    if variance <= 0:
        return {"hit": 100.0 * hit, "expected": 100.0 * expected,
                "stat": float("nan"), "p_value": float("nan")}

    stat = (hit - expected) / np.sqrt(variance)
    return {
        "hit": 100.0 * hit,
        "expected": 100.0 * expected,
        "stat": float(stat),
        # One-sided: the alternative of interest is skill, not anti-skill.
        "p_value": float(1.0 - stats.norm.cdf(stat)),
    }


def reliability_curve(y: np.ndarray, p: np.ndarray,
                      n_bins: int = 10) -> pd.DataFrame:
    """Observed frequency against stated probability, by bin.

    Answers "when the model says 60%, does it happen 60% of the time". Bins are
    quantiles of the forecast rather than fixed width, because a forecast that
    lives inside [0.51, 0.58] — which is what a direction model on gold
    actually produces — would put every observation in one fixed-width bin and
    show nothing.
    """
    p = np.asarray(p, dtype=float)
    y = np.asarray(y, dtype=float)
    edges = np.unique(np.quantile(p, np.linspace(0, 1, n_bins + 1)))
    if len(edges) < 3:
        return pd.DataFrame()

    which = np.clip(np.digitize(p, edges[1:-1]), 0, len(edges) - 2)
    rows = []
    for b in range(len(edges) - 1):
        mask = which == b
        if not mask.any():
            continue
        rows.append({
            "bin": b,
            "p_mean": float(np.mean(p[mask])),
            "observed": float(np.mean(y[mask])),
            "n": int(mask.sum()),
        })
    table = pd.DataFrame(rows)
    if not table.empty:
        table["gap"] = table["observed"] - table["p_mean"]
    return table


def murphy_decomposition(y: np.ndarray, p: np.ndarray,
                         n_bins: int = 10) -> dict[str, float]:
    """Split the Brier score into reliability, resolution and uncertainty.

        BS = reliability - resolution + uncertainty

    ``reliability`` is miscalibration and should be near zero (lower is better).
    ``resolution`` is how far the conditional outcome rates move away from the
    overall rate — **this is the information content**, and it is the term that
    is zero for a constant forecast however well calibrated.
    ``uncertainty`` is ``p(1-p)`` of the climatology and belongs to the problem,
    not the model.

    Worth reporting because it separates "the model knows nothing" from "the
    model knows something but states it badly", which a single Brier score
    cannot distinguish and which call for completely different responses.
    """
    y = np.asarray(y, dtype=float)
    curve = reliability_curve(y, p, n_bins)
    base = float(np.mean(y))
    uncertainty = base * (1 - base)
    if curve.empty:
        return {"reliability": float("nan"), "resolution": float("nan"),
                "uncertainty": uncertainty}

    n = len(y)
    reliability = float(np.sum(curve["n"] * (curve["p_mean"] - curve["observed"]) ** 2) / n)
    resolution = float(np.sum(curve["n"] * (curve["observed"] - base) ** 2) / n)
    return {"reliability": reliability, "resolution": resolution,
            "uncertainty": uncertainty}


def summarise(predictions: pd.DataFrame, config_names: list[str] | None = None,
              reference: str = "B1") -> pd.DataFrame:
    """The direction task's main table.

    ``predictions`` holds ``y_true`` in {0, 1} and one probability column per
    configuration. The reference for every skill score is the causal base rate,
    supplied either as the ``reference`` column or recomputed if absent.
    """
    reserved = {"y_true", "price"}
    names = config_names or [c for c in predictions.columns if c not in reserved]
    y = predictions["y_true"].to_numpy(dtype=float)

    p_ref = (predictions[reference].to_numpy(dtype=float)
             if reference in predictions.columns
             else causal_base_rate(predictions["y_true"]).to_numpy(dtype=float))

    rows = []
    for name in names:
        p = predictions[name].to_numpy(dtype=float)
        pt = pesaran_timmermann(y, p)
        murphy = murphy_decomposition(y, p)
        rows.append({
            "config": name,
            "brier": brier(y, p),
            "bss": brier_skill_score(y, p, p_ref),
            "log_loss": log_loss(y, p),
            "auc": auc(y, p),
            "hit_pct": pt["hit"],
            "pt_expected": pt["expected"],
            "pt_stat": pt["stat"],
            "pt_p": pt["p_value"],
            "reliability": murphy["reliability"],
            "resolution": murphy["resolution"],
            "p_mean": float(np.mean(p)),
            "p_sd": float(np.std(p)),
        })
    return pd.DataFrame(rows).set_index("config")

"""Drift response — group C of the spec.

The eight regimes are fixed in the config *before* any result is seen, and the
seven boundaries between them are the pre-registered transition points.

**That choice turned out to measure nothing, and the fix is in this file.**
Run against the calendar boundaries, every online configuration returned
``recovery_time = 0`` at all seven transitions and ``max_degradation = 1.03``,
indistinguishable from one another. The reason is not a coding error: nothing
discontinuous happens on 2016-01-01. The fading estimator has a 200-session
memory, so ``L_t`` has not moved by the tenth session after an arbitrary
calendar date, the ``<= 1.1 * L_base`` condition is already satisfied at k=0,
and the metric is structurally pinned to zero. Meanwhile the drift detector
located 21 confirmed events on entirely different dates.

So the table is now computed at **three** sets of anchors, and all three are
reported:

``boundaries``   the pre-registered regime edges. Kept because it is what was
                 registered, and because it does separate B2 (degradation 2.05,
                 4.60 at T4) from the online configurations.
``detected``     the dates each configuration's own detector confirmed drift.
                 This answers "how well does it recover from what it noticed".
``empirical``    dates where ``L_t`` actually jumped, taken from the baseline's
                 curve and shared across configurations. This is the honest
                 one: a common set of hard moments, chosen without reference to
                 any configuration's detector, so the comparison stays fair.

Two numbers per transition:

``recovery_time``
    Sessions until the fading error returns to within 10% of its pre-transition
    level **and stays there for ten consecutive sessions**. The hold condition
    is not optional — without it a single lucky session counts as recovery.

``max_degradation``
    Worst fading error in the 120 sessions after the transition, as a multiple
    of the pre-transition level.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def transition_dates(regimes: list[dict]) -> list[pd.Timestamp]:
    """The boundaries between adjacent regimes — seven for eight regimes."""
    return [pd.Timestamp(regime["start"]) for regime in regimes[1:]]


def empirical_jump_dates(
    fading: pd.Series,
    threshold: float = 1.25,
    lookback: int = 60,
    min_gap: int = 120,
) -> list[pd.Timestamp]:
    """Dates where the fading error genuinely jumped.

    A session qualifies when ``L_t`` exceeds ``threshold`` times its trailing
    ``lookback``-session mean. Consecutive qualifying sessions describe one
    event, so ``min_gap`` enforces a separation and the first session of each
    cluster is kept — that is the moment the model was hit, which is what
    recovery should be measured from.

    The caller derives these from the **baseline's** curve, never from a
    configuration under test. Choosing anchors from a model's own errors would
    let a model that degrades gently pick easier anchors than one that degrades
    sharply, and the comparison would be meaningless.
    """
    values = fading.to_numpy(dtype=float)
    index = fading.index
    out: list[pd.Timestamp] = []
    last = -min_gap
    for t in range(lookback, len(values)):
        trailing = float(np.mean(values[t - lookback:t]))
        if trailing <= 0 or not np.isfinite(trailing):
            continue
        if values[t] > threshold * trailing and t - last >= min_gap:
            out.append(index[t])
            last = t
    return out


def censored_median(times: list[float], n_total: int, max_search: int) -> float:
    """Median recovery time with the non-recoveries kept in the denominator.

    ``mean_recovery`` over only the anchors that recovered is biased, and the
    bias is not small. Measured on this project's own output, B2 scored
    ``mean_recovery = 0.0`` — identical to M1a — while failing to recover at 3
    of 7 transitions, because those three were dropped from the average. A
    configuration that recovers quickly at 2 of 7 anchors would beat one that
    recovers slowly at all 7.

    This is right-censored data. Because every censored observation is censored
    administratively at ``max_search``, which exceeds every observed recovery
    time, the Kaplan-Meier median reduces to an exact order statistic: if more
    than half the anchors recovered, the median is the usual middle value; if
    half or fewer did, the median lies beyond the search window and no finite
    value exists, which is reported as NaN rather than invented.
    """
    if n_total == 0:
        return float("nan")
    if len(times) * 2 <= n_total:
        return float("nan")      # median exceeds max_search; read n_not_recovered
    padded = sorted(times) + [float(max_search)] * (n_total - len(times))
    return float(np.median(padded))


def response_at(
    fading: pd.Series,
    transition: pd.Timestamp,
    baseline_window: int = 60,
    recovery_threshold: float = 1.1,
    recovery_hold: int = 10,
    max_search: int = 250,
    degradation_window: int = 120,
) -> dict[str, float]:
    """Recovery time and worst degradation around one transition."""
    index = fading.index
    position = int(index.searchsorted(transition))
    if position < baseline_window or position >= len(fading):
        return {"recovery_time": np.nan, "max_degradation": np.nan, "baseline": np.nan}

    values = fading.to_numpy(dtype=float)
    baseline = float(np.mean(values[position - baseline_window:position]))
    if not np.isfinite(baseline) or baseline <= 0:
        return {"recovery_time": np.nan, "max_degradation": np.nan, "baseline": np.nan}

    after = values[position:position + max_search]
    within = after <= recovery_threshold * baseline

    recovery = np.nan
    for k in range(len(within) - recovery_hold + 1):
        if within[k:k + recovery_hold].all():
            recovery = float(k)
            break

    degradation_slice = values[position:position + degradation_window]
    degradation = (
        float(np.max(degradation_slice) / baseline) if degradation_slice.size else np.nan
    )

    return {
        "recovery_time": recovery,
        "max_degradation": degradation,
        "baseline": baseline,
    }


def response_table(
    fading_by_config: dict[str, pd.Series],
    anchors,
    settings: dict,
    anchors_by_config: dict[str, list] | None = None,
) -> pd.DataFrame:
    """Table 3 — every configuration against every anchor date.

    ``anchors`` is a list of timestamps, or, for backward compatibility, the
    regime list, in which case the boundaries are derived from it.
    ``anchors_by_config`` overrides it per configuration, which is how the
    detector-anchored variant is built.

    ``recovery_time`` of NaN is reported as "did not recover" rather than being
    silently dropped; a configuration that never comes back is the most
    interesting observation in the table.
    """
    if anchors and isinstance(anchors[0], dict):
        anchors = transition_dates(anchors)
    rows = []
    for name, fading in fading_by_config.items():
        row: dict[str, float | str] = {"config": name}
        recoveries, degradations = [], []
        own = (anchors_by_config or {}).get(name, anchors)
        for i, transition in enumerate(own, start=1):
            result = response_at(
                fading,
                transition,
                baseline_window=settings.get("baseline_window", 60),
                recovery_threshold=settings.get("recovery_threshold", 1.1),
                recovery_hold=settings.get("recovery_hold", 10),
                max_search=settings.get("recovery_max_search", 250),
                degradation_window=settings.get("degradation_window", 120),
            )
            row[f"T{i}_recovery"] = result["recovery_time"]
            row[f"T{i}_degradation"] = result["max_degradation"]
            if np.isfinite(result["recovery_time"]):
                recoveries.append(result["recovery_time"])
            if np.isfinite(result["max_degradation"]):
                degradations.append(result["max_degradation"])

        # median_recovery, not mean: see censored_median.
        row["median_recovery"] = censored_median(
            recoveries, len(own), settings.get("recovery_max_search", 250)
        )
        row["mean_recovery_uncensored"] = (
            float(np.mean(recoveries)) if recoveries else np.nan
        )
        row["mean_degradation"] = float(np.mean(degradations)) if degradations else np.nan
        row["n_anchors"] = len(own)
        row["n_not_recovered"] = len(own) - len(recoveries)
        rows.append(row)

    return pd.DataFrame(rows).set_index("config")

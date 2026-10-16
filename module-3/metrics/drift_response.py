"""Drift response — group C of the spec.

The eight regimes are fixed in the config *before* any result is seen, which is
what keeps this honest: the seven boundaries between adjacent regimes are the
transition points, and each configuration is scored on how it behaves around
them.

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
    regimes: list[dict],
    settings: dict,
) -> pd.DataFrame:
    """Table 3 — every configuration against every transition.

    ``recovery_time`` of NaN is reported as "did not recover" rather than being
    silently dropped; a configuration that never comes back is the most
    interesting observation in the table.
    """
    transitions = transition_dates(regimes)
    rows = []
    for name, fading in fading_by_config.items():
        row: dict[str, float | str] = {"config": name}
        recoveries, degradations = [], []
        for i, transition in enumerate(transitions, start=1):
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

        row["mean_recovery"] = float(np.mean(recoveries)) if recoveries else np.nan
        row["mean_degradation"] = float(np.mean(degradations)) if degradations else np.nan
        row["n_not_recovered"] = len(transitions) - len(recoveries)
        rows.append(row)

    return pd.DataFrame(rows).set_index("config")

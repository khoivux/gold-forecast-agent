"""Computational cost — group D of the spec.

The accuracy question may come out a draw. The cost question will not, and a
draw on accuracy plus an eight-fold cost advantage is still a complete result
about online learning. That is why these three numbers sit in their own table
rather than as a footnote.

``samples_touched`` (D1)
    Machine-independent. An online learner touches each sample once; periodic
    retraining touches ``retrains x window x epochs``.

``update_ms`` mean **and** max (D2)
    Both are required. B2 is faster than online on an ordinary session and
    stalls on a retrain session; only the max exposes that.

``stored_samples`` (D3)
    What the learner must keep. 0 for online, the window size for B2.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def cost_table(result) -> pd.DataFrame:
    """Table 2 of the report."""
    rows = []
    for name in result.config_names:
        times = np.asarray(result.update_ms.get(name, []), dtype=float)
        rows.append({
            "config": name,
            "samples_touched": result.samples_touched.get(name, 0),
            "update_ms_mean": float(np.mean(times)) if times.size else 0.0,
            "update_ms_max": float(np.max(times)) if times.size else 0.0,
            "stored_samples": result.stored_samples.get(name, 0),
        })

    table = pd.DataFrame(rows).set_index("config")
    online = table["samples_touched"].replace(0, np.nan).min()
    table["relative_touches"] = table["samples_touched"] / online if online else np.nan
    return table


def ageing_curve(
    errors: pd.Series, model_age: pd.Series, bucket: int = 7
) -> pd.DataFrame:
    """MAE grouped by how old the B2 model was — the single most direct test.

    A rising curve means the periodically retrained model goes stale between
    refits, which is the case for online learning. A flat curve means quarterly
    retraining is already enough, and that is a publishable answer too.
    """
    aligned = pd.DataFrame({
        "abs_error": errors.abs(),
        "age": model_age.reindex(errors.index),
    }).dropna()
    if aligned.empty:
        return pd.DataFrame()

    aligned["bucket"] = (aligned["age"] // bucket).astype(int) * bucket
    grouped = aligned.groupby("bucket")["abs_error"].agg(["mean", "count"])
    grouped.columns = ["mae", "n_sessions"]
    grouped.index.name = "model_age_sessions"
    return grouped


def ageing_rate(curve: pd.DataFrame) -> float:
    """Percent increase in MAE from the first half of a retrain cycle to the second."""
    if curve.empty or len(curve) < 2:
        return float("nan")
    midpoint = len(curve) // 2
    first = float(np.average(curve["mae"][:midpoint], weights=curve["n_sessions"][:midpoint]))
    second = float(np.average(curve["mae"][midpoint:], weights=curve["n_sessions"][midpoint:]))
    return 100.0 * (second - first) / first if first > 0 else float("nan")

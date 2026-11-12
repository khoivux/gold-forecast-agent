"""Time-resolved error — group B of the spec.

A cumulative mean is useless for spotting decay: after three thousand sessions
a bad month barely moves it. The fading estimator from Gama et al. (2013) keeps
two scalars and forgets the distant past geometrically, which is what makes the
G1 plot readable.

    S_t = |e_t| + alpha * S_{t-1}
    N_t = 1     + alpha * N_{t-1}
    L_t = S_t / N_t

``alpha = 0.995`` gives an effective window of 200 sessions. Do **not** reuse
``alpha = 0.9994`` from the 2013 paper: it was tuned on streams of hundreds of
thousands of samples, and on 4,481 sessions its memory horizon exceeds the whole
evaluation period, which makes the curve flat and meaningless.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def fading_error(errors: pd.Series, alpha: float = 0.995) -> pd.Series:
    """The ``L_t`` curve. Same index as ``errors``."""
    s = 0.0
    n = 0.0
    out = np.empty(len(errors), dtype=float)
    for i, error in enumerate(np.abs(errors.to_numpy(dtype=float))):
        s = error + alpha * s
        n = 1.0 + alpha * n
        out[i] = s / n
    return pd.Series(out, index=errors.index, name="fading_error")


def cumulative_error(errors: pd.Series) -> pd.Series:
    """Running mean absolute error — the slow-moving companion to ``L_t``."""
    absolute = np.abs(errors.to_numpy(dtype=float))
    return pd.Series(
        np.cumsum(absolute) / np.arange(1, len(absolute) + 1),
        index=errors.index,
        name="cumulative_error",
    )


def q_statistic(
    errors: pd.Series, baseline_errors: pd.Series, alpha: float = 0.995
) -> pd.Series:
    """``Q_t^alpha`` from Gama et al. — signed log ratio against the baseline.

    Negative means the model is currently beating the baseline. The numerator
    and denominator use the *previous* accumulators, as in the paper, so the
    value at ``t`` reflects the new error against the history before it.

    Note the identity worth stating in the report: ``Q`` is the log of a
    RelMAE computed with fading weights, so the single headline number and this
    curve are the same quantity at two resolutions.
    """
    s_model = 0.0
    s_base = 0.0
    out = np.empty(len(errors), dtype=float)

    model_abs = np.abs(errors.to_numpy(dtype=float))
    base_abs = np.abs(baseline_errors.to_numpy(dtype=float))

    for i in range(len(model_abs)):
        numerator = model_abs[i] + alpha * s_model
        denominator = base_abs[i] + alpha * s_base
        out[i] = np.log(numerator / denominator) if denominator > 0 else np.nan
        s_model = numerator
        s_base = denominator

    return pd.Series(out, index=errors.index, name="q_statistic")


def sessions_to_competence(
    errors: pd.Series, baseline_errors: pd.Series, alpha: float = 0.995
) -> int | None:
    """First session where the running RelMAE drops below 1.0.

    Diagnostic only — it is meaningless for B1 and B2, which do not learn, so it
    never enters the ranking table.
    """
    q = q_statistic(errors, baseline_errors, alpha)
    below = np.flatnonzero(q.to_numpy() < 0.0)
    return int(below[0]) + 1 if below.size else None

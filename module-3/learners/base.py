"""Common learner interface for the prequential loop.

Every configuration in the spec — baseline, periodic retrain, fully online —
answers the same two calls, so the loop never branches on which one it holds.

Two counters live here rather than in the loop because only the learner knows
them:

``samples_touched``
    Metric D1. How many times a sample was handed to an update routine,
    cumulative. Machine-independent, which is the point: it compares an online
    learner against a retraining one without a stopwatch.

``stored_samples``
    Metric D3. How many past samples the learner must keep in memory. 0 for a
    true online learner, ``window`` for periodic retraining.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np


class BaseLearner(ABC):
    """Predict first, learn later. The loop guarantees that ordering."""

    def __init__(self, name: str):
        self.name = name
        self.samples_touched = 0

    @abstractmethod
    def predict(self, x: np.ndarray) -> float:
        """Forecast for the scaled target. Must not mutate learner state."""

    @abstractmethod
    def learn(self, x: np.ndarray, y: float) -> None:
        """Consume one matured (features, label) pair."""

    @property
    def stored_samples(self) -> int:
        return 0

    def on_drift(self) -> str:
        """React to a confirmed drift. Returns a short label for the log.

        The default is to do nothing, which is correct for the baseline and for
        a learner whose adaptation is already internal (ARF replaces its own
        drifting trees). Learners with inertia override it.
        """
        return "none"

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"{type(self).__name__}({self.name!r})"


class ZeroForecast(BaseLearner):
    """Configuration B1 — the persistence baseline.

    The target is a log-return, so "tomorrow's price equals today's" is exactly
    ``y_hat = 0``. This is deliberately *not* CapyMOA's ``NoChange`` regressor,
    which predicts the previously seen label; on a return series that is last
    period's return, a different and materially worse baseline. Žliobaitė et al.
    (2015) require the no-change comparison precisely because autocorrelated
    series make a naive forecast hard to beat, so the baseline has to be the
    right naive forecast.

    Touches nothing, stores nothing: D1 = D3 = 0.
    """

    def __init__(self, name: str = "B1"):
        super().__init__(name)

    def predict(self, x: np.ndarray) -> float:
        return 0.0

    def learn(self, x: np.ndarray, y: float) -> None:
        return None


class LastValueForecast(BaseLearner):
    """Persistence baseline for a target that is not centred on zero.

    The auxiliary task predicts realised volatility, which is strictly positive
    and strongly autocorrelated. Forecasting 0 there would not be a naive
    forecast, it would be a broken one, and any model at all would appear to
    crush it. The right naive forecast is "the same as last time", so that is
    what this returns.

    It remembers one number, which is why ``stored_samples`` stays 0.
    """

    def __init__(self, name: str = "B1"):
        super().__init__(name)
        self._last = 0.0

    def predict(self, x: np.ndarray) -> float:
        return self._last

    def learn(self, x: np.ndarray, y: float) -> None:
        self._last = float(y)


class CausalMeanForecast(BaseLearner):
    """B0 — predict the average return seen so far. The drift baseline.

    "Tomorrow equals today" (B1, ``y_hat = 0``) is the right null for an asset
    with no trend. It is the wrong null for one that has trended for a decade,
    and gold went from about $1,200 in 2017 to $4,190 in 2026. Over such a
    stretch any learner that merely picks up "gold tends to rise" beats B1, and
    the win says nothing about timing.

    That is not hypothetical here. Every positive return result in this project
    so far appeared only in the second half of the evaluation period — the
    trending half — and module-2's synthetic data showed exactly this failure
    mode: a constant equal to the drift beat every one of its six models.

    So the real question is not "does the model beat zero" but "does the model
    beat the drift". This learner answers the second one with nothing but the
    past: the running mean of the labels that have matured, so it cannot know
    the 2017-2026 drift before it has happened.

    ``alpha`` below 1 fades the mean and lets it track a changing drift, which
    makes it a *stronger* opponent; the default 1.0 is the expanding mean, which
    is the stricter test of the models only in the sense that it is the most
    standard (Welch & Goyal 2008 use the historical mean as the benchmark).
    """

    def __init__(self, name: str = "B0", alpha: float = 1.0):
        super().__init__(name)
        self.alpha = float(alpha)
        self._sum = 0.0
        self._n = 0.0

    def predict(self, x: np.ndarray) -> float:
        return self._sum / self._n if self._n > 0 else 0.0

    def learn(self, x: np.ndarray, y: float) -> None:
        self._sum = float(y) + self.alpha * self._sum
        self._n = 1.0 + self.alpha * self._n
        self.samples_touched += 1

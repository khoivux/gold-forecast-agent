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

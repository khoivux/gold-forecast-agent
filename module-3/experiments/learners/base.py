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


class CombinationForecast(BaseLearner):
    """Mean of univariate predictive regressions (Rapach, Strauss & Zhou 2010).

    The one well-established positive result against the historical mean. In
    the equity-premium literature almost every individual predictor fails out of
    sample against the historical average (Welch & Goyal 2008), yet the simple
    average of the univariate forecasts beats it consistently. The mechanism is
    shrinkage: each univariate regression is "historical mean plus one slope",
    and averaging K of them divides every slope's contribution by K, so the
    combination stays close to the drift and only moves where several
    predictors agree. That is exactly the right behaviour on a target where the
    drift is most of what can be forecast.

    Each regression is ordinary least squares on an expanding window, kept as
    five running sums so an update is O(1) per feature. Until a feature has
    enough history for a stable slope, it contributes the running mean alone.
    """

    def __init__(self, n_features: int, name: str = "COMB", min_obs: int = 60):
        super().__init__(name)
        k = int(n_features)
        self.min_obs = int(min_obs)
        self._n = 0.0
        self._sy = 0.0
        self._sx = np.zeros(k)
        self._sxx = np.zeros(k)
        self._sxy = np.zeros(k)

    def predict(self, x: np.ndarray) -> float:
        if self._n <= 0:
            return 0.0
        mean_y = self._sy / self._n
        if self._n < self.min_obs:
            return mean_y
        x = np.asarray(x, dtype=float)
        denom = self._n * self._sxx - self._sx ** 2
        with np.errstate(divide="ignore", invalid="ignore"):
            slope = np.where(np.abs(denom) > 1e-12,
                             (self._n * self._sxy - self._sx * self._sy) / denom,
                             0.0)
        intercept = (self._sy - slope * self._sx) / self._n
        forecasts = intercept + slope * x
        value = float(np.mean(forecasts))
        return value if np.isfinite(value) else mean_y

    def learn(self, x: np.ndarray, y: float) -> None:
        x = np.asarray(x, dtype=float)
        y = float(y)
        self._n += 1.0
        self._sy += y
        self._sx += x
        self._sxx += x * x
        self._sxy += x * y
        self.samples_touched += 1


class ResidualOnDrift(BaseLearner):
    """Predict the drift explicitly, and let a learner model only what is left.

    ``y_hat = mean_so_far + inner(x)``, with ``inner`` trained on
    ``y - mean_so_far``.

    Written because of a suspicion about this project's own main learner. The
    Passive-Aggressive regressor uses an epsilon-insensitive loss with
    epsilon = 0.5 on a target scaled to unit volatility, and it does not update
    at all while its error stays inside that band. The drift is about 0.03 of a
    standard deviation per session — far inside the band — so the learner may
    never pick it up. Every other learner here has to rediscover the drift
    through its intercept with a tiny step size, spending capacity it could put
    on timing. Handing the drift over explicitly removes both problems, and
    what the inner learner then adds is, by construction, the part that is not
    drift — which is the question that actually matters.
    """

    def __init__(self, inner: BaseLearner, name: str | None = None):
        super().__init__(name or f"R({inner.name})")
        self.inner = inner
        self.base = CausalMeanForecast(name=f"{self.name}:mean")

    def predict(self, x: np.ndarray) -> float:
        return self.base.predict(x) + self.inner.predict(x)

    def learn(self, x: np.ndarray, y: float) -> None:
        # The mean used for the residual is the one forecast BEFORE this sample
        # is seen, so the inner learner's target is causal too.
        residual = float(y) - self.base.predict(x)
        self.inner.learn(x, residual)
        self.base.learn(x, y)
        self.samples_touched = self.inner.samples_touched

    def on_drift(self) -> str:
        return f"residual+{self.inner.on_drift()}"


class IgnoreDrift(BaseLearner):
    """The same learner with its drift reaction switched off — a control arm.

    Any learner here can be told "drift confirmed", and each reacts in its own
    way: the online linear learners collapse their Polyak average onto the live
    weights, the regime library archives and may recall a model, the continual
    learner builds a candidate. Comparing two such reactions directly confounds
    two questions: does reaction A help, and does doing nothing help?

    Round 6 hit exactly that. The regime library beat plain online learning
    with p = 0.024, yet recalled a model only once; on its other drifts it did
    nothing, while plain online learning reset its average. The gain could have
    come from the recall or from skipping the reset. Wrapping a learner in this
    class gives the arm that separates them: identical in every way, and inert
    when drift is confirmed.
    """

    def __init__(self, inner: BaseLearner, name: str | None = None):
        super().__init__(name or f"NR({inner.name})")
        self.inner = inner

    def predict(self, x: np.ndarray) -> float:
        return self.inner.predict(x)

    def learn(self, x: np.ndarray, y: float) -> None:
        self.inner.learn(x, y)
        self.samples_touched = self.inner.samples_touched

    def get_state(self):
        getter = getattr(self.inner, "get_state", None)
        return getter() if getter is not None else None

    def on_drift(self) -> str:
        return "ignored"


class Frozen(BaseLearner):
    """A learner that never learns after construction — the offline model.

    The comparison this thesis's title implies is "a model trained once,
    offline, then deployed" against "the same model that keeps learning
    online". Every configuration in the project so far either learns online
    (M1a, M2, M3) or retrains on a schedule (B2); none stands still. Wrapping a
    seeded learner in this class gives the train-once model, identical to the
    online one in every way except that ``learn`` does nothing.
    """

    def __init__(self, inner: BaseLearner, name: str | None = None):
        super().__init__(name or f"FROZEN({inner.name})")
        self.inner = inner

    def predict(self, x: np.ndarray) -> float:
        return self.inner.predict(x)

    def learn(self, x: np.ndarray, y: float) -> None:
        return None

    def get_state(self):
        getter = getattr(self.inner, "get_state", None)
        return getter() if getter is not None else None

    def on_drift(self) -> str:
        return "frozen"

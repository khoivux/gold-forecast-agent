"""Online shrinkage calibration.

A forecaster can have real skill and still lose to a weaker one by stating that
skill too confidently. For squared loss the scale that minimises error is not
1.0 but the correlation between forecast and outcome: a model whose forecasts
correlate 0.26 with reality should be making forecasts about a quarter as large
as reality varies, not two fifths.

Measured on the volatility task, the online learner was running at 0.39 times
the target's spread against an optimal 0.26 — over-confident by half. It is not
a modelling error. It is a calibration error, and it has a closed form:

    lambda* = cov(y, y_hat) / var(y_hat)

which is exactly the slope of regressing the outcome on the forecast.

This wrapper tracks that ratio with fading estimators and applies it. Two
properties make it safe in a streaming setting:

* it is **causal** — ``lambda`` at step t uses only pairs seen before t;
* it **adapts** — the fading window lets the shrinkage tighten when the model
  loses skill and relax when it regains it, which is the behaviour you want
  across a regime change.

It cannot invent skill. If the base learner is uninformative, ``lambda`` goes to
zero and the wrapper degrades gracefully to the baseline, which is the correct
thing to do rather than a failure.
"""

from __future__ import annotations

import numpy as np

from .base import BaseLearner


class ShrinkageCalibrator(BaseLearner):
    """Scale a learner's output by an online estimate of the optimal shrinkage.

    Parameters
    ----------
    inner:
        Any learner. Its own ``learn`` and ``on_drift`` are passed through.
    alpha:
        Fading factor for the covariance and variance estimates. 0.995 matches
        the reporting metric, an effective window of 200 sessions.
    warmup:
        Pairs needed before the estimate is used. Before that the forecast is
        passed through unchanged.
    max_lambda:
        Cap. The theory allows values above 1 when a model under-states its
        skill, but on a noisy target that is nearly always an artefact of a
        short window, so the default forbids inflation.
    """

    def __init__(self, inner: BaseLearner, alpha: float = 0.995, warmup: int = 100,
                 max_lambda: float = 1.0, name: str | None = None):
        super().__init__(name or f"cal({inner.name})")
        self.inner = inner
        self.alpha = float(alpha)
        self.warmup = int(warmup)
        self.max_lambda = float(max_lambda)

        self._n = 0.0
        self._sum_w = 0.0
        self._cov = 0.0        # faded sum of y * y_hat
        self._var = 0.0        # faded sum of y_hat^2
        self._seen = 0

    @property
    def lam(self) -> float:
        if self._seen < self.warmup or self._var <= 1e-12:
            return 1.0
        return float(np.clip(self._cov / self._var, 0.0, self.max_lambda))

    def predict(self, x: np.ndarray) -> float:
        return self.lam * self.inner.predict(x)

    def learn(self, x: np.ndarray, y: float) -> None:
        # Score the raw forecast made before this sample was learned from.
        raw = self.inner.predict(x)
        self._cov = float(y) * raw + self.alpha * self._cov
        self._var = raw * raw + self.alpha * self._var
        self._seen += 1

        self.inner.learn(x, y)
        self.samples_touched = self.inner.samples_touched

    @property
    def stored_samples(self) -> int:
        return self.inner.stored_samples

    def get_state(self):
        """Inner weights scaled by the current lambda — what it predicts with."""
        getter = getattr(self.inner, "get_state", None)
        if getter is None:
            return None
        state = getter()
        if state is None:
            return None
        coef, intercept = state
        return (self.lam * coef, self.lam * intercept)

    def on_drift(self) -> str:
        """Reset the calibration along with the model: the old ratio no longer holds."""
        self._cov = self._var = 0.0
        self._seen = 0
        inner_action = self.inner.on_drift()
        return f"reset_calibration+{inner_action}"

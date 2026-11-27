"""Weighted pool of experts — step 6 of the spec.

Keep several learners running side by side and blend their forecasts, weighting
each by how well it has been doing lately:

    w_j  ∝  exp( -eta * fading_error_j )          then normalised to sum to 1

Two things come out of this, and the second is arguably worth more than the
first.

**Robustness.** Over a long run the blend does not fall far behind the best
single expert in the pool, and you never have to guess in advance which expert
that will be. On a series whose regime changes every few years, that guess is
not available anyway.

**Material for the explanation layer.** The weight trajectory *is* the regime
story, in a form a person can read: "in March 2020 the weight collapsed onto the
zero forecast — nothing in the pool could predict that month". Module 2 can turn
that straight into text. A single model gives no equivalent.

Gama et al. (2013) suggest exactly this in their conclusion: tracking the best
expert and dynamic weighted majority are direct applications of the fading
estimator used elsewhere in this project.

On drift the pool resets **only its weakest expert**. Resetting everything
throws away the one thing that took the longest to build, and regimes do come
back — the 2011-2015 bear market and the 2024+ run are mirror images.
"""

from __future__ import annotations

import numpy as np

from .base import BaseLearner


class WeightedPool(BaseLearner):
    """Blend several experts, weighting by exponentially faded recent error.

    Parameters
    ----------
    experts:
        Mapping of expert name to learner. All are trained on every sample;
        only the weighting changes.
    eta:
        Sharpness of the weighting. 0 is a plain average; large values collapse
        onto the current best. The spec suggests searching 1 to 10.
    alpha:
        Fading factor for each expert's error, matching the reporting metric.
    """

    def __init__(self, experts: dict[str, BaseLearner], eta: float = 3.0,
                 alpha: float = 0.995, name: str = "POOL"):
        super().__init__(name)
        if not experts:
            raise ValueError("a pool needs at least one expert")
        self.experts = dict(experts)
        self.eta = float(eta)
        self.alpha = float(alpha)

        self._s = {key: 0.0 for key in self.experts}
        self._n = {key: 0.0 for key in self.experts}
        self._last_predictions: dict[str, float] = {}
        self.weight_history: list[tuple[int, dict[str, float]]] = []
        self._step = 0

    # ------------------------------------------------------------- weighting

    def _fading_error(self, key: str) -> float:
        return self._s[key] / self._n[key] if self._n[key] > 0 else 0.0

    @property
    def weights(self) -> dict[str, float]:
        """Softmax over negative faded error. Uniform until anyone has an error."""
        errors = np.array([self._fading_error(k) for k in self.experts], dtype=float)
        if not np.any(errors > 0):
            uniform = 1.0 / len(self.experts)
            return {key: uniform for key in self.experts}

        # subtract the min before exponentiating: the shift cancels in the
        # normalisation and keeps exp() away from underflow
        scores = -self.eta * (errors - errors.min())
        weights = np.exp(scores)
        weights /= weights.sum()
        return dict(zip(self.experts, weights))

    @property
    def weakest(self) -> str:
        return max(self.experts, key=self._fading_error)

    # --------------------------------------------------------------- learner

    def predict(self, x: np.ndarray) -> float:
        self._last_predictions = {
            key: expert.predict(x) for key, expert in self.experts.items()
        }
        weights = self.weights
        value = sum(weights[key] * self._last_predictions[key] for key in self.experts)
        return float(value) if np.isfinite(value) else 0.0

    def learn(self, x: np.ndarray, y: float) -> None:
        for key, expert in self.experts.items():
            # Score each expert on its own forecast, not on the blend, so the
            # weighting reflects individual skill.
            prediction = self._last_predictions.get(key)
            if prediction is None:
                prediction = expert.predict(x)
            error = abs(float(y) - prediction)

            self._s[key] = error + self.alpha * self._s[key]
            self._n[key] = 1.0 + self.alpha * self._n[key]
            expert.learn(x, y)

        self.samples_touched += len(self.experts)
        self._step += 1
        if self._step % 5 == 0:          # thin the trace; 5 sessions is plenty
            self.weight_history.append((self._step, self.weights))

    @property
    def stored_samples(self) -> int:
        return sum(expert.stored_samples for expert in self.experts.values())

    def on_drift(self) -> str:
        """Reset the weakest expert only, and let it re-earn its weight."""
        weakest = self.weakest
        expert = self.experts[weakest]
        if hasattr(expert, "on_drift"):
            expert.on_drift()
        # Clear its error history so the pool does not hold the old failure
        # against a learner that has just been reset.
        self._s[weakest] = 0.0
        self._n[weakest] = 0.0
        return f"reset_weakest:{weakest}"

    def weights_frame(self):
        """Weight trajectory as a DataFrame — the input to the XAI narrative."""
        import pandas as pd

        if not self.weight_history:
            return pd.DataFrame()
        steps, rows = zip(*self.weight_history)
        return pd.DataFrame(list(rows), index=pd.Index(steps, name="step"))

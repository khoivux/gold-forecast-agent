"""Time-varying parameter regression via a Kalman filter.

This is the classical statistical answer to the same question the online
learners address: how should a linear model's coefficients change as the world
changes? Passive-Aggressive and SGD answer it with a step rule chosen by
hand-tuning. The Kalman filter answers it from a stated model of how the
coefficients drift, and returns a posterior variance alongside each estimate —
so unlike the others it knows how sure it is.

State-space form, coefficients following a random walk:

    beta_t = beta_{t-1} + w_t,     w_t ~ N(0, Q)      (how fast the world moves)
    y_t    = x_t' beta_t + v_t,    v_t ~ N(0, R)      (how noisy one observation is)

The ratio ``Q/R`` is the only thing that really matters: it is the signal-to-noise
assumption, and it plays exactly the role a learning rate plays in SGD. Large
Q/R tracks fast and chases noise; small Q/R is stable and slow. Unlike a
learning rate, it has units and an interpretation.

Included because it is the fairest possible opponent for the project's online
linear learners: same hypothesis class, same inputs, same single pass — only
the update rule differs, and this one is derived rather than tuned.
"""

from __future__ import annotations

import numpy as np

from .base import BaseLearner


class KalmanLinearLearner(BaseLearner):
    """Online linear regression with Kalman-updated, time-varying coefficients.

    Parameters
    ----------
    n_features:
        Width of the feature vector.
    q:
        State noise per step, as a multiple of the identity. How much the
        coefficients are assumed to drift between sessions.
    r:
        Observation noise variance. On the volatility-scaled target this is
        close to 1 by construction, which is a useful sanity anchor.
    p0:
        Initial coefficient uncertainty. Large means "no prior opinion".
    """

    def __init__(self, n_features: int, q: float = 1e-5, r: float = 1.0,
                 p0: float = 1.0, name: str = "kalman"):
        super().__init__(name)
        self.n_features = int(n_features)
        self.q = float(q)
        self.r = float(r)

        self.beta = np.zeros(self.n_features, dtype=float)
        self.P = np.eye(self.n_features, dtype=float) * float(p0)
        self._Q = np.eye(self.n_features, dtype=float) * self.q

    def predict(self, x: np.ndarray) -> float:
        value = float(np.dot(self.beta, np.asarray(x, dtype=float)))
        return value if np.isfinite(value) else 0.0

    def learn(self, x: np.ndarray, y: float) -> None:
        x = np.asarray(x, dtype=float)

        # Predict step: coefficients drift, so uncertainty grows.
        P = self.P + self._Q

        # Update step.
        Px = P @ x
        innovation_var = float(x @ Px) + self.r
        if innovation_var <= 1e-12 or not np.isfinite(innovation_var):
            self.P = P
            return

        gain = Px / innovation_var
        residual = float(y) - float(np.dot(self.beta, x))

        self.beta = self.beta + gain * residual
        # Joseph-free symmetric form is enough here; re-symmetrise to stop
        # round-off from slowly destroying positive-definiteness over 6,000 steps.
        self.P = P - np.outer(gain, Px)
        self.P = 0.5 * (self.P + self.P.T)

        self.samples_touched += 1

    def get_state(self):
        return (self.beta.copy(), 0.0)

    @property
    def coefficient_uncertainty(self) -> np.ndarray:
        """Posterior standard deviation of each coefficient."""
        return np.sqrt(np.clip(np.diag(self.P), 0.0, None))

    def on_drift(self) -> str:
        """Re-inflate the covariance so the filter re-learns quickly.

        The coefficients are kept — they are still the best estimate — but the
        certainty about them is not, because the regime that produced it has
        just been declared over. This is the Kalman equivalent of resetting a
        learning rate, and it is the natural way for this model to react.
        """
        self.P = self.P + np.eye(self.n_features) * 0.5
        return "inflate_covariance"

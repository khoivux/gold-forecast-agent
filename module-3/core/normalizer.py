"""Running statistics. Nothing here ever sees the whole series.

The spec forbids computing a mean or standard deviation over the full stream:
that lets the far future set the scale for an early sample, which is leakage
through the back door. Everything below updates one observation at a time using
Welford's algorithm, so the statistics at step ``t`` depend only on steps
``<= t``.
"""

from __future__ import annotations

import numpy as np


class RunningStandardizer:
    """Per-column standardisation with winsorising, updated online.

    Usage inside the prequential loop is always *transform first, then update* —
    the same discipline as predict-then-train. Transforming with statistics that
    already include the current row is a small leak, but it is still a leak.
    """

    def __init__(self, n_features: int, clip_sigma: float = 3.0, eps: float = 1e-8):
        self.n = 0
        self.mean = np.zeros(n_features, dtype=np.float64)
        self._m2 = np.zeros(n_features, dtype=np.float64)
        self.clip_sigma = float(clip_sigma)
        self.eps = float(eps)

    @property
    def std(self) -> np.ndarray:
        if self.n < 2:
            return np.ones_like(self.mean)
        return np.sqrt(self._m2 / (self.n - 1))

    def update(self, x: np.ndarray) -> None:
        x = np.asarray(x, dtype=np.float64)
        self.n += 1
        delta = x - self.mean
        self.mean += delta / self.n
        self._m2 += delta * (x - self.mean)

    def transform(self, x: np.ndarray) -> np.ndarray:
        """Standardise with the statistics seen so far, then winsorize."""
        x = np.asarray(x, dtype=np.float64)
        if self.n < 2:
            return np.clip(x, -self.clip_sigma, self.clip_sigma)
        z = (x - self.mean) / np.maximum(self.std, self.eps)
        return np.clip(z, -self.clip_sigma, self.clip_sigma)


class FadingMean:
    """Exponentially fading mean, the estimator from Gama et al. (2013).

        S_t = x_t + alpha * S_{t-1}
        N_t = 1   + alpha * N_{t-1}
        mean_t = S_t / N_t

    Two scalars, no array. ``alpha = 0.995`` gives an effective window of
    ``1 / (1 - alpha) = 200`` sessions.
    """

    def __init__(self, alpha: float = 0.995):
        self.alpha = float(alpha)
        self.s = 0.0
        self.n = 0.0

    def update(self, x: float) -> float:
        self.s = float(x) + self.alpha * self.s
        self.n = 1.0 + self.alpha * self.n
        return self.value

    @property
    def value(self) -> float:
        return self.s / self.n if self.n > 0 else float("nan")

    @property
    def effective_window(self) -> float:
        return 1.0 / (1.0 - self.alpha)

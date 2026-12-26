"""Two-tier drift detection.

The tiers exist because the two signals arrive at different times:

**Tier 1 — feature drift.** Needs no label, so it is available the same session.
A Kolmogorov-Smirnov test per feature against a reference window. It can only
raise a *warning*: a shift in the inputs does not by itself mean the mapping
from inputs to target has changed (covariate shift is not concept drift).

**Tier 2 — error drift.** Needs the label, so it is late by ``h`` sessions, but
it is the only evidence that the model itself has stopped working. Only this
tier is allowed to declare drift.

Between them sits the fast warning from Gama et al. (2013): the ratio of two
fading means of the error, one slow and one quick. It reacts roughly ten times
faster than ADWIN, and the authors warn in the same paper that it false-alarms
easily — which is exactly why it warns rather than decides.

Three operational rules, all of which matter more than the detector choice:

* **warm-up** — a detector with no reference fires on noise;
* **cooldown + reset after a drift** — otherwise it re-detects the same event
  on the data it has already flagged;
* **persistence** — a signal must hold for ``k`` sessions to count, which
  filters single-session spikes.

One number is deliberately not copied from the 2013 paper: ``alpha = 0.9994``
was tuned on streams of hundreds of thousands of samples. On 4,481 sessions its
memory horizon is longer than the whole evaluation period.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from enum import Enum

import numpy as np
from scipy import stats


class DriftState(str, Enum):
    MONITOR = "monitor"
    PRE_ARMED = "pre_armed"
    DRIFT = "drift"


@dataclass
class DriftEvent:
    step: int
    timestamp: object
    detector: str
    level: str          # "warning" | "drift"
    statistic: float
    action: str = ""


class ErrorDriftDetector:
    """Tier 2 — ADWIN and Page-Hinkley on the normalised absolute error.

    The error is divided by ``scale`` and clipped to ``[0, 1]``. ADWIN's
    Hoeffding bound assumes a bounded stream; feeding raw errors that range over
    orders of magnitude makes its threshold meaningless.

    Page-Hinkley is one-sided, which suits the question better: an error that
    suddenly *falls* is not a reason to retrain.
    """

    def __init__(self, scale: float, adwin_delta: float = 0.002,
                 ph_delta: float = 0.005, ph_threshold: float = 50.0):
        from capymoa.drift.detectors import ADWIN, PageHinkley

        self.scale = float(scale) if scale > 0 else 1.0
        self._adwin_cls, self._ph_cls = ADWIN, PageHinkley
        self._adwin_delta = adwin_delta
        self._ph_delta, self._ph_threshold = ph_delta, ph_threshold
        self.reset()

    def reset(self) -> None:
        self.adwin = self._adwin_cls(delta=self._adwin_delta)
        self.page_hinkley = self._ph_cls(
            delta=self._ph_delta, lambda_=self._ph_threshold
        )

    def update(self, error: float) -> tuple[bool, str]:
        value = min(abs(float(error)) / self.scale, 1.0)
        self.adwin.add_element(value)
        self.page_hinkley.add_element(value)

        if self.adwin.detected_change():
            return True, "adwin"
        if self.page_hinkley.detected_change():
            return True, "page_hinkley"
        return False, ""


class RatioWarningDetector:
    """Fast warning from the ratio of two fading means (Gama et al., 2013).

        R(i) = M_alpha2(i) / M_alpha1(i)      with alpha2 < alpha1

    The quick estimator moves first, so the ratio climbs as soon as the error
    rises. Page-Hinkley on that ratio gives an early flag. Warning only.
    """

    def __init__(self, alpha_1: float = 0.997, alpha_2: float = 0.98,
                 threshold: float = 0.15, min_samples: int = 100):
        self.alpha_1, self.alpha_2 = float(alpha_1), float(alpha_2)
        self.threshold = float(threshold)
        self.min_samples = int(min_samples)
        self.reset()

    def reset(self) -> None:
        self._s1 = self._n1 = self._s2 = self._n2 = 0.0
        self._seen = 0
        self.ratio = 1.0

    def update(self, error: float) -> bool:
        value = abs(float(error))
        self._s1 = value + self.alpha_1 * self._s1
        self._n1 = 1.0 + self.alpha_1 * self._n1
        self._s2 = value + self.alpha_2 * self._s2
        self._n2 = 1.0 + self.alpha_2 * self._n2
        self._seen += 1

        slow = self._s1 / self._n1 if self._n1 > 0 else 0.0
        quick = self._s2 / self._n2 if self._n2 > 0 else 0.0
        self.ratio = quick / slow if slow > 1e-12 else 1.0

        if self._seen < self.min_samples:
            return False
        return self.ratio > 1.0 + self.threshold


class FeatureDriftDetector:
    """Tier 1 — a KS test per feature, reference window against current window.

    Written out rather than taken from a library so the multiple-comparison rule
    is visible. With twenty features at alpha = 0.05 you expect one false
    positive every session, so two corrections apply together:

    * Bonferroni on alpha, and
    * a feature must not count alone — at least ``min_drifted_ratio`` of the
      columns have to move before this says anything.
    """

    def __init__(self, n_features: int, window: int = 200, alpha: float = 0.05,
                 min_drifted_ratio: float = 0.30, bonferroni: bool = True):
        self.n_features = int(n_features)
        self.window = int(window)
        self.alpha = alpha / self.n_features if bonferroni else alpha
        self.min_drifted_ratio = float(min_drifted_ratio)

        self._reference: deque[np.ndarray] = deque(maxlen=self.window)
        self._current: deque[np.ndarray] = deque(maxlen=self.window)
        self.last_drifted_ratio = 0.0

    def reset(self) -> None:
        self._reference.clear()
        self._current.clear()

    def update(self, x: np.ndarray) -> bool:
        self._current.append(np.asarray(x, dtype=float))
        if len(self._reference) < self.window:
            self._reference.append(np.asarray(x, dtype=float))
            return False
        if len(self._current) < self.window:
            return False

        reference = np.vstack(self._reference)
        current = np.vstack(self._current)
        drifted = 0
        for j in range(self.n_features):
            _, p_value = stats.ks_2samp(reference[:, j], current[:, j])
            if p_value < self.alpha:
                drifted += 1

        self.last_drifted_ratio = drifted / self.n_features
        if self.last_drifted_ratio >= self.min_drifted_ratio:
            # Adopt the current window as the new reference; otherwise the same
            # shift keeps firing for the next `window` sessions.
            self._reference = deque(self._current, maxlen=self.window)
            self._current.clear()
            return True
        return False


@dataclass
class DriftController:
    """Runs the tiers and decides what the state machine should do.

    Only tier 2 can declare drift. Tier 1 and the fast ratio move the state to
    PRE_ARMED, which is the signal to prepare — collect a fresh window, apply a
    cheap update — without paying for a retrain.
    """

    error_detector: ErrorDriftDetector
    ratio_detector: RatioWarningDetector
    feature_detector: FeatureDriftDetector | None = None
    warmup: int = 200
    cooldown: int = 50
    persistence: int = 3

    state: DriftState = DriftState.MONITOR
    events: list[DriftEvent] = field(default_factory=list)
    _seen: int = 0
    _last_drift_step: int = -10_000
    _consecutive: int = 0

    def observe_features(self, x: np.ndarray, step: int, timestamp) -> None:
        """Label-free tier. Can only pre-arm."""
        if self.feature_detector is None:
            return
        if self.feature_detector.update(x) and self._armed(step):
            self.state = DriftState.PRE_ARMED
            self.events.append(DriftEvent(
                step, timestamp, "feature_ks", "warning",
                self.feature_detector.last_drifted_ratio,
            ))

    def observe_error(self, error: float, step: int, timestamp) -> DriftState:
        """Label-bearing tier. The only path to DRIFT."""
        self._seen += 1

        if self.ratio_detector.update(error) and self._armed(step):
            self._consecutive += 1
        else:
            self._consecutive = 0

        if self._consecutive >= self.persistence and self._armed(step):
            if self.state is DriftState.MONITOR:
                self.state = DriftState.PRE_ARMED
                self.events.append(DriftEvent(
                    step, timestamp, "fading_ratio", "warning",
                    self.ratio_detector.ratio,
                ))

        detected, source = self.error_detector.update(error)
        if not (detected and self._armed(step)):
            return self.state

        # No "k consecutive detections" rule here, deliberately. ADWIN and
        # Page-Hinkley are *event* detectors: after firing, ADWIN drops the
        # stale half of its window, so by construction it cannot fire again on
        # the next sample. Requiring consecutive hits silences it completely —
        # an earlier version of this file did exactly that and reported zero
        # drifts over 4,473 sessions while standalone ADWIN found four.
        #
        # Persistence belongs to the ratio tier above, where the signal is a
        # continuous threshold crossing and a single spike really can be noise.
        self.state = DriftState.DRIFT
        self._last_drift_step = step
        self._consecutive = 0
        self.events.append(DriftEvent(step, timestamp, source, "drift", float("nan")))
        return self.state

    def acknowledge(self, action: str) -> None:
        """Called once the state machine has reacted; clears the detectors."""
        if self.events:
            self.events[-1].action = action
        self.error_detector.reset()
        self.ratio_detector.reset()
        if self.feature_detector is not None:
            self.feature_detector.reset()
        self.state = DriftState.MONITOR

    def _armed(self, step: int) -> bool:
        return (
            self._seen >= self.warmup
            and step - self._last_drift_step >= self.cooldown
        )


def build_controller(config: dict, n_features: int, error_scale: float) -> DriftController:
    """Assemble the controller from the ``drift`` block of the config."""
    drift_cfg = config["drift"]
    ph_cfg = drift_cfg.get("page_hinkley", {})

    return DriftController(
        error_detector=ErrorDriftDetector(
            scale=error_scale,
            adwin_delta=drift_cfg.get("adwin", {}).get("delta", 0.002),
            ph_delta=ph_cfg.get("delta", 0.005),
            ph_threshold=ph_cfg.get("threshold", 50.0),
        ),
        ratio_detector=RatioWarningDetector(
            alpha_1=ph_cfg.get("alpha_1", 0.997),
            alpha_2=ph_cfg.get("alpha_2", 0.98),
            threshold=drift_cfg.get("ratio_threshold", 0.15),
        ),
        feature_detector=FeatureDriftDetector(
            n_features=n_features,
            window=drift_cfg.get("feature_ks", {}).get("window", 200),
            alpha=drift_cfg.get("feature_ks", {}).get("alpha", 0.05),
            min_drifted_ratio=drift_cfg.get("feature_ks", {}).get("min_drifted_ratio", 0.30),
        ) if drift_cfg.get("feature_ks", {}).get("enabled", True) else None,
        warmup=drift_cfg.get("warmup_samples", 200),
        cooldown=drift_cfg.get("cooldown_bars", 50),
        persistence=drift_cfg.get("persistence_bars", 3),
    )

"""Recurring-concept library: remember each regime's model and recall it.

This project's continual learner (M3) answers drift by retraining: it builds a
candidate on the recent window mixed with a replay sample from older regimes,
and a gate rejects candidates that forget. Measured on the 8x8 regime matrix,
that machinery did not reduce forgetting relative to plain online learning
(difference -0.0028, p = 0.684), and the reason is instructive: catastrophic
forgetting is a risk *created by* retraining, and the replay and the gate were
cleaning up a risk the retraining itself introduced.

There is a different answer to "how do you adapt without forgetting", and it
fits this data better. Market regimes **recur**. Calm and stressed volatility
states alternate — the textbook case for regime-switching models (Hamilton
1989) — and gold has gone through bull, bear and sideways phases more than
once. When a regime returns, the model that was learned the last time it was
here is already the right model. Nothing has to be relearned; it has to be
*recalled*.

So on every confirmed drift:

    1. ARCHIVE   freeze the active model's weights into the library — the
                 regime that just ended is kept, never overwritten
    2. COMPARE   score every model in the library, and the active one, on the
                 most recent ``window`` samples — the start of the new regime
    3. RECALL    load the winner's weights into the active learner, which then
                 keeps learning online from that starting point

Forgetting is impossible by construction: an archived model is never trained
again. Adaptation still happens: the active learner moves with every sample.
The only question is whether recalling is better than carrying on — which is
exactly what step 2 measures, on data the recalled model never saw.

The library is capped; when full, the oldest entry that has never been
recalled is dropped first, so regimes that keep coming back stay.

References: the general idea is the recurring-concept line of stream learning
(e.g. Gonçalves & Barros 2013, "RCD: A recurring concept drift framework",
Pattern Recognition Letters). This is a deliberately minimal version of it.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from .base import BaseLearner


@dataclass
class Archived:
    """One frozen regime model."""

    coef: np.ndarray
    intercept: float
    archived_at: int
    recalls: int = 0


@dataclass
class RecallEvent:
    step: int
    chosen: str            # "active" or "lib<k>"
    mae_active: float
    mae_best: float
    library_size: int
    scores: dict = field(default_factory=dict)
    trigger: str = "drift"


class RegimeLibraryLearner(BaseLearner):
    """Online linear learner with a library of archived regime models.

    Parameters
    ----------
    inner:
        The active online learner. Must expose ``get_state()`` returning
        ``(coef, intercept)``; ``seed_weights`` must be able to write such a
        pair back into it.
    seed_weights:
        ``(learner, coef, intercept) -> bool``. The same function M2 and M3
        use to write batch weights into an online learner.
    window:
        Recent samples used to compare models when a drift is confirmed.
    capacity:
        Maximum archived models.
    margin:
        A library model must beat the active one by this fraction to be
        recalled. Without a margin the learner would swap on noise.
    """

    def __init__(self, inner: BaseLearner,
                 seed_weights: Callable[[BaseLearner, np.ndarray, float], bool],
                 name: str = "LIB", window: int = 60, capacity: int = 8,
                 margin: float = 0.02, check_every: int | None = None,
                 switch_test: str = "margin", alpha: float = 0.05):
        super().__init__(name)
        self.inner = inner
        self.seed_weights = seed_weights
        self.window = int(window)
        self.capacity = int(capacity)
        self.margin = float(margin)
        # Added for round 7. Drift is confirmed only two or three times per
        # run, so a library that consults itself only on drift recalled a
        # model ONCE per asset in round 6 — evidence about one decision, not
        # about the mechanism. With ``check_every`` set, the library is also
        # consulted on a fixed schedule. Archiving still happens only on drift,
        # so the library keeps its meaning of one model per regime. ``None``
        # reproduces round 6 exactly.
        self.check_every = int(check_every) if check_every else None
        # Added for round 8. Round 7 showed that a fixed 2% margin on a
        # 60-session MAE is far inside the sampling noise of that MAE:
        # palladium recalled 18 times, swinging between two models almost
        # every quarter. "dm" replaces the margin with a one-sided
        # Diebold-Mariano test on the comparison window, so a library model
        # is recalled only when it is SIGNIFICANTLY better. "margin"
        # reproduces rounds 6 and 7 exactly.
        if switch_test not in ("margin", "dm"):
            raise ValueError(f"switch_test must be 'margin' or 'dm', not {switch_test!r}")
        self.switch_test = switch_test
        self.alpha = float(alpha)

        self.library: list[Archived] = []
        self._recent: deque[tuple[np.ndarray, float]] = deque(maxlen=self.window)
        self._step = 0
        self.events: list[RecallEvent] = []

    # ------------------------------------------------------------ learner

    def predict(self, x: np.ndarray) -> float:
        return self.inner.predict(x)

    def learn(self, x: np.ndarray, y: float) -> None:
        self._recent.append((np.asarray(x, dtype=float), float(y)))
        self.inner.learn(x, y)
        self._step += 1
        self.samples_touched = self.inner.samples_touched
        if (self.check_every and self.library
                and self._step % self.check_every == 0):
            self._consult(trigger="schedule", archive=False)

    @property
    def stored_samples(self) -> int:
        return len(self._recent)

    def get_state(self):
        return self.inner.get_state()

    # ------------------------------------------------------------ drift

    def on_drift(self) -> str:
        return self._consult(trigger="drift", archive=True)

    def _consult(self, trigger: str, archive: bool) -> str:
        state = self.inner.get_state()
        if state is None or len(self._recent) < max(10, self.window // 3):
            return "library:insufficient"

        coef, intercept = state
        X = np.vstack([row for row, _ in self._recent])
        y = np.array([label for _, label in self._recent], dtype=float)

        def mae(c, b) -> float:
            return float(np.mean(np.abs(y - (X @ c + b))))

        # Score BEFORE archiving, so the active model competes as itself.
        mae_active = mae(coef, intercept)
        scores = {f"lib{k}": mae(m.coef, m.intercept)
                  for k, m in enumerate(self.library)}

        # 1. archive the regime that just ended (on drift only)
        if archive:
            self._archive(coef.copy(), float(intercept))

        # 2-3. recall the best library model if it clearly beats the active one
        chosen = "active"
        mae_best = mae_active
        if scores:
            best_key = min(scores, key=scores.get)
            if self.switch_test == "dm":
                k = int(best_key[3:])
                cand = self.library[k]
                d = (np.abs(y - (X @ cand.coef + cand.intercept))
                     - np.abs(y - (X @ coef + intercept)))
                wins = self._dm_one_sided(d) < self.alpha
            else:
                wins = scores[best_key] < mae_active * (1.0 - self.margin)
            if wins:
                k = int(best_key[3:])
                model = self.library[k]
                if self.seed_weights(self.inner, model.coef.copy(),
                                     float(model.intercept)):
                    model.recalls += 1
                    chosen, mae_best = best_key, scores[best_key]

        self.events.append(RecallEvent(
            step=self._step, chosen=chosen, mae_active=mae_active,
            mae_best=mae_best, library_size=len(self.library), scores=scores,
            trigger=trigger,
        ))
        return f"library:{chosen}"

    @staticmethod
    def _dm_one_sided(d: np.ndarray, lag: int = 5) -> float:
        """p-value that the mean loss differential is negative (candidate better)."""
        from scipy import stats
        n = len(d)
        if n < 10:
            return 1.0
        m = float(np.mean(d))
        c = d - m
        v = float(np.mean(c * c))
        for k in range(1, min(lag, n - 1) + 1):
            v += 2.0 * (1.0 - k / (lag + 1.0)) * float(np.mean(c[k:] * c[:-k]))
        if v <= 0:
            return 1.0
        return float(stats.norm.cdf(m / np.sqrt(v / n)))

    def _archive(self, coef: np.ndarray, intercept: float) -> None:
        if len(self.library) >= self.capacity:
            # Drop the oldest model that has never been recalled; regimes that
            # keep returning are the point of keeping a library at all.
            never = [i for i, m in enumerate(self.library) if m.recalls == 0]
            drop = never[0] if never else 0
            self.library.pop(drop)
        self.library.append(Archived(coef, intercept, archived_at=self._step))

    # ------------------------------------------------------------ report

    def report(self) -> dict:
        recalls = [e for e in self.events if e.chosen != "active"]
        return {
            "drifts": sum(e.trigger == "drift" for e in self.events),
            "checks": sum(e.trigger == "schedule" for e in self.events),
            "recalls": len(recalls),
            "library_size": len(self.library),
            "mean_gain_on_recall": (
                float(np.mean([1 - e.mae_best / e.mae_active for e in recalls]))
                if recalls else float("nan")),
        }

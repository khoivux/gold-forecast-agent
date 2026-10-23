"""Continual learning: what actually happens when drift is confirmed.

Detecting drift and then nudging the current model is not continual learning —
it is a reflex. The loop below is the real thing:

    confirmed drift
        -> close the segment, so history gains a new "regime"
        -> build a candidate on  recent window  UNION  replay buffer
        -> run it in SHADOW for K sessions: it learns and is scored, but its
           forecasts are not used
        -> gate it on two tests at once:
             (a) it must beat the champion on the recent window by a margin,
             (b) it must not lose more than epsilon on the exam sets drawn
                 from older regimes
        -> promote only if both pass; otherwise keep the champion and log why

Test (b) is the part that makes this continual rather than merely adaptive. A
candidate trained only on recent data will always win test (a) — that is what
makes catastrophic forgetting so easy to cause and so easy to miss. The exam
sets are held out by :class:`SegmentedReplayBuffer` and never enter training,
so (b) is a real measurement and not a formality.

Shadow mode exists because a candidate can win a validation comparison by luck.
Making it earn the same verdict over K live sessions before it is allowed to
answer costs nothing but patience.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
from sklearn.linear_model import HuberRegressor

from learners.base import BaseLearner

from .replay import SegmentedReplayBuffer


@dataclass
class PromotionRecord:
    """One candidate's full verdict, for the report."""

    step: int
    promoted: bool
    reason: str
    mae_champion_recent: float
    mae_candidate_recent: float
    mae_champion_exam: float
    mae_candidate_exam: float
    n_exam_segments: int
    exam_by_segment: dict = field(default_factory=dict)


class ContinualLearner(BaseLearner):
    """Champion/challenger driven by drift, with replay and a forgetting gate.

    Parameters
    ----------
    factory:
        Builds a fresh learner of the same class as the champion. Called once
        per candidate.
    seed_weights:
        ``(learner, coef, intercept) -> bool``; writes a batch fit into an
        online learner. This is the parameter-level link between the offline
        candidate and the online challenger, and it is what lets a candidate
        start from the retrained solution rather than from zero.
    candidate_builder:
        ``(name, features, labels, weights) -> learner``. Replaces the
        batch-fit-then-seed route for learners that have no weight vector to
        seed (round 31: a random forest is trained by streaming the candidate
        set through it). ``None`` keeps the linear route.
    recent_window, replay_samples:
        Size of the two halves of the candidate's training set. Their ratio is
        the adapt-versus-remember dial and is worth ablating.
    delta:
        Required margin on recent data. 0.02 means "2% better, not merely
        better".
    epsilon:
        Tolerated loss on the exam sets. 0.05 means "may forget up to 5%".
    shadow_bars:
        Sessions a candidate must survive before the verdict is taken.
    """

    def __init__(
        self,
        factory: Callable[[str], BaseLearner],
        seed_weights: Callable[[BaseLearner, np.ndarray, float], bool],
        buffer: SegmentedReplayBuffer,
        name: str = "M3",
        recent_window: int = 500,
        replay_samples: int = 200,
        delta: float = 0.02,
        epsilon: float = 0.05,
        shadow_bars: int = 20,
        huber_delta: float = 1.5,
        min_candidate_samples: int = 100,
        batch_fit: Callable | None = None,
        candidate_builder: Callable | None = None,
    ):
        super().__init__(name)
        self.factory = factory
        self.seed_weights = seed_weights
        self.buffer = buffer

        self.recent_window = int(recent_window)
        self.replay_samples = int(replay_samples)
        self.delta = float(delta)
        self.epsilon = float(epsilon)
        self.shadow_bars = int(shadow_bars)
        self.huber_delta = float(huber_delta)
        self.min_candidate_samples = int(min_candidate_samples)
        # How a candidate is fitted from (recent window UNION replay). Defaults
        # to the robust regression the regression tasks use; the direction task
        # passes a logistic fit instead, since a Huber fit on a 0/1 label would
        # produce a linear probability model that leaves [0, 1].
        self.batch_fit = batch_fit or self._huber_fit
        self.candidate_builder = candidate_builder

        self.champion = factory(f"{name}:champion")
        self.challenger: BaseLearner | None = None

        self._recent: deque[tuple[np.ndarray, float]] = deque(maxlen=self.recent_window)
        self._shadow_champion: list[float] = []
        self._shadow_candidate: list[float] = []
        self._step = 0

        self.promotions: list[PromotionRecord] = []
        self.n_candidates = 0
        self.n_promoted = 0
        self.n_rejected = 0
        self.exam_history: list[dict] = []

    # --------------------------------------------------------------- learner

    def predict(self, x: np.ndarray) -> float:
        return self.champion.predict(x)

    def learn(self, x: np.ndarray, y: float) -> None:
        x = np.asarray(x, dtype=float)

        # Score both before either learns: test-then-train, for the challenger
        # as much as for the champion.
        if self.challenger is not None:
            self._shadow_champion.append(abs(y - self.champion.predict(x)))
            self._shadow_candidate.append(abs(y - self.challenger.predict(x)))

        self.champion.learn(x, y)
        self.samples_touched += 1

        if self.challenger is not None:
            self.challenger.learn(x, y)
            self.samples_touched += 1
            if len(self._shadow_candidate) >= self.shadow_bars:
                self._decide()

        self._recent.append((x, float(y)))
        self.buffer.add(x, y, self._step)
        self._step += 1

    @property
    def stored_samples(self) -> int:
        return len(self._recent) + len(self.buffer)

    def get_state(self):
        """Whatever the current champion knows. The challenger is not yet in use."""
        getter = getattr(self.champion, "get_state", None)
        return getter() if getter is not None else None

    # ------------------------------------------------------------ drift hook

    def on_drift(self) -> str:
        """Confirmed drift: close the segment and start a candidate."""
        if self.challenger is not None:
            return "shadow_already_running"

        self.buffer.close_segment(self._step)

        features, labels, weights = self._candidate_dataset()
        if features is None:
            return "insufficient_data"

        if self.candidate_builder is not None:
            # A streamed learner remembers the last samples best, so the replay
            # (older regimes) goes first and the recent window last, in order.
            n_recent = len(self._recent)
            order = np.r_[np.arange(n_recent, len(labels)), np.arange(n_recent)]
            features, labels, weights = features[order], labels[order], weights[order]
            self.challenger = self.candidate_builder(
                f"{self.name}:candidate{self.n_candidates}", features, labels, weights)
            self.n_candidates += 1
            self._shadow_champion.clear()
            self._shadow_candidate.clear()
            return f"candidate_{self.n_candidates - 1}_shadow"

        try:
            coef, intercept = self.batch_fit(features, labels, weights)
        except (ValueError, FloatingPointError, np.linalg.LinAlgError):
            return "candidate_fit_failed"

        candidate = self.factory(f"{self.name}:candidate{self.n_candidates}")
        if not self.seed_weights(candidate, np.ravel(coef), float(intercept)):
            return "seed_failed"

        self.challenger = candidate
        self.n_candidates += 1
        self._shadow_champion.clear()
        self._shadow_candidate.clear()
        return f"candidate_{self.n_candidates - 1}_shadow"

    def _huber_fit(self, features: np.ndarray, labels: np.ndarray,
                   weights: np.ndarray) -> tuple[np.ndarray, float]:
        """The default candidate fitter: robust linear regression."""
        import warnings

        model = HuberRegressor(epsilon=self.huber_delta, alpha=1e-4, max_iter=2000)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model.fit(features, labels, sample_weight=weights)
        return np.ravel(model.coef_), float(model.intercept_)

    def _candidate_dataset(self):
        """Recent window UNION replay sample, with age-decayed weights."""
        if len(self._recent) < self.min_candidate_samples:
            return None, None, None

        recent_x = np.vstack([row for row, _ in self._recent])
        recent_y = np.array([label for _, label in self._recent], dtype=float)
        recent_w = np.ones(len(recent_y), dtype=float)

        replay_x, replay_y, replay_w = self.buffer.sample(
            self.replay_samples, self._step
        )
        if replay_y.size == 0:
            return recent_x, recent_y, recent_w

        return (
            np.vstack([recent_x, replay_x]),
            np.concatenate([recent_y, replay_y]),
            np.concatenate([recent_w, replay_w]),
        )

    # ------------------------------------------------------------- the gate

    @staticmethod
    def _mae(learner: BaseLearner, features: np.ndarray, labels: np.ndarray) -> float:
        if labels.size == 0:
            return float("nan")
        predictions = np.array([learner.predict(row) for row in features], dtype=float)
        return float(np.mean(np.abs(labels - predictions)))

    def _exam_scores(self) -> tuple[float, float, dict, int]:
        """MAE of champion and candidate on every closed segment's exam slice."""
        exams = self.buffer.exam_sets(exclude_current=True)
        if not exams:
            return float("nan"), float("nan"), {}, 0

        per_segment, champ_all, cand_all = {}, [], []
        for segment_id, (features, labels) in exams.items():
            champ = self._mae(self.champion, features, labels)
            cand = self._mae(self.challenger, features, labels)
            per_segment[segment_id] = {"champion": champ, "candidate": cand}
            champ_all.append(champ)
            cand_all.append(cand)

        return float(np.mean(champ_all)), float(np.mean(cand_all)), per_segment, len(exams)

    def _decide(self) -> None:
        champ_recent = float(np.mean(self._shadow_champion))
        cand_recent = float(np.mean(self._shadow_candidate))
        champ_exam, cand_exam, per_segment, n_exams = self._exam_scores()

        better_now = cand_recent < champ_recent * (1.0 - self.delta)
        # No exam sets yet (first segment) means forgetting cannot be measured,
        # so the gate falls back to the recent test alone and says so.
        forgets_little = (
            True if not np.isfinite(champ_exam)
            else cand_exam < champ_exam * (1.0 + self.epsilon)
        )

        if better_now and forgets_little:
            reason = "promoted"
        elif not better_now:
            reason = "rejected:no_gain_on_recent"
        else:
            reason = "rejected:forgetting_on_exam"

        self.promotions.append(PromotionRecord(
            step=self._step,
            promoted=better_now and forgets_little,
            reason=reason,
            mae_champion_recent=champ_recent,
            mae_candidate_recent=cand_recent,
            mae_champion_exam=champ_exam,
            mae_candidate_exam=cand_exam,
            n_exam_segments=n_exams,
            exam_by_segment=per_segment,
        ))

        if better_now and forgets_little:
            self.champion = self.challenger
            self.n_promoted += 1
        else:
            self.n_rejected += 1

        self.challenger = None
        self._shadow_champion.clear()
        self._shadow_candidate.clear()

        if per_segment:
            self.exam_history.append({"step": self._step, **{
                f"seg{k}_champion": v["champion"] for k, v in per_segment.items()
            }})

    # ------------------------------------------------------------- reporting

    def report(self) -> dict:
        return {
            "candidates": self.n_candidates,
            "promoted": self.n_promoted,
            "rejected": self.n_rejected,
            "segments": self.buffer.n_segments,
            "replay_size": len(self.buffer),
            "exam_segments": len(self.buffer.exam_sets()),
        }

    def promotions_frame(self):
        import pandas as pd

        if not self.promotions:
            return pd.DataFrame()
        return pd.DataFrame([{
            "step": r.step, "promoted": r.promoted, "reason": r.reason,
            "mae_champ_recent": r.mae_champion_recent,
            "mae_cand_recent": r.mae_candidate_recent,
            "mae_champ_exam": r.mae_champion_exam,
            "mae_cand_exam": r.mae_candidate_exam,
            "n_exam_segments": r.n_exam_segments,
        } for r in self.promotions])

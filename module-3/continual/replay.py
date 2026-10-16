"""Replay buffer — the memory that makes continual learning possible.

Retraining on the most recent window alone is the fastest way to produce
catastrophic forgetting: the model becomes excellent at the current regime and
loses the previous one entirely. Since market regimes recur — the 2011-2015
bear market and the 2024+ run are mirror images of each other — forgetting is
not a theoretical concern here.

Two design choices matter more than the buffer size.

**Segments come from the drift detector, not from a calendar.** Every confirmed
drift closes the current segment and opens a new one, so the partition of
history into "regimes" is produced by the same mechanism that decides when to
retrain. It costs nothing extra and keeps the two consistent.

**The exam partition is disjoint by construction.** A fraction of every segment
is routed to an exam set that ``sample`` can never return. Measuring forgetting
on data the candidate was trained on would be meaningless, and a flag on a
shared array is too easy to get wrong — so these are different arrays.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class Segment:
    """One stretch of history between two detected drifts."""

    segment_id: int
    start_step: int
    end_step: int | None = None

    # reservoir sample used for training candidates
    features: list[np.ndarray] = field(default_factory=list)
    labels: list[float] = field(default_factory=list)
    steps: list[int] = field(default_factory=list)
    n_seen: int = 0

    # disjoint slice reserved for measuring forgetting
    exam_features: list[np.ndarray] = field(default_factory=list)
    exam_labels: list[float] = field(default_factory=list)

    def __len__(self) -> int:
        return len(self.labels)


class SegmentedReplayBuffer:
    """Per-segment reservoir sample plus a disjoint exam partition.

    Parameters
    ----------
    per_segment_quota:
        Reservoir size per segment. Reservoir sampling keeps a uniform sample of
        a stream of unknown length using fixed memory, so an old segment is
        represented just as fairly as a recent one.
    exam_fraction:
        Share of incoming samples routed to the exam partition instead.
    exam_quota:
        Cap on the exam partition per segment.
    decay_lambda, weight_floor:
        Sample weights fall off exponentially with age but never below the
        floor. The floor is what stops old regimes from being effectively
        deleted; without it, weighting and truncation become the same thing.
    """

    def __init__(
        self,
        per_segment_quota: int = 500,
        exam_fraction: float = 0.10,
        exam_quota: int = 120,
        decay_lambda: float = 0.0005,
        weight_floor: float = 0.05,
        seed: int = 42,
    ):
        self.per_segment_quota = int(per_segment_quota)
        self.exam_fraction = float(exam_fraction)
        self.exam_quota = int(exam_quota)
        self.decay_lambda = float(decay_lambda)
        self.weight_floor = float(weight_floor)
        self._rng = np.random.default_rng(seed)

        self.segments: list[Segment] = [Segment(segment_id=0, start_step=0)]

    # ------------------------------------------------------------------ state

    @property
    def current(self) -> Segment:
        return self.segments[-1]

    @property
    def n_segments(self) -> int:
        return len(self.segments)

    def __len__(self) -> int:
        return sum(len(s) for s in self.segments)

    def close_segment(self, step: int) -> int:
        """Called on a confirmed drift. Returns the id of the new segment."""
        self.current.end_step = step
        new = Segment(segment_id=self.current.segment_id + 1, start_step=step)
        self.segments.append(new)
        return new.segment_id

    # ------------------------------------------------------------------ write

    def add(self, x: np.ndarray, y: float, step: int) -> None:
        segment = self.current
        segment.n_seen += 1
        x = np.asarray(x, dtype=float)

        if (
            len(segment.exam_labels) < self.exam_quota
            and self._rng.random() < self.exam_fraction
        ):
            segment.exam_features.append(x)
            segment.exam_labels.append(float(y))
            return

        if len(segment.labels) < self.per_segment_quota:
            segment.features.append(x)
            segment.labels.append(float(y))
            segment.steps.append(step)
            return

        # Reservoir: keep a uniform sample without knowing the segment's length.
        j = self._rng.integers(0, segment.n_seen)
        if j < self.per_segment_quota:
            segment.features[j] = x
            segment.labels[j] = float(y)
            segment.steps[j] = step

    # ------------------------------------------------------------------- read

    def sample(
        self, n: int, current_step: int, exclude_current: bool = False
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Draw ``n`` past samples with age-decayed weights.

        Returns empty arrays when the buffer has nothing yet, which the caller
        must handle rather than training on nothing.
        """
        pool_x: list[np.ndarray] = []
        pool_y: list[float] = []
        pool_step: list[int] = []

        for segment in self.segments:
            if exclude_current and segment is self.current:
                continue
            pool_x.extend(segment.features)
            pool_y.extend(segment.labels)
            pool_step.extend(segment.steps)

        if not pool_y:
            return np.empty((0, 0)), np.empty(0), np.empty(0)

        features = np.vstack(pool_x)
        labels = np.asarray(pool_y, dtype=float)
        ages = current_step - np.asarray(pool_step, dtype=float)
        weights = np.maximum(
            self.weight_floor, np.exp(-self.decay_lambda * np.maximum(ages, 0.0))
        )

        if n >= len(labels):
            return features, labels, weights

        # Draw proportionally to weight so recent regimes dominate the sample
        # without the old ones ever dropping out.
        probability = weights / weights.sum()
        picked = self._rng.choice(len(labels), size=n, replace=False, p=probability)
        return features[picked], labels[picked], weights[picked]

    def exam_sets(self, exclude_current: bool = True) -> dict[int, tuple[np.ndarray, np.ndarray]]:
        """Held-out slices per closed segment, for the forgetting measurement."""
        out: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        for segment in self.segments:
            if exclude_current and segment is self.current:
                continue
            if len(segment.exam_labels) < 20:
                continue
            out[segment.segment_id] = (
                np.vstack(segment.exam_features),
                np.asarray(segment.exam_labels, dtype=float),
            )
        return out

    def summary(self) -> list[dict]:
        return [
            {
                "segment": s.segment_id,
                "start_step": s.start_step,
                "end_step": s.end_step,
                "n_seen": s.n_seen,
                "n_replay": len(s),
                "n_exam": len(s.exam_labels),
            }
            for s in self.segments
        ]

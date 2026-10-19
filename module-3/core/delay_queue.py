"""The horizon-``h`` delay queue.

CapyMOA's built-in prequential loop trains on a sample immediately after
predicting it, which is correct only when the label is available at once. Here
the label for session ``t`` is ``ln(P_{t+h} / P_t)`` and does not exist until
session ``t+h``; training early would hand the model the future outright.

This queue is the structural guard. A prediction goes in when it is made and
only comes back out once ``h`` sessions have passed, carrying everything needed
to score and then learn from it.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np
import pandas as pd


@dataclass
class PendingSample:
    """One emitted forecast, waiting for its label to exist."""

    step: int
    timestamp: pd.Timestamp
    features: np.ndarray
    price: float
    volatility: float
    in_eval: bool
    predictions: dict[str, float] = field(default_factory=dict)


class DelayQueue:
    """FIFO of pending samples; pops only what has matured."""

    def __init__(self, horizon: int):
        if horizon < 1:
            raise ValueError("horizon must be >= 1")
        self.horizon = int(horizon)
        self._queue: deque[PendingSample] = deque()

    def __len__(self) -> int:
        return len(self._queue)

    def push(self, sample: PendingSample) -> None:
        self._queue.append(sample)

    def pop_matured(self, current_step: int) -> PendingSample | None:
        """Return the sample emitted ``horizon`` steps ago, if there is one.

        A sample emitted at step ``j`` matures at step ``j + horizon``: that is
        the first moment ``P_{j+h}`` is observable.
        """
        if not self._queue:
            return None
        head = self._queue[0]
        if current_step - head.step < self.horizon:
            return None
        return self._queue.popleft()

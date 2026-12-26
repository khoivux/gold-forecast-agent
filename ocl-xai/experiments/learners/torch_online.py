"""Online neural learners, including recurrent ones.

The Member 3 spec rejects LSTM on a counting argument: 19,300 parameters
against roughly 1,500 usable pretrain samples is 0.2 samples per parameter,
where the same table accepts a 19-parameter linear model at 236. That argument
is sound, but it is an argument — this module exists so it can be a
measurement instead.

Three architectures, deliberately small:

``mlp``
    No memory. Hidden layer of 8 units on 8 features is 81 parameters, the one
    the spec marks as borderline rather than rejected.

``gru`` / ``lstm``
    Memory, carried in a hidden state that persists across the whole stream
    rather than being rebuilt per sample. This is the real difference from a
    windowed model: a window of 20 days forgets day 21, a recurrent state does
    not have a hard edge.

Gradients are truncated: the hidden state is detached every ``tbptt`` steps, so
the model remembers across the stream but back-propagates only over a short
tail. Without truncation the graph would grow to 6,000 steps and the run would
never finish.

Three settings matter more than the architecture:

* **constant learning rate.** A decaying schedule freezes the model mid-stream,
  which looks like evidence that online learning does not work.
* **SGD with momentum rather than Adam.** Adam's per-parameter state is an
  average over the regime it was accumulated in; after a regime change that is
  stale, and the optimiser fights the new data.
* **LayerNorm, not BatchNorm.** Batch size here is 1.
"""

from __future__ import annotations

from collections import deque

import numpy as np
import torch
from torch import nn

from .base import BaseLearner


class _MLP(nn.Module):
    def __init__(self, n_features: int, hidden: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(n_features),
            nn.Linear(n_features, hidden),
            nn.Tanh(),
            nn.Linear(hidden, 1),
        )

    def forward(self, x, state=None):
        return self.net(x).squeeze(-1), None


class _Recurrent(nn.Module):
    """GRU or LSTM over a stream of single steps, with a persistent state."""

    def __init__(self, n_features: int, hidden: int, cell: str):
        super().__init__()
        self.norm = nn.LayerNorm(n_features)
        rnn = nn.GRU if cell == "gru" else nn.LSTM
        self.rnn = rnn(n_features, hidden, num_layers=1, batch_first=True)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x, state=None):
        # x: (batch=1, steps, features)
        out, new_state = self.rnn(self.norm(x), state)
        return self.head(out[:, -1, :]).squeeze(-1), new_state


class OnlineTorchLearner(BaseLearner):
    """Single-sample online training for a small neural network.

    Parameters
    ----------
    architecture:
        ``"mlp"``, ``"gru"`` or ``"lstm"``.
    hidden:
        Hidden width. Keep it small; see the module docstring.
    lr:
        Constant learning rate.
    tbptt:
        Steps between detaching the recurrent state. 1 means the state is
        carried forward but no gradient flows between steps.
    """

    def __init__(self, n_features: int, architecture: str = "gru", hidden: int = 8,
                 lr: float = 1e-3, momentum: float = 0.9, tbptt: int = 1,
                 grad_clip: float = 1.0, seed: int = 42, name: str | None = None):
        super().__init__(name or f"{architecture}{hidden}")
        torch.manual_seed(seed)
        torch.set_num_threads(1)

        self.architecture = architecture
        self.recurrent = architecture in ("gru", "lstm")
        self.model = (
            _Recurrent(n_features, hidden, architecture) if self.recurrent
            else _MLP(n_features, hidden)
        )
        self.optimizer = torch.optim.SGD(
            self.model.parameters(), lr=lr, momentum=momentum
        )
        self.criterion = nn.MSELoss()
        self.grad_clip = float(grad_clip)
        self.tbptt = max(1, int(tbptt))

        self._state = None
        self._steps = 0
        # Truncated BPTT over k > 1 steps replays a sliding window of inputs,
        # so the window and the state that preceded it are both kept.
        self._window: deque = deque(maxlen=self.tbptt)
        self._window_state = None
        self.n_parameters = sum(p.numel() for p in self.model.parameters())

    # --------------------------------------------------------------- helpers

    @staticmethod
    def _detach(state):
        if state is None:
            return None
        if isinstance(state, tuple):
            return tuple(s.detach() for s in state)
        return state.detach()

    def _tensor(self, x: np.ndarray) -> torch.Tensor:
        t = torch.as_tensor(np.asarray(x, dtype=np.float32))
        return t.view(1, 1, -1) if self.recurrent else t.view(1, -1)

    # --------------------------------------------------------------- learner

    @torch.no_grad()
    def predict(self, x: np.ndarray) -> float:
        """Forecast without advancing the persistent state.

        The state is only committed in :meth:`learn`, where samples arrive in
        order and with their labels. Advancing it here as well would feed the
        same session into the recurrence twice.
        """
        self.model.eval()
        value, _ = self.model(self._tensor(x), self._detach(self._state))
        value = float(value.item())
        return value if np.isfinite(value) else 0.0

    def learn(self, x: np.ndarray, y: float) -> None:
        self.model.train()
        target = torch.tensor([float(y)], dtype=torch.float32)

        if not self.recurrent or self.tbptt == 1:
            prediction, new_state = self.model(self._tensor(x), self._detach(self._state))
            self._step_optimizer(self.criterion(prediction, target))
            self._state = self._detach(new_state)
        else:
            # Replay the last k steps as a single sequence from the state that
            # preceded them. Calling backward a second time through a retained
            # graph after an optimiser step is invalid — the parameters have
            # already moved — so the window is re-run rather than reused.
            self._window.append(np.asarray(x, dtype=np.float32))
            if len(self._window) == 1:
                self._window_state = self._detach(self._state)

            sequence = torch.as_tensor(np.stack(self._window)).view(1, len(self._window), -1)
            prediction, new_state = self.model(sequence, self._detach(self._window_state))
            self._step_optimizer(self.criterion(prediction, target))

            self._state = self._detach(new_state)
            if len(self._window) == self.tbptt:
                self._window_state = self._detach(new_state)
                self._window.clear()

        self._steps += 1
        self.samples_touched += 1

    def _step_optimizer(self, loss: torch.Tensor) -> None:
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
        self.optimizer.step()

    def on_drift(self) -> str:
        """Clear the recurrent state and the optimiser's momentum.

        Both are summaries of the regime that just ended: the hidden state is a
        compressed memory of it, and momentum is a direction that was useful in
        it. Carrying either across a confirmed break is carrying a stale prior.
        """
        self._state = None
        self._window.clear()
        self._window_state = None
        self.optimizer = torch.optim.SGD(
            self.model.parameters(),
            lr=self.optimizer.param_groups[0]["lr"],
            momentum=self.optimizer.param_groups[0]["momentum"],
        )
        return "reset_state+momentum"

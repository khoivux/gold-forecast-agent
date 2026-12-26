"""Configuration B2 — offline model with periodic retraining.

This is the configuration online learning has to beat, so it is built to be a
fair opponent rather than a straw man: it keeps a rolling window of the most
recent sessions and refits from scratch on a schedule, using the same Huber
loss the online learners train with.

Its cost profile is the interesting part. Between retrains it touches nothing;
on a retrain session it touches the whole window at once. Metric D2 therefore
needs both the mean and the max update time — the mean alone hides the stall.
"""

from __future__ import annotations

import warnings
from collections import deque

import numpy as np
from sklearn.linear_model import HuberRegressor, Ridge

from .base import BaseLearner


class PeriodicRetrainLearner(BaseLearner):
    """Refit from scratch every ``retrain_every`` sessions on the last ``window``.

    Parameters
    ----------
    window:
        Rolling training window, in sessions (spec: 504, two trading years).
    retrain_every:
        Sessions between refits (spec: 63, one quarter).
    epochs:
        Bookkeeping only. ``HuberRegressor`` runs its own IRLS iterations, so
        this does not change the fit; it enters ``samples_touched`` because the
        spec defines D1 as ``retrains x window x epochs``.
    """

    def __init__(
        self,
        name: str = "B2",
        window: int = 504,
        retrain_every: int = 63,
        epochs: int = 1,
        huber_delta: float = 1.5,
        alpha: float = 1e-4,
        model: str = "huber",
    ):
        super().__init__(name)
        self.window = int(window)
        self.retrain_every = int(retrain_every)
        self.epochs = int(epochs)
        self.huber_delta = float(huber_delta)
        self.alpha = float(alpha)
        # Which batch learner to refit. "huber" is the pre-registered choice;
        # the gradient boosters exist so the periodic-retrain opponent can be
        # given a fair fight rather than a deliberately weak one.
        self.model_kind = str(model)

        self._buffer: deque[tuple[np.ndarray, float]] = deque(maxlen=self.window)
        self._since_retrain = 0
        self._model: HuberRegressor | None = None

        self.n_retrains = 0
        self.last_retrain_step = 0
        self._step = 0

    @property
    def stored_samples(self) -> int:
        return len(self._buffer)

    @property
    def model_age(self) -> int:
        """Sessions since the current model was fitted — input to the ageing plot."""
        return self._step - self.last_retrain_step

    def predict(self, x: np.ndarray) -> float:
        if self._model is None:
            # Uninformative, and the right value differs by task: a probability
            # knows nothing at 0.5, a return forecast knows nothing at 0.
            return 0.5 if self.model_kind == "logistic" else 0.0
        row = np.asarray(x, dtype=float).reshape(1, -1)
        if self.model_kind == "logistic":
            proba = self._model.predict_proba(row)[0]
            value = float(proba[-1]) if len(proba) > 1 else 0.5
            return value if np.isfinite(value) else 0.5
        value = float(self._model.predict(row)[0])
        return value if np.isfinite(value) else 0.0

    def learn(self, x: np.ndarray, y: float) -> None:
        self._buffer.append((np.asarray(x, dtype=float), float(y)))
        self._since_retrain += 1
        self._step += 1

        if self._since_retrain < self.retrain_every:
            return
        # Enough history for a stable fit? HuberRegressor needs more rows than
        # columns; wait rather than fit something degenerate.
        if len(self._buffer) < max(2 * len(x), 50):
            return

        self._refit()
        self._since_retrain = 0
        self.last_retrain_step = self._step

    def get_state(self):
        """Current fitted linear model as ``(coef, intercept)``, for the regime matrix.

        Only defined for the linear batch learners (Huber, Ridge). Tree
        ensembles have no single weight vector, and the regime matrix scores
        snapshots as ``x @ coef + intercept``, so they return None.
        """
        coef = getattr(self._model, "coef_", None)
        if coef is None:
            return None
        intercept = getattr(self._model, "intercept_", 0.0)
        intercept = (float(np.ravel(intercept)[0]) if np.ndim(intercept)
                     else float(intercept))
        return (np.ravel(np.asarray(coef, dtype=float)).copy(), intercept)

    def on_drift(self) -> str:
        """Refit now instead of waiting for the next scheduled quarter."""
        if len(self._buffer) < 50:
            return "none"
        self._refit()
        self._since_retrain = 0
        self.last_retrain_step = self._step
        return "forced_retrain"

    def _build(self):
        if self.model_kind == "lightgbm":
            import lightgbm as lgb
            return lgb.LGBMRegressor(
                n_estimators=200, learning_rate=0.05, num_leaves=15,
                min_child_samples=40, subsample=0.8, subsample_freq=1,
                colsample_bytree=0.8, reg_lambda=1.0, verbose=-1, n_jobs=1,
            )
        if self.model_kind == "xgboost":
            import xgboost as xgb
            return xgb.XGBRegressor(
                n_estimators=200, learning_rate=0.05, max_depth=3,
                min_child_weight=10, subsample=0.8, colsample_bytree=0.8,
                reg_lambda=1.0, verbosity=0, n_jobs=1,
            )
        if self.model_kind == "ridge":
            return Ridge(alpha=1.0)
        if self.model_kind == "logistic":
            # B2 for the direction task. A Huber fit on a 0/1 label is a linear
            # probability model whose output leaves [0, 1], so the periodic
            # opponent gets a logistic fit instead - the same courtesy the
            # gradient boosters got.
            from sklearn.linear_model import LogisticRegression
            return LogisticRegression(C=1.0, max_iter=2000)
        return HuberRegressor(epsilon=self.huber_delta, alpha=self.alpha, max_iter=2000)

    def _refit(self) -> None:
        features = np.vstack([row for row, _ in self._buffer])
        targets = np.array([label for _, label in self._buffer], dtype=float)

        model = self._build()
        try:
            with warnings.catch_warnings():
                # Not converging inside the budget is acceptable: the partial
                # fit is still usable and the previous model is the fallback.
                warnings.simplefilter("ignore")
                model.fit(features, targets)
        except (ValueError, FloatingPointError):
            # A degenerate window (all-constant column, non-convergence) leaves
            # the previous model in place rather than crashing the whole run.
            return

        self._model = model
        self.n_retrains += 1
        self.samples_touched += len(self._buffer) * self.epochs

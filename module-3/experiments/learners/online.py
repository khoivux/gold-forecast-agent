"""Online learners, backed by CapyMOA.

Two wrappers:

:class:`CapyMOALearner`
    Plain pass-through for the tree models (FIMT-DD, ARF-Reg).

:class:`PolyakLinearLearner`
    The linear models, plus the weight averaging the spec asks for. CapyMOA's
    ``PassiveAggressiveRegressor`` and ``SGDRegressor`` are thin wrappers over
    scikit-learn and expose the fitted estimator as ``.sklearner``, so the
    averaged weights can be maintained alongside the live ones and used for
    prediction:

        w_bar <- 0.95 * w_bar + 0.05 * w        predict with w_bar

    Averaging matters here because mini-batch size is 1 and the target is
    mostly noise: the live weight vector rattles, the averaged one does not.

One SGD trap is closed in :func:`make_learner`. scikit-learn defaults to
``learning_rate="invscaling"``, which decays the step size as the sample count
grows. After a few thousand sessions the step is effectively zero, the model
freezes, and the run looks like evidence that online learning does not help.
Constant steps are mandatory for a continual setting.
"""

from __future__ import annotations

import numpy as np
from capymoa.core import RegressionInstance
from capymoa.regressor import (
    AdaptiveRandomForestRegressor,
    FIMTDD,
    PassiveAggressiveRegressor,
    SGDRegressor,
)
from capymoa.stream import NumpyStream

from .base import BaseLearner

import sklearn

_SKLEARN_VERSION = tuple(int(p) for p in sklearn.__version__.split(".")[:2])


def build_schema(feature_names: list[str]):
    """A CapyMOA regression schema for the given feature columns."""
    n = len(feature_names)
    probe_x = np.zeros((2, n), dtype=float)
    probe_y = np.zeros(2, dtype=float)
    stream = NumpyStream(
        probe_x, probe_y, target_type="numeric", feature_names=list(feature_names)
    )
    return stream.get_schema()


class CapyMOALearner(BaseLearner):
    """Wraps any CapyMOA regressor behind :class:`BaseLearner`."""

    def __init__(self, name: str, model, schema):
        super().__init__(name)
        self.model = model
        self.schema = schema

    def _instance(self, x: np.ndarray, y: float = 0.0) -> RegressionInstance:
        return RegressionInstance.from_array(self.schema, np.asarray(x, dtype=float), float(y))

    def predict(self, x: np.ndarray) -> float:
        # CapyMOA returns None before the model has seen anything.
        value = self.model.predict(self._instance(x))
        if value is None or not np.isfinite(value):
            return 0.0
        return float(value)

    def learn(self, x: np.ndarray, y: float) -> None:
        self.model.train(self._instance(x, y))
        self.samples_touched += 1


class PolyakLinearLearner(CapyMOALearner):
    """Linear CapyMOA learner that predicts with Polyak-averaged weights."""

    def __init__(self, name: str, model, schema, decay: float = 0.95):
        super().__init__(name, model, schema)
        self.decay = float(decay)
        self._coef_bar: np.ndarray | None = None
        self._intercept_bar: float = 0.0

    def _live_weights(self) -> tuple[np.ndarray, float] | None:
        inner = getattr(self.model, "sklearner", None)
        coef = getattr(inner, "coef_", None)
        if coef is None:
            return None
        intercept = getattr(inner, "intercept_", 0.0)
        intercept = float(np.ravel(intercept)[0]) if np.ndim(intercept) else float(intercept)
        return np.ravel(np.asarray(coef, dtype=float)).copy(), intercept

    def predict(self, x: np.ndarray) -> float:
        if self._coef_bar is None:
            return 0.0
        value = float(np.dot(self._coef_bar, np.asarray(x, dtype=float)) + self._intercept_bar)
        return value if np.isfinite(value) else 0.0

    def get_state(self):
        """Current averaged weights, as a plain pair of arrays.

        A full deep copy is not possible here: the CapyMOA object wraps Java
        state through JPype. The averaged coefficients are what the learner
        actually predicts with, so they are the complete description of what it
        knows at this instant.
        """
        if self._coef_bar is None:
            return None
        return (self._coef_bar.copy(), float(self._intercept_bar))

    def on_drift(self) -> str:
        """Collapse the averaged weights onto the live ones.

        Polyak averaging is what keeps predictions steady on a noisy target,
        but it is also inertia: after a regime change the averaged vector is a
        memory of the old regime and drags for roughly 1/(1-decay) = 20
        sessions. Dropping it lets the learner turn immediately, and the
        average rebuilds on its own within a few dozen samples.
        """
        weights = self._live_weights()
        if weights is None:
            return "none"
        self._coef_bar, self._intercept_bar = weights
        return "reset_polyak_average"

    def learn(self, x: np.ndarray, y: float) -> None:
        super().learn(x, y)
        weights = self._live_weights()
        if weights is None:
            return
        coef, intercept = weights
        if self._coef_bar is None:
            self._coef_bar, self._intercept_bar = coef, intercept
            return
        self._coef_bar = self.decay * self._coef_bar + (1.0 - self.decay) * coef
        self._intercept_bar = self.decay * self._intercept_bar + (1.0 - self.decay) * intercept


def seed_linear_weights(
    learner: PolyakLinearLearner, coef: np.ndarray, intercept: float
) -> bool:
    """Initialise an online linear learner from a batch fit — configuration M2.

    This is the parameter-level link between offline and online: the online
    learner starts from what the pretrain window already established instead of
    from zero. Only the same hypothesis class admits it, which is why M2 uses a
    linear model.

    scikit-learn refuses to expose ``coef_`` before the first fit, so a single
    throwaway ``partial_fit`` allocates the arrays and the real weights are
    written over the top.
    """
    inner = getattr(learner.model, "sklearner", None)
    if inner is None:
        return False

    coef = np.ravel(np.asarray(coef, dtype=float))
    if not hasattr(inner, "coef_"):
        inner.partial_fit(np.zeros((1, coef.size)), np.zeros(1))

    inner.coef_ = coef.copy()
    inner.intercept_ = np.array([float(intercept)], dtype=float)
    learner._coef_bar = coef.copy()
    learner._intercept_bar = float(intercept)
    return True


class RLSLearner(BaseLearner):
    """Recursive least squares — an exact online form of ordinary least squares.

    Round 21 showed that on 5-minute realized volatility the first-order SGD
    recipe lost about 6% to HAR fitted by OLS, and that an RLS learner fed the
    same features matched HAR to 0.00%. RLS keeps a ``k x k`` inverse-Gram
    matrix and the weight vector and nothing else: no stored samples, constant
    cost per update, so it is still online learning in the sense this project
    uses. ``forgetting = 1`` is expanding-window OLS; below 1 it discounts old
    samples geometrically, with effective memory ``1 / (1 - forgetting)``.
    """

    def __init__(self, name: str, n_features: int, forgetting: float = 1.0,
                 ridge: float = 1e-6):
        super().__init__(name)
        self.forgetting = float(forgetting)
        self.w = np.zeros(n_features + 1)
        self.p = np.eye(n_features + 1) / float(ridge)

    def seed_batch(self, features: np.ndarray, labels: np.ndarray, ridge: float = 1e-6) -> None:
        """Start from the OLS solution on a batch, with its exact inverse Gram matrix."""
        a = np.column_stack([np.ones(len(labels)), np.asarray(features, dtype=float)])
        gram = a.T @ a + ridge * np.eye(a.shape[1])
        self.p = np.linalg.inv(gram)
        self.w = self.p @ (a.T @ np.asarray(labels, dtype=float))

    def predict(self, x: np.ndarray) -> float:
        value = float(self.w[0] + np.dot(self.w[1:], np.asarray(x, dtype=float)))
        return value if np.isfinite(value) else 0.0

    def learn(self, x: np.ndarray, y: float) -> None:
        z = np.r_[1.0, np.asarray(x, dtype=float)]
        pz = self.p @ z
        gain = pz / (self.forgetting + z @ pz)
        self.w = self.w + gain * (float(y) - z @ self.w)
        self.p = (self.p - np.outer(gain, pz)) / self.forgetting
        self.samples_touched += 1

    def get_state(self):
        return (self.w[1:].copy(), float(self.w[0]))


def make_learner(kind: str, schema, config: dict, name: str | None = None) -> BaseLearner:
    """Build one online learner from the ``learner`` block of the config."""
    learner_cfg = config["learner"]
    params = dict(learner_cfg.get("params", {}).get(kind, {}) or {})
    polyak = float(learner_cfg.get("polyak", 0.95))
    huber_delta = float(learner_cfg.get("huber_delta", 1.5))
    name = name or kind

    if kind == "passive_aggressive":
        # epsilon is the width of the insensitive band: inside it the learner
        # stays silent. CapyMOA does not surface it, so it is set on the wrapped
        # estimator. On a target that is mostly noise this knob matters more
        # than the step size.
        epsilon = params.pop("epsilon", None)
        model = PassiveAggressiveRegressor(
            schema=schema,
            loss="epsilon_insensitive",
            **params,
        )
        if epsilon is not None and hasattr(model, "sklearner"):
            model.sklearner.epsilon = float(epsilon)
        # CapyMOA builds an SGDRegressor with the step cap in eta0, which is where
        # scikit-learn >= 1.8 reads it for the PA learning rates. Older versions'
        # SGDRegressor.partial_fit hard-codes C = 1.0 instead - a cap 1000x the
        # configured 0.001, under which M2 diverges (found 2026-11-03 after
        # scikit-learn was downgraded to 1.5.2). There, the same PA-I learner is
        # scikit-learn's own PassiveAggressiveRegressor with C = the cap.
        if hasattr(model, "sklearner") and _SKLEARN_VERSION < (1, 8):
            from sklearn.linear_model import PassiveAggressiveRegressor as _SKPassiveAggressive
            old = model.sklearner
            model.sklearner = _SKPassiveAggressive(
                C=float(old.eta0), epsilon=float(old.epsilon), loss="epsilon_insensitive",
                fit_intercept=old.fit_intercept, shuffle=False, average=old.average,
                random_state=old.random_state)
        return PolyakLinearLearner(name, model, schema, polyak)

    if kind == "sgd":
        # Huber is the project-wide training loss, but it deliberately
        # down-weights extreme observations - which is the wrong trade when the
        # target itself is right-skewed and the peaks are what matter. Made
        # configurable so that can be tested rather than assumed.
        model = SGDRegressor(
            schema=schema,
            loss=params.pop("loss", "huber"),
            epsilon=params.pop("epsilon", huber_delta),
            # Constant step: "invscaling" would freeze the model mid-stream.
            learning_rate=params.pop("learning_rate", "constant"),
            eta0=params.pop("eta0", 1e-3),
            **params,
        )
        return PolyakLinearLearner(name, model, schema, polyak)

    if kind == "fimtdd":
        model = FIMTDD(schema=schema, **params)
        return CapyMOALearner(name, model, schema)

    if kind == "arf_reg":
        # The Hoeffding bound behind a split assumes independent samples. Our
        # features use overlapping lag windows, so consecutive days share most
        # of their information and the tree thinks it has more evidence than it
        # does. Tightening the split confidence and lengthening the grace period
        # is the counterweight. MOA takes these as an option string on the base
        # tree, not as keyword arguments on the ensemble.
        grace = int(params.pop("grace_period", 400))
        confidence = float(params.pop("split_confidence", 0.001))
        model = AdaptiveRandomForestRegressor(
            schema=schema,
            ensemble_size=int(params.pop("ensemble_size", 10)),
            tree_learner=f"(ARFFIMTDD -g {grace} -c {confidence})",
            **params,
        )
        return CapyMOALearner(name, model, schema)

    raise ValueError(f"unknown learner kind {kind!r}")

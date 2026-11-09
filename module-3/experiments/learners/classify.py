"""Online classifiers for the direction task.

The project's return task regresses on ``y`` and reads the sign off the result.
That is not a direction forecast. Writing ``y = sign(y) * |y|`` makes the
problem visible: ``|y|`` has a standard deviation of 0.024 and is almost
entirely noise, so a regression minimising MAE spends essentially all of its
capacity on the magnitude factor while the thing actually wanted is one bit. A
classifier trained on ``1{y > 0}`` with a log loss never sees the magnitude
noise at all.

Splitting also fixes the baseline, which matters more than it sounds. "Predict
zero" is not the null hypothesis for a direction forecast — "always call the
majority class" is, and gold rose in 55.2% of five-session windows since 2009.
Here that null is a *learner* (:class:`CausalBaseRate`) rather than a column of
corrections bolted onto a regression table, and crucially it is estimated from
the past only. The 55.2% figure is a full-sample quantity and using it as the
reference would be look-ahead.

Everything in this file returns a **probability**, not a label. A hard 0/1 call
throws away exactly the information a trading or sizing decision needs, and it
cannot be scored by a proper scoring rule.
"""

from __future__ import annotations

import numpy as np
from capymoa.classifier import (
    AdaptiveRandomForestClassifier,
    HoeffdingAdaptiveTree,
    PassiveAggressiveClassifier,
    SGDClassifier,
)
from capymoa.core import LabeledInstance
from capymoa.stream import NumpyStream

from .base import BaseLearner


def build_class_schema(feature_names: list[str]):
    """A CapyMOA schema with a categorical 0/1 target."""
    n = len(feature_names)
    probe_x = np.zeros((4, n), dtype=float)
    probe_y = np.array([0, 1, 0, 1])
    stream = NumpyStream(
        probe_x, probe_y, target_type="categorical",
        feature_names=list(feature_names),
    )
    return stream.get_schema()


class CausalBaseRate(BaseLearner):
    """B1 for direction: the share of up-moves seen so far.

    The honest null. It has no features and cannot time anything; it only knows
    that gold has risen more often than it has fallen, and it learns that rate
    as it goes instead of being told the answer from the full sample.

    ``alpha`` fades the estimate. At 1.0 this is the running mean, which is the
    stricter null because it converges and stops moving; below 1.0 it tracks a
    drifting base rate, which is a *better* forecaster and therefore a harder
    opponent. The default is the running mean so the baseline cannot be accused
    of being tuned.
    """

    def __init__(self, alpha: float = 1.0, prior: float = 0.5,
                 name: str = "B1"):
        super().__init__(name)
        self.alpha = float(alpha)
        self.prior = float(prior)
        self._sum = 0.0
        self._n = 0.0

    def predict(self, x: np.ndarray) -> float:
        if self._n <= 0:
            return self.prior
        return float(np.clip(self._sum / self._n, 1e-6, 1 - 1e-6))

    def learn(self, x: np.ndarray, y: float) -> None:
        self._sum = float(y) + self.alpha * self._sum
        self._n = 1.0 + self.alpha * self._n
        self.samples_touched += 1


class CapyMOAClassifier(BaseLearner):
    """Wraps a CapyMOA classifier so ``predict`` returns ``P(up)``.

    CapyMOA hands back a probability vector over the classes in the schema's
    order. Picking the right column by position is wrong whenever a model has
    not yet seen both classes, so the index is resolved once from the wrapped
    estimator's ``classes_`` where available and falls back to the last column.
    """

    def __init__(self, name: str, model, schema):
        super().__init__(name)
        self.model = model
        self.schema = schema

    def _instance(self, x: np.ndarray, y: int = 0) -> LabeledInstance:
        return LabeledInstance.from_array(
            self.schema, np.asarray(x, dtype=float), int(y)
        )

    def _up_index(self) -> int:
        classes = getattr(getattr(self.model, "sklearner", None), "classes_", None)
        if classes is not None:
            hits = np.flatnonzero(np.asarray(classes) == 1)
            if hits.size:
                return int(hits[0])
        return -1

    def predict(self, x: np.ndarray) -> float:
        try:
            proba = self.model.predict_proba(self._instance(x))
        except (ValueError, IndexError, AttributeError):
            return 0.5
        proba = np.ravel(np.asarray(proba, dtype=float))
        if proba.size == 0 or not np.all(np.isfinite(proba)):
            return 0.5
        if proba.size == 1:          # only one class seen so far
            return 0.5
        total = proba.sum()
        if total <= 0:
            return 0.5
        return float(np.clip(proba[self._up_index()] / total, 1e-6, 1 - 1e-6))

    def learn(self, x: np.ndarray, y: float) -> None:
        self.model.train(self._instance(x, int(round(float(y)))))
        self.samples_touched += 1


class PolyakLogisticLearner(CapyMOAClassifier):
    """Linear classifier predicting from Polyak-averaged weights, in logit space.

    The same argument as the regression case: batch size is 1 and the target is
    mostly noise, so the live weight vector rattles. Averaging the **logits**
    rather than the probabilities is the right choice — the logit is the natural
    parameter, and averaging probabilities would pull every forecast toward 0.5
    by Jensen's inequality, manufacturing false calibration.
    """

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
            return 0.5
        z = float(np.dot(self._coef_bar, np.asarray(x, dtype=float))
                  + self._intercept_bar)
        if not np.isfinite(z):
            return 0.5
        # Clip the logit, not the probability: this keeps the log loss finite
        # without silently flattening a confident forecast.
        z = float(np.clip(z, -20.0, 20.0))
        return float(1.0 / (1.0 + np.exp(-z)))

    def get_state(self):
        if self._coef_bar is None:
            return None
        return (self._coef_bar.copy(), float(self._intercept_bar))

    def on_drift(self) -> str:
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
        self._intercept_bar = (self.decay * self._intercept_bar
                               + (1.0 - self.decay) * intercept)


def seed_logistic_weights(
    learner: PolyakLogisticLearner, coef: np.ndarray, intercept: float
) -> bool:
    """Initialise an online classifier from a batch logistic fit — M2.

    Same parameter-level offline/online link as the regression case, and the
    same scikit-learn quirk: ``coef_`` does not exist before the first fit, so a
    throwaway ``partial_fit`` allocates the arrays. It must be shown both
    classes, or the estimator records a single class and every later
    ``predict_proba`` returns a degenerate vector.
    """
    inner = getattr(learner.model, "sklearner", None)
    if inner is None:
        return False

    coef = np.ravel(np.asarray(coef, dtype=float))
    if not hasattr(inner, "coef_"):
        inner.partial_fit(
            np.zeros((2, coef.size)), np.array([0, 1]), classes=np.array([0, 1])
        )

    inner.coef_ = coef.reshape(1, -1).copy()
    inner.intercept_ = np.array([float(intercept)], dtype=float)
    learner._coef_bar = coef.copy()
    learner._intercept_bar = float(intercept)
    return True


def logistic_batch_fit(features: np.ndarray, labels: np.ndarray,
                       weights: np.ndarray) -> tuple[np.ndarray, float]:
    """Batch logistic fit used to build a continual-learning candidate.

    Returns zeros when the window happens to be single-class, which does occur
    in a quiet stretch and must not raise.
    """
    from sklearn.linear_model import LogisticRegression

    labels = np.asarray(labels, dtype=float).round().astype(int)
    if len(np.unique(labels)) < 2:
        return np.zeros(features.shape[1]), 0.0

    model = LogisticRegression(C=1.0, max_iter=2000)
    model.fit(features, labels, sample_weight=weights)
    return np.ravel(model.coef_), float(np.ravel(model.intercept_)[0])


def make_classifier(kind: str, schema, config: dict,
                    name: str | None = None) -> BaseLearner:
    """Build one online classifier from the ``learner`` block of the config."""
    learner_cfg = config["learner"]
    params = dict(learner_cfg.get("params", {}).get(kind, {}) or {})
    polyak = float(learner_cfg.get("polyak", 0.95))
    name = name or kind

    if kind == "logistic":
        model = SGDClassifier(
            schema=schema,
            loss=params.pop("loss", "log_loss"),
            # Constant step for the same reason as the regressor: "invscaling"
            # freezes the model a few thousand sessions in and the run then
            # looks like evidence that online learning does not work.
            learning_rate=params.pop("learning_rate", "constant"),
            eta0=params.pop("eta0", 1e-3),
            **params,
        )
        return PolyakLogisticLearner(name, model, schema, polyak)

    if kind == "pa_classifier":
        model = PassiveAggressiveClassifier(schema=schema, **params)
        return PolyakLogisticLearner(name, model, schema, polyak)

    if kind == "arf_class":
        grace = int(params.pop("grace_period", 400))
        confidence = float(params.pop("split_confidence", 0.001))
        model = AdaptiveRandomForestClassifier(
            schema=schema,
            ensemble_size=int(params.pop("ensemble_size", 10)),
            **params,
        )
        del grace, confidence      # ARF classifier takes these on its base tree
        return CapyMOAClassifier(name, model, schema)

    if kind == "hat":
        model = HoeffdingAdaptiveTree(schema=schema, **params)
        return CapyMOAClassifier(name, model, schema)

    raise ValueError(f"unknown classifier kind {kind!r}")


class LogitCalibrator(BaseLearner):
    """Online Platt scaling — fixes a probability that is informative but wrong.

    The Murphy decomposition of this project's own direction run is the reason
    this class exists. B2 had the **most** information of any configuration
    (resolution 0.00168, three times the online learners') and the **worst**
    calibration (reliability 0.00937), so its Brier score came out worse than
    the base rate. The information was real; the statement of it was not.
    Reliability is an upper bound on what calibration can recover, and 0.00937
    against a baseline Brier of 0.2476 is a Brier skill score of +3.8% sitting
    unclaimed.

    Platt scaling (Platt 1999; Niculescu-Mizil & Caruana 2005) is the standard
    remedy: refit two parameters on the raw logit,

        p_cal = sigmoid( a + b * z ),      z = logit(p_raw)

    Fitted here by online gradient descent on the log loss, so it is causal by
    construction — ``(a, b)`` at step ``t`` has seen only outcomes before ``t``.
    It cannot create information: ``b`` shrinking to 0 collapses the forecast to
    a constant ``sigmoid(a)``, which is the base rate, and that is the correct
    behaviour for a learner that turns out to know nothing.

    Note it leaves AUC untouched, because the map is monotone in ``z``. That is
    the point — discrimination was never the problem.
    """

    def __init__(self, inner: BaseLearner, lr: float = 0.01, warmup: int = 250,
                 name: str | None = None):
        super().__init__(name or f"cal({inner.name})")
        self.inner = inner
        self.lr = float(lr)
        self.warmup = int(warmup)
        self.a = 0.0
        self.b = 1.0
        self._seen = 0

    @staticmethod
    def _logit(p: float) -> float:
        p = float(np.clip(p, 1e-6, 1 - 1e-6))
        return float(np.log(p / (1.0 - p)))

    def predict(self, x: np.ndarray) -> float:
        raw = self.inner.predict(x)
        if self._seen < self.warmup:
            return raw
        z = float(np.clip(self.a + self.b * self._logit(raw), -20.0, 20.0))
        return float(1.0 / (1.0 + np.exp(-z)))

    def learn(self, x: np.ndarray, y: float) -> None:
        # Score the raw forecast made before this sample was learned from, then
        # take one gradient step on the log loss of the calibrated probability.
        z = self._logit(self.inner.predict(x))
        q = 1.0 / (1.0 + np.exp(-float(np.clip(self.a + self.b * z, -20.0, 20.0))))
        residual = q - float(y)
        self.a -= self.lr * residual
        self.b -= self.lr * residual * z
        # A negative slope would mean inverting the forecast, which is almost
        # always a short-window artefact rather than genuine anti-skill.
        self.b = float(np.clip(self.b, 0.0, 5.0))
        self._seen += 1

        self.inner.learn(x, y)
        self.samples_touched = self.inner.samples_touched

    @property
    def stored_samples(self) -> int:
        return self.inner.stored_samples

    def get_state(self):
        getter = getattr(self.inner, "get_state", None)
        if getter is None:
            return None
        state = getter()
        if state is None:
            return None
        coef, intercept = state
        return (self.b * coef, self.b * intercept + self.a)

    def on_drift(self) -> str:
        """Reset the map along with the model: the old (a, b) no longer holds."""
        self.a, self.b, self._seen = 0.0, 1.0, 0
        return f"reset_platt+{self.inner.on_drift()}"

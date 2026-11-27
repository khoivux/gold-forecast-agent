"""Batch pretraining for configuration M2.

M2 is not "M1a with a head start". M1a walks 2003-2008 one sample at a time with
the online update; M2 fits a proper batch model on the same window and hands its
weights to the online learner. Comparing the two answers the question that
actually matters — *is batch pretraining worth more than simply not measuring
the first six years* — rather than the obvious one, which M1b already covers.

The feature matrix is produced by the same stateful builder the live loop uses,
walked over the pretrain window only. Nothing past ``pretrain_end`` is touched.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import HuberRegressor

from core.normalizer import RunningStandardizer
from features.online_features import OnlineFeatureBuilder


def build_pretrain_matrix(
    frame: pd.DataFrame,
    feature_names: list[str],
    pretrain_end: pd.Timestamp,
    horizon: int,
    vol_window: int = 20,
    clip_sigma: float = 3.0,
    builder=None,
    scale_target: bool = True,
    target_fn=None,
) -> tuple[np.ndarray, np.ndarray]:
    """Walk the pretrain window and collect (standardised X, scaled y) pairs.

    ``target_fn`` must be the *same* label function the live run will use. Seeding
    an online learner with weights fitted against a different target is worse
    than not seeding it at all.
    """
    window = frame.loc[frame.index <= pretrain_end]
    prices = window["gold_price"].to_numpy(dtype=float)

    builder = builder or OnlineFeatureBuilder(feature_names, vol_window=vol_window)
    n_features = len(builder.names)
    standardizer = RunningStandardizer(n_features, clip_sigma=clip_sigma)

    rows: list[np.ndarray] = []
    labels: list[float] = []
    pending: list[tuple[int, np.ndarray, float]] = []

    for step, (_, row) in enumerate(window.iterrows()):
        builder.update(row)

        # retire the sample whose label just became observable
        while pending and step - pending[0][0] >= horizon:
            emit_step, features, sigma = pending.pop(0)
            y_raw = (
                float(target_fn(window, emit_step, step)) if target_fn is not None
                else float(np.log(prices[step] / prices[emit_step]))
            )
            rows.append(features)
            labels.append(y_raw / sigma if scale_target else y_raw)

        if not builder.ready():
            continue

        x_raw = builder.build()
        x = standardizer.transform(x_raw)
        standardizer.update(x_raw)
        sigma = builder.target_volatility
        pending.append((step, x, sigma if sigma > 1e-12 else 1.0))

    if not rows:
        raise ValueError("pretrain window produced no usable samples")
    return np.vstack(rows), np.asarray(labels, dtype=float)


def fit_batch_linear(
    features: np.ndarray, labels: np.ndarray, huber_delta: float = 1.5, alpha: float = 1e-4
) -> tuple[np.ndarray, float]:
    """Huber fit on the pretrain window — same loss the online learners use."""
    model = HuberRegressor(epsilon=huber_delta, alpha=alpha, max_iter=500)
    model.fit(features, labels)
    return np.ravel(model.coef_).copy(), float(model.intercept_)

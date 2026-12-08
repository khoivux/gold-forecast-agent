"""Chạy P1 / P2 / P3 của một model **chung một lượt** theo thời gian (protocol mục 3.4).

Mỗi phiên t của đoạn online, theo đúng thứ tự:

1. nhãn của phiên t − 1 vừa biết → P2 và P3 học nó (trễ nhãn h = 1; phiên đề thi D5 thì không ai học);
2. cả ba pipeline dự báo phiên t (test-then-train: dự báo trước, học sau).

Ba pipeline xuất phát từ **cùng một ảnh chụp** sau pretrain. P1 không bao giờ gọi ``train``.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from final.experiment.continual import ContinualConfig, ContinualLearner, DetectorConfig, DriftDetectors
from final.experiment.data import Prepared
from final.experiment.models import Model, build_model

PIPELINES = ("p1", "p2", "p3")


@dataclass
class RunResult:
    """Kết quả một lượt chạy (một model × một thiết kế × một seed)."""

    predictions: pd.DataFrame                 # theo phiên test: y, p1, p2, p3, exam
    drift_events: pd.DataFrame                # các lần P3 xác nhận drift (cả đoạn online, kể cả trước test)
    cost: dict                                # số lời gọi train và thời gian học của từng pipeline
    models: dict[str, Model] = field(default_factory=dict)            # start (sau pretrain P2/P3), p1, p2, p3 cuối
    weights: dict[str, pd.DataFrame] = field(default_factory=dict)    # tuyến tính: trọng số dự báo từng phiên
    live: dict = field(default_factory=dict)    # trạng thái cuối để học tiếp (forecast.py): p1, p2, p3, forecasts, learned


def pretrain(name: str, params: dict, prepared: Prepared, idx: np.ndarray, seed: int) -> Model:
    """Dựng model mới và cho học tuần tự các phiên ``idx`` (pretrain)."""
    model = build_model(name, params, prepared.n_features, seed)
    model.fit(prepared.X[idx], prepared.y_scaled[idx])
    return model


def run(prepared: Prepared, name: str, params: dict, continual: ContinualConfig, detectors: DetectorConfig,
        seed: int) -> RunResult:
    """Một lượt chạy prequential của ba pipeline cho model ``name``."""
    base = pretrain(name, params, prepared, prepared.pretrain_idx, seed)
    same_start = np.array_equal(prepared.offline_idx, prepared.pretrain_idx)
    p1 = base.clone() if same_start else pretrain(name, params, prepared, prepared.offline_idx, seed)
    p2 = base.clone()
    drift = DriftDetectors(detectors, prepared.error_scale)
    p3 = ContinualLearner(base.clone(), continual, drift, np.random.default_rng(seed))
    p3.remember_pretrain(prepared.X[prepared.pretrain_idx], prepared.y_scaled[prepared.pretrain_idx],
                         prepared.pretrain_idx)

    X, y, ys, sigma = prepared.X, prepared.y, prepared.y_scaled, prepared.sigma
    forecasts = {p: {} for p in PIPELINES}
    linear = hasattr(base, "prediction_weights")
    weights: dict[str, list[np.ndarray]] = {"p2": [], "p3": []}
    seconds = {"p2": 0.0, "p3": 0.0}
    learned = 0

    def learn(t: int) -> None:
        """P2 và P3 học phiên ``t`` (nhãn vừa biết)."""
        nonlocal learned
        start = time.perf_counter()
        p2.train(X[t], ys[t])
        p2.end_session()
        seconds["p2"] += time.perf_counter() - start
        start = time.perf_counter()
        p3.learn(X[t], ys[t], y[t], forecasts["p3"][t], t)
        seconds["p3"] += time.perf_counter() - start
        learned += 1

    pending = None
    for t in prepared.online_idx:
        if pending is not None:
            learn(pending)
        for key, model in (("p1", p1), ("p2", p2), ("p3", p3)):
            forecasts[key][t] = model.predict(X[t]) * sigma[t]
        if linear:
            for key, model in (("p2", p2), ("p3", p3.model)):
                coef, intercept = model.prediction_weights()
                weights[key].append(np.append(coef, intercept))
        pending = None if prepared.exam[t] else t
    if pending is not None:
        learn(pending)

    test = prepared.test_idx
    predictions = pd.DataFrame(
        {"y": y[test], **{p: [forecasts[p][t] for t in test] for p in PIPELINES},
         "exam": prepared.exam[test]},
        index=pd.Index(prepared.dates[test], name="timestamp"),
    )
    events = pd.DataFrame(
        {"timestamp": [prepared.dates[e.step] for e in p3.events],
         "kinds": ["+".join(e.kinds) for e in p3.events],
         "scored": [prepared.dates[e.step] >= prepared.design.test_start for e in p3.events]},
    )
    cost = {"sessions_learned": learned, "train_calls_p2": learned, "train_calls_p3": p3.n_train_calls,
            "seconds_p2": round(seconds["p2"], 3), "seconds_p3": round(seconds["p3"], 3)}
    columns = [*prepared.feature_names, "intercept"]
    trajectories = {key: pd.DataFrame(rows, columns=columns,
                                      index=pd.Index(prepared.dates[prepared.online_idx], name="timestamp"))
                    for key, rows in weights.items() if rows}
    return RunResult(predictions, events, cost,
                     models={"start": base, "p1": p1, "p2": p2, "p3": p3.model}, weights=trajectories,
                     live={"p1": p1, "p2": p2, "p3": p3, "forecasts": forecasts, "learned": learned})

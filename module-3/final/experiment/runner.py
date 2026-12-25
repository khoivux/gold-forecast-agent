"""Chạy P1 / P2 / P3 / P3-NR của một model **chung một lượt** theo thời gian.

Mỗi phiên t của đoạn online, theo đúng thứ tự:

1. nhãn của phiên t − 1 vừa biết → các pipeline có học (P2, P3, P3-NR) học nó (trễ nhãn h = 1; phiên đề thi D5
   thì không ai học);
2. mọi pipeline dự báo phiên t (test-then-train: dự báo trước, học sau).

Các pipeline xuất phát từ **cùng một ảnh chụp** sau pretrain. P1 không bao giờ gọi ``train``. P3-NR (``p3_k0``) là
P3 với k = 0: giữ phát hiện và phản ứng khi drift, bỏ ôn mẫu cũ. Nó có model, bộ phát hiện và bộ sinh số ngẫu nhiên
riêng, nên chạy chung lượt không làm đổi P3.

``Pipelines`` là nơi **duy nhất** có vòng prequential. ``run`` dùng nó cho thí nghiệm, ``cost.py`` bọc thêm phần
bấm giờ, ``forecast.py`` dùng nó để học tiếp từng ngày từ trạng thái đã lưu.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field, replace

import numpy as np
import pandas as pd

from final.experiment.config import SEED, load_detectors, load_experiment, load_tuned
from final.experiment.continual import ContinualConfig, ContinualLearner, DetectorConfig, DriftDetectors
from final.experiment.data import Dataset, Design, Prepared, prepare
from final.experiment.models import Model, build_model, model_params

PIPELINES = ("p1", "p2", "p3", "p3_k0")
CONTINUAL = ("p3", "p3_k0")                 # pipeline có lớp continual (bộ nhớ, bộ phát hiện drift)


def pretrain(name: str, params: dict, prepared: Prepared, idx: np.ndarray, seed: int) -> Model:
    """Dựng model mới và cho học tuần tự các phiên ``idx`` (pretrain)."""
    model = build_model(name, params, prepared.n_features, seed)
    model.fit(prepared.X[idx], prepared.y_scaled[idx])
    return model


class Pipelines:
    """Trạng thái của các pipeline trong một lượt prequential: model, lớp continual, dự báo đã đưa ra.

    ``learn`` và ``predict`` trả số nano giây mỗi pipeline tiêu tốn (để ``cost.py`` bấm giờ mà không phải chép lại
    vòng lặp). Đối tượng này cũng là trạng thái mà ``forecast.py`` lưu xuống đĩa để hôm sau học tiếp.
    """

    def __init__(self, start: Model, p1: Model, p2: Model, p3: ContinualLearner,
                 p3_k0: ContinualLearner | None = None):
        self.start, self.p1, self.p2, self.p3, self.p3_k0 = start, p1, p2, p3, p3_k0
        self.keys = tuple(k for k in PIPELINES if getattr(self, k) is not None)
        self.forecasts: dict[str, dict[int, float]] = {k: {} for k in self.keys}
        self.learned = 0                    # số phiên các pipeline có học đã học online
        self.pretrain_seconds: dict[str, float] = {}

    @classmethod
    def build(cls, prepared: Prepared, name: str, params: dict, continual: ContinualConfig,
              detectors: DetectorConfig, seed: int, with_k0: bool = True) -> "Pipelines":
        """Pretrain rồi dựng các pipeline. ``with_k0=False`` bỏ P3-NR (tune, demo, hình drift không cần nó)."""
        clock = time.perf_counter()
        base = pretrain(name, params, prepared, prepared.pretrain_idx, seed)
        seconds = {"p2p3": time.perf_counter() - clock}
        if np.array_equal(prepared.offline_idx, prepared.pretrain_idx):
            p1, seconds["p1"] = base.clone(), seconds["p2p3"]      # cùng tập pretrain: cùng model, cùng công
        else:
            clock = time.perf_counter()
            p1 = pretrain(name, params, prepared, prepared.offline_idx, seed)
            seconds["p1"] = time.perf_counter() - clock
        p2 = base.clone()

        def learner(config: ContinualConfig) -> ContinualLearner:
            made = ContinualLearner(base.clone(), config, DriftDetectors(detectors, prepared.error_scale),
                                    np.random.default_rng(seed))
            made.remember_pretrain(prepared.X[prepared.pretrain_idx], prepared.y_scaled[prepared.pretrain_idx],
                                   prepared.pretrain_idx)
            return made

        pipes = cls(base, p1, p2, learner(continual), learner(replace(continual, k=0)) if with_k0 else None)
        pipes.pretrain_seconds = seconds
        return pipes

    def learners(self) -> dict[str, Model | ContinualLearner]:
        """Các pipeline có học, theo thứ tự học trong một phiên."""
        return {k: getattr(self, k) for k in self.keys if k != "p1"}

    def learn(self, prepared: Prepared, t: int) -> dict[str, int]:
        """Các pipeline có học học phiên ``t`` (nhãn vừa biết). Trả nano giây của từng pipeline."""
        x, y_scaled, y = prepared.X[t], prepared.y_scaled[t], prepared.y[t]
        spent = {}
        for key, model in self.learners().items():
            clock = time.perf_counter_ns()
            if isinstance(model, ContinualLearner):
                model.learn(x, y_scaled, y, self.forecasts[key][t], t)
            else:
                model.train(x, y_scaled)
                model.end_session()
            spent[key] = time.perf_counter_ns() - clock
        self.learned += 1
        return spent

    def predict(self, prepared: Prepared, t: int) -> dict[str, int]:
        """Mọi pipeline dự báo phiên ``t`` (thang gốc). Trả nano giây của từng pipeline."""
        x, sigma = prepared.X[t], prepared.sigma[t]
        spent = {}
        for key in self.keys:
            clock = time.perf_counter_ns()
            self.forecasts[key][t] = getattr(self, key).predict(x) * sigma
            spent[key] = time.perf_counter_ns() - clock
        return spent

    def advance(self, prepared: Prepared, steps: Iterable[int], pending: int | None = None,
                after_learn: Callable[[int, dict], None] | None = None,
                after_predict: Callable[[int, dict], None] | None = None) -> int | None:
        """Đi qua các phiên ``steps``: học nhãn đang chờ (nếu có) rồi dự báo phiên. Trả phiên còn chờ nhãn.

        Phiên đề thi D5 được dự báo nhưng không bao giờ thành phiên chờ học.
        """
        for t in steps:
            if pending is not None:
                spent = self.learn(prepared, pending)
                if after_learn is not None:
                    after_learn(pending, spent)
            spent = self.predict(prepared, t)
            if after_predict is not None:
                after_predict(t, spent)
            pending = None if prepared.exam[t] else t
        return pending


@dataclass
class RunResult:
    """Kết quả một lượt chạy (một model × một thiết kế × một seed)."""

    predictions: pd.DataFrame                 # theo phiên test: y, p1, p2, p3, p3_k0, exam
    drift: dict[str, pd.DataFrame]            # p3 / p3_k0 → các lần xác nhận drift (cả đoạn online)
    cost: dict                                # số lời gọi train và thời gian học của từng pipeline
    models: dict[str, Model] = field(default_factory=dict)            # start (sau pretrain P2/P3), p1, p2, p3 cuối
    weights: dict[str, pd.DataFrame] = field(default_factory=dict)    # tuyến tính: trọng số dự báo từng phiên
    pipes: Pipelines | None = None            # trạng thái cuối để học tiếp (forecast.py)

    @property
    def drift_events(self) -> pd.DataFrame:
        """Các lần P3 xác nhận drift."""
        return self.drift["p3"]


def predictions_frame(pipes: Pipelines, prepared: Prepared) -> pd.DataFrame:
    """Dự báo của mọi pipeline trên các phiên test."""
    test = prepared.test_idx
    return pd.DataFrame(
        {"y": prepared.y[test], **{p: [pipes.forecasts[p][t] for t in test] for p in pipes.keys},
         "exam": prepared.exam[test]},
        index=pd.Index(prepared.dates[test], name="timestamp"),
    )


def drift_frame(learner: ContinualLearner, prepared: Prepared) -> pd.DataFrame:
    """Các lần ``learner`` xác nhận drift: ngày, loại, có nằm trong đoạn chấm không."""
    return pd.DataFrame(
        {"timestamp": [prepared.dates[e.step] for e in learner.events],
         "kinds": ["+".join(e.kinds) for e in learner.events],
         "scored": [prepared.dates[e.step] >= prepared.design.test_start for e in learner.events]},
    )


def result_of(pipes: Pipelines, prepared: Prepared, seconds: dict[str, float] | None = None,
              weights: dict[str, pd.DataFrame] | None = None) -> RunResult:
    """Gói trạng thái các pipeline thành ``RunResult``."""
    cost = {"sessions_learned": pipes.learned, "train_calls_p2": pipes.learned,
            **{f"train_calls_{k}": pipes.learners()[k].n_train_calls for k in CONTINUAL if k in pipes.keys}}
    if seconds is not None:
        cost.update({f"seconds_{k}": round(v, 3) for k, v in seconds.items()})
    return RunResult(predictions_frame(pipes, prepared),
                     {k: drift_frame(getattr(pipes, k), prepared) for k in CONTINUAL if k in pipes.keys}, cost,
                     models={"start": pipes.start, "p1": pipes.p1, "p2": pipes.p2, "p3": pipes.p3.model},
                     weights=weights or {}, pipes=pipes)


def run(prepared: Prepared, name: str, params: dict, continual: ContinualConfig, detectors: DetectorConfig,
        seed: int, with_k0: bool = True) -> RunResult:
    """Một lượt chạy prequential của mọi pipeline cho model ``name``."""
    pipes = Pipelines.build(prepared, name, params, continual, detectors, seed, with_k0)
    seconds = {k: 0.0 for k in pipes.learners()}
    linear = hasattr(pipes.start, "prediction_weights")
    weights: dict[str, list[np.ndarray]] = {"p2": [], "p3": []}

    def timed(t: int, spent: dict) -> None:
        for key, ns in spent.items():
            seconds[key] += ns / 1e9

    def record_weights(t: int, spent: dict) -> None:
        if linear:
            for key, model in (("p2", pipes.p2), ("p3", pipes.p3.model)):
                coef, intercept = model.prediction_weights()
                weights[key].append(np.append(coef, intercept))

    pending = pipes.advance(prepared, prepared.online_idx, after_learn=timed, after_predict=record_weights)
    if pending is not None:
        timed(pending, pipes.learn(prepared, pending))

    columns = [*prepared.feature_names, "intercept"]
    trajectories = {key: pd.DataFrame(rows, columns=columns,
                                      index=pd.Index(prepared.dates[prepared.online_idx], name="timestamp"))
                    for key, rows in weights.items() if rows}
    return result_of(pipes, prepared, seconds, trajectories)


@dataclass
class Setup:
    """Cấu hình đã đọc và dữ liệu đã chuẩn bị của một thiết kế: đủ để chạy mọi model đúng như kết quả đã lưu."""

    config: dict                  # experiment.yaml
    tuned: dict                   # tuned.yaml
    detectors: dict               # detectors.yaml
    prepared: Prepared
    data: str | None = None       # dataset thử nghiệm phụ (None = dataset chính)

    @classmethod
    def load(cls, design: str, dataset: Dataset | None = None, data: str | None = None) -> "Setup":
        """Đọc ba file cấu hình và chuẩn bị thiết kế ``design`` trên ``dataset`` (mặc định: snapshot, hoặc dataset
        thử nghiệm phụ ``data`` cùng ``tuned_<data>.yaml`` của nó)."""
        config = load_experiment()
        dataset = Dataset.load(config, data) if dataset is None else dataset
        return cls(config, load_tuned(data), load_detectors(),
                   prepare(dataset, Design.from_config(design, config), config), data)

    def params(self, model: str) -> dict:
        """Tham số đầy đủ của ``model``: phần cố định trong experiment.yaml + phần đã tune."""
        return model_params(self.config["models"][model], self.tuned["models"][model])

    @property
    def continual(self) -> ContinualConfig:
        """Lớp continual của P3 (k, m, N chung cho 4 model)."""
        return ContinualConfig.build(self.config["continual"], **self.tuned["continual"])

    @property
    def detector_config(self) -> DetectorConfig:
        """Ngưỡng bộ phát hiện drift."""
        return DetectorConfig.from_dict(self.detectors)

    def run(self, model: str, seed: int = SEED, with_k0: bool = True) -> RunResult:
        """Một lượt ``run`` của ``model`` với tham số đã chốt."""
        return run(self.prepared, model, self.params(model), self.continual, self.detector_config, seed, with_k0)

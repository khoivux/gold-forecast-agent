"""Bốn model của protocol (mục 3.1) với cùng một giao diện.

Mỗi model là **một thuật toán học từng mẫu**, dùng nguyên từ pretrain đến online:

- pretrain  = ``fit``: học tuần tự các phiên của đoạn pretrain (tuyến tính: nhiều vòng; cây: một vòng);
- P1        = ``clone`` ngay sau pretrain, không gọi ``train`` nữa;
- P2 / P3   = ``clone`` ngay sau pretrain, gọi ``train`` mỗi phiên.

Model tuyến tính (M-SGD, M-PA) dùng thẳng ``sklearn.linear_model.SGDRegressor`` — đúng lớp mà CapyMOA bọc bên
trong. ``partial_fit`` trên cả mảng với ``shuffle=False`` là cùng một vòng SGD từng mẫu theo thứ tự (test
``test_experiment.py`` kiểm tra trùng khớp với gọi từng mẫu), nên pretrain dùng nó cho nhanh.

Model cây (M-ARF, M-SGBR) dùng ``capymoa.regressor`` (MOA). Cơ chế drift có sẵn bên trong bị tắt ở mọi pipeline.
"""

from __future__ import annotations

import copy
import gzip
import warnings
from pathlib import Path
from typing import Protocol

import numpy as np
from sklearn.linear_model import SGDRegressor

NEVER = 10**9   # ngưỡng Page-Hinkley của FIMTDD: không bao giờ báo drift


class Model(Protocol):
    """Giao diện chung mà ``runner`` và ``continual`` dùng."""

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        """Pretrain: học tuần tự các mẫu (số vòng do model tự biết)."""

    def train(self, x: np.ndarray, y: float) -> None:
        """Học thêm một mẫu."""

    def predict(self, x: np.ndarray) -> float:
        """Dự báo nhãn đã chia σ20 cho một phiên."""

    def end_session(self) -> None:
        """Gọi đúng một lần sau các lần ``train`` của một phiên (cập nhật Polyak nếu có)."""

    def reset_average(self) -> None:
        """Đặt trọng số trung bình Polyak bằng trọng số hiện tại (không có Polyak thì không làm gì)."""

    def clone(self) -> "Model":
        """Bản sao độc lập: học tiếp trên bản này không làm đổi bản kia."""


class LinearModel:
    """M-SGD / M-PA: ``SGDRegressor`` + Polyak averaging tuỳ chọn (dự báo bằng w̄ = d·w̄ + (1 − d)·w)."""

    def __init__(self, learner: SGDRegressor, epochs: int, polyak: float | None):
        self.learner = learner
        self.epochs = int(epochs)
        self.polyak = polyak
        self._average: tuple[np.ndarray, float] | None = None

    def _current(self) -> tuple[np.ndarray, float]:
        """Trọng số hiện tại (bản sao)."""
        return self.learner.coef_.copy(), float(self.learner.intercept_[0])

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        """Pretrain ``epochs`` vòng, giữ nguyên thứ tự thời gian."""
        for _ in range(self.epochs):
            self.learner.partial_fit(X, y)
        self.reset_average()

    def train(self, x: np.ndarray, y: float) -> None:
        """Một bước SGD trên một mẫu."""
        self.learner.partial_fit(x[None, :], [y])

    def prediction_weights(self) -> tuple[np.ndarray, float]:
        """Trọng số đang dùng để dự báo: w̄ nếu dùng Polyak, ngược lại w."""
        return self._average if self.polyak else self._current()

    def predict(self, x: np.ndarray) -> float:
        """ŷ = w·x + b, với w là trọng số trung bình nếu dùng Polyak."""
        coef, intercept = self.prediction_weights()
        return float(x @ coef + intercept)

    def end_session(self) -> None:
        """Cập nhật trung bình Polyak một lần mỗi phiên."""
        if self.polyak:
            coef, intercept = self._current()
            avg_coef, avg_intercept = self._average
            d = self.polyak
            self._average = (d * avg_coef + (1 - d) * coef, d * avg_intercept + (1 - d) * intercept)

    def reset_average(self) -> None:
        """w̄ ← w."""
        self._average = self._current()

    def clone(self) -> "LinearModel":
        """Sao chép sâu (sklearn thuần Python/numpy)."""
        return copy.deepcopy(self)


class MoaModel:
    """M-ARF / M-SGBR: learner MOA qua CapyMOA. Pretrain đúng một vòng (cây Hoeffding không học lại cùng mẫu)."""

    def __init__(self, learner, schema):
        self.learner = learner
        self.schema = schema

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        """Một vòng qua đoạn pretrain."""
        for x, target in zip(X, y):
            self.train(x, float(target))

    def train(self, x: np.ndarray, y: float) -> None:
        """Học một mẫu."""
        self.learner.train(_instance(self.schema, x, y))

    def predict(self, x: np.ndarray) -> float:
        """Dự báo; nhãn trong instance chỉ là chỗ trống (0.0), MOA không đọc khi dự báo."""
        value = self.learner.predict(_instance(self.schema, x, 0.0))
        return 0.0 if value is None else float(value)

    def end_session(self) -> None:
        """Không có Polyak."""

    def reset_average(self) -> None:
        """Không có Polyak."""

    def clone(self) -> "MoaModel":
        """Bản sao độc lập: ``copy()`` của MOA cho phần Java, phần Python chép nông."""
        twin = copy.copy(self)
        twin.learner = copy.copy(self.learner)
        twin.learner.moa_learner = self.learner.moa_learner.copy()
        return twin

    def option_string(self) -> str:
        """Chuỗi tuỳ chọn MOA (để test kiểm tra cơ chế drift nội bộ đã tắt)."""
        java = self.learner.moa_learner
        return str(java.getCLICreationString(java.getClass()))


def _instance(schema, x: np.ndarray, y: float):
    """Instance hồi quy của CapyMOA cho một phiên."""
    from capymoa.core import RegressionInstance

    return RegressionInstance.from_array(schema, x, y)


def save_model(model: Model, path: Path) -> None:
    """Lưu model (cả phần Python lẫn phần Java của MOA) bằng pickle của JPype — cách lưu của CapyMOA — nén gzip
    (model cây giữ thống kê tách nhánh nên rất lớn; nén giảm ~3 lần). Nên đặt đuôi ``.pkl.gz``."""
    from capymoa.core.io import save_model as capymoa_save

    with gzip.open(path, "wb", compresslevel=6) as file:
        capymoa_save(model, file)


def load_model(path: Path) -> Model:
    """Đọc model đã lưu bằng ``save_model`` (dùng tiếp được: ``predict``, ``train``, ``clone``)."""
    from capymoa.core.io import load_model as capymoa_load

    with gzip.open(path, "rb") as file:
        return capymoa_load(file)


def model_params(spec: dict, tuned: dict) -> dict:
    """Gộp tham số cố định của model với tham số đã tune."""
    return {**spec.get("fixed", {}), **tuned}


def _schema(n_features: int):
    """Schema CapyMOA cho bài toán hồi quy ``n_features`` cột số."""
    from capymoa.stream import NumpyStream

    zeros = np.zeros((2, n_features))
    return NumpyStream(zeros, np.zeros(2), target_type="numeric").get_schema()


def _linear(params: dict, seed: int) -> LinearModel:
    """M-SGD (loss Huber) hoặc M-PA (PA-I = epsilon-insensitive + bước ``pa1``)."""
    learner = SGDRegressor(
        loss=params["loss"], epsilon=params["epsilon"], penalty=params["penalty"], alpha=params["alpha"],
        learning_rate=params["learning_rate"], eta0=params["eta0"], fit_intercept=True,
        shuffle=False, average=False, random_state=seed,
    )
    return LinearModel(learner, epochs=params["epochs"], polyak=params.get("polyak"))


def _arf(params: dict, n_features: int, seed: int) -> MoaModel:
    """M-ARF: tắt ADWIN từng cây và cây nền; cây ARFFIMTDD tắt Page-Hinkley, bước học ở lá cố định."""
    from capymoa.regressor import ARFFIMTDD, AdaptiveRandomForestRegressor

    schema = _schema(n_features)
    tree = ARFFIMTDD(
        schema, grace_period=params["grace_period"], split_confidence=params["split_confidence"],
        page_hinckley_threshold=NEVER, learning_ratio=params["learning_ratio"], learning_ratio_const=True,
    )
    learner = AdaptiveRandomForestRegressor(
        schema, tree_learner=tree, ensemble_size=params["ensemble_size"], max_features=params["max_features"],
        lambda_param=params["lambda_param"], disable_drift_detection=True, disable_background_learner=True,
        random_seed=seed,
    )
    return MoaModel(learner, schema)


def _sgbr(params: dict, n_features: int, seed: int) -> MoaModel:
    """M-SGBR: boosting trên OzaBag của FIMTDD (cây hồi quy, lá là trung bình) với Page-Hinkley tắt."""
    from capymoa.regressor import StreamingGradientBoostedRegression

    base = (f"meta.OzaBag -s {params['bag_size']} -l (trees.FIMTDD -s VarianceReductionSplitCriterion "
            f"-g {params['grace_period']} -c {params['split_confidence']} -e -h {NEVER})")
    learner = StreamingGradientBoostedRegression(
        _schema(n_features), base_learner=base, boosting_iterations=params["boosting_iterations"],
        percentage_of_features=params["percentage_of_features"], learning_rate=params["learning_rate"],
        random_seed=seed,
    )
    return MoaModel(learner, learner.schema)


def build_model(name: str, params: dict, n_features: int, seed: int) -> Model:
    """Dựng model ``name`` (sgd / pa / arf / sgbr) chưa học gì."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if name in ("sgd", "pa"):
            return _linear(params, seed)
        if name == "arf":
            return _arf(params, n_features, seed)
        if name == "sgbr":
            return _sgbr(params, n_features, seed)
    raise ValueError(f"model không có trong protocol: {name}")

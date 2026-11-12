"""Lớp continual của P3 (protocol mục 3.6): P3 = P2 + replay luôn bật + phản ứng khi drift.

Lớp này chỉ tác động lên model qua **lời gọi ``train`` thêm** (ôn mẫu cũ, học mẫu mới nhiều lần) và
``reset_average`` (Polyak), không sửa bên trong model — nên cùng một lớp, cùng tham số áp được cho cả 4 model.
Với k = 0 và tắt phản ứng drift, P3 trùng hệt P2 (test suy biến).

Bộ phát hiện drift theo dõi hai dạng drift:

- quan hệ feature → lợi suất, P(y|x): ADWIN + Page-Hinkley một phía trên |sai số| của chính P3;
- chính lợi suất, P(y): trung bình — Page-Hinkley hai phía trên lợi suất chia σ20 (thống kê của Page-Hinkley là tổng
  dồn độ lệch r_t − μ₀ so với trung bình của đoạn hiện tại, không cộng dồn log return thô); độ biến động — ADWIN trên
  |lợi suất|;
- đầu vào P(x): kiểm định KS từng feature, **chỉ cảnh báo**.

Biến thể đối chiếu ``RegimeDrift`` (không thuộc thiết kế chính): P3 biết trước 8 chế độ D8, thay cho bộ phát hiện.

Phiên đề thi D5 không đi qua lớp này (runner bỏ qua chúng), nên không lọt vào bộ nhớ hay bộ phát hiện.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np
from scipy import stats

from final.experiment.models import Model


# ---------------------------------------------------------------------------------------------- bộ nhớ replay

@dataclass
class _Segment:
    """Một đoạn nhớ: mẫu đều (reservoir) của các phiên giữa hai lần drift."""

    X: list[np.ndarray] = field(default_factory=list)
    y: list[float] = field(default_factory=list)
    step: list[int] = field(default_factory=list)
    seen: int = 0


class ReplayMemory:
    """Bộ nhớ chia đoạn theo các lần drift P3 tự phát hiện. Đoạn 0 = đoạn pretrain.

    Lấy mẫu ôn tập chỉ từ các **đoạn trước** (đã đóng), xác suất ∝ max(sàn, exp(−decay × tuổi)): ưu tiên mẫu gần
    đây nhưng đoạn cũ không bao giờ biến mất.
    """

    def __init__(self, quota: int, decay: float, floor: float, rng: np.random.Generator):
        self.quota, self.decay, self.floor = int(quota), float(decay), float(floor)
        self.rng = rng
        self.segments: list[_Segment] = [_Segment()]

    def add(self, x: np.ndarray, y: float, step: int) -> None:
        """Thêm một mẫu vào đoạn hiện tại (reservoir sampling: giữ mẫu đều với bộ nhớ cố định)."""
        segment = self.segments[-1]
        segment.seen += 1
        if len(segment.y) < self.quota:
            segment.X.append(x)
            segment.y.append(y)
            segment.step.append(step)
            return
        slot = int(self.rng.integers(0, segment.seen))
        if slot < self.quota:
            segment.X[slot], segment.y[slot], segment.step[slot] = x, y, step

    def open_segment(self) -> None:
        """Đóng đoạn hiện tại, mở đoạn mới (khi xác nhận drift)."""
        self.segments.append(_Segment())

    def sample(self, k: int, now: int) -> list[tuple[np.ndarray, float]]:
        """Lấy ``k`` mẫu cũ (không lặp) từ các đoạn đã đóng."""
        old = self.segments[:-1]
        steps = np.array([s for seg in old for s in seg.step], dtype=float)
        if k <= 0 or steps.size == 0:
            return []
        weights = np.maximum(self.floor, np.exp(-self.decay * np.maximum(now - steps, 0.0)))
        picked = self.rng.choice(steps.size, size=min(k, steps.size), replace=False, p=weights / weights.sum())
        X = [x for seg in old for x in seg.X]
        y = [v for seg in old for v in seg.y]
        return [(X[i], y[i]) for i in picked]

    @property
    def steps(self) -> set[int]:
        """Vị trí mọi phiên đang nằm trong bộ nhớ (để test kiểm tra đề thi không lọt vào)."""
        return {s for seg in self.segments for s in seg.step}


# ---------------------------------------------------------------------------------------------- bộ phát hiện drift

@dataclass(frozen=True)
class DetectorConfig:
    """Tham số bộ phát hiện (``detectors.yaml``)."""

    error_adwin_delta: float
    error_ph_delta: float
    error_ph_threshold: float
    mean_ph_delta: float
    mean_ph_threshold: float
    mean_clip: float
    vol_adwin_delta: float

    @classmethod
    def from_dict(cls, d: dict) -> "DetectorConfig":
        """Đọc từ dict YAML."""
        return cls(
            error_adwin_delta=d["error"]["adwin_delta"], error_ph_delta=d["error"]["ph_delta"],
            error_ph_threshold=d["error"]["ph_threshold"], mean_ph_delta=d["mean"]["ph_delta"],
            mean_ph_threshold=d["mean"]["ph_threshold"], mean_clip=d["mean"]["clip"],
            vol_adwin_delta=d["volatility"]["adwin_delta"],
        )


class DriftDetectors:
    """Ba nhóm bộ phát hiện có quyền xác nhận drift (dùng ADWIN / Page-Hinkley của CapyMOA)."""

    def __init__(self, config: DetectorConfig, error_scale: float):
        self.config = config
        self.error_scale = float(error_scale)
        self.reset()

    def reset(self) -> None:
        """Tạo lại mọi bộ phát hiện (sau mỗi drift: trung bình tham chiếu μ₀ bắt đầu lại từ đoạn mới)."""
        from capymoa.drift.detectors import ADWIN, PageHinkley

        c = self.config
        self.error_adwin = ADWIN(delta=c.error_adwin_delta)
        self.error_ph = PageHinkley(delta=c.error_ph_delta, lambda_=c.error_ph_threshold)
        self.mean_up = PageHinkley(delta=c.mean_ph_delta, lambda_=c.mean_ph_threshold)
        self.mean_down = PageHinkley(delta=c.mean_ph_delta, lambda_=c.mean_ph_threshold)
        self.vol_adwin = ADWIN(delta=c.vol_adwin_delta)

    def update(self, abs_error: float, ret: float, ret_scaled: float, step: int | None = None) -> list[str]:
        """Cập nhật bằng một phiên đã có nhãn; trả về các loại drift vừa phát hiện (rỗng nếu không có).

        ``step`` không dùng; có để cùng giao diện với ``RegimeDrift``.
        """
        error = min(abs_error / self.error_scale, 1.0)         # ADWIN cần dòng dữ liệu bị chặn
        vol = min(abs(ret) / self.error_scale, 1.0)
        z = float(np.clip(ret_scaled, -self.config.mean_clip, self.config.mean_clip))
        for detector, value in ((self.error_adwin, error), (self.error_ph, error),
                                (self.mean_up, z), (self.mean_down, -z), (self.vol_adwin, vol)):
            detector.add_element(value)

        kinds = []
        if self.error_adwin.detected_change() or self.error_ph.detected_change():
            kinds.append("relation")
        if self.mean_up.detected_change() or self.mean_down.detected_change():
            kinds.append("mean")
        if self.vol_adwin.detected_change():
            kinds.append("volatility")
        return kinds


class RegimeDrift:
    """Biến thể đối chiếu, **không thuộc thiết kế chính**: P3 biết trước 8 chế độ D8, thay cho bộ phát hiện.

    Báo drift khi P3 học phiên đầu tiên của một chế độ mới (phiên đề thi không được học nên không tính). Không nhìn
    sai số hay lợi suất. D8 cấm P3 biết các mốc này; biến thể cố ý bỏ ràng buộc đó để xem P3 ra sao nếu biết đúng lúc
    thị trường đổi chế độ (``final/experiment/variants.py``).
    """

    def __init__(self, regime: np.ndarray):
        self.regime = regime
        self.current: int | None = None

    def reset(self) -> None:
        """Không có gì để đặt lại: sau khi xác nhận drift vẫn giữ chế độ hiện tại."""

    def update(self, abs_error: float, ret: float, ret_scaled: float, step: int | None = None) -> list[str]:
        """Trả ``["regime"]`` nếu phiên ``step`` thuộc chế độ khác phiên được học ngay trước nó."""
        regime = int(self.regime[step])
        changed = self.current is not None and regime != self.current
        self.current = regime
        return ["regime"] if changed else []


class FeatureShiftWarning:
    """P(x): KS từng feature giữa cửa sổ tham chiếu và cửa sổ gần nhất. Chỉ cảnh báo, không đổi gì ở model.

    Bonferroni trên ``alpha`` và cần ít nhất ``min_ratio`` số feature cùng lệch mới cảnh báo.
    """

    def __init__(self, reference: np.ndarray, window: int, every: int, alpha: float, min_ratio: float):
        self.reference = reference[-window:]
        self.recent: deque[np.ndarray] = deque(maxlen=window)
        self.every, self.min_ratio = int(every), float(min_ratio)
        self.alpha = alpha / reference.shape[1]
        self._count = 0

    def update(self, x: np.ndarray) -> bool:
        """Thêm một phiên; trả True nếu cảnh báo (và lấy cửa sổ gần nhất làm tham chiếu mới)."""
        self.recent.append(x)
        self._count += 1
        if len(self.recent) < self.recent.maxlen or self._count % self.every:
            return False
        current = np.vstack(self.recent)
        p_values = [stats.ks_2samp(self.reference[:, j], current[:, j]).pvalue for j in range(current.shape[1])]
        if np.mean(np.array(p_values) < self.alpha) >= self.min_ratio:
            self.reference = current
            return True
        return False


# ---------------------------------------------------------------------------------------------- P3

@dataclass(frozen=True)
class ContinualConfig:
    """Tham số lớp continual: k, m, N (tune) + bộ nhớ và quy tắc chung (``experiment.yaml``)."""

    k: int                 # số mẫu cũ ôn lại mỗi phiên
    boost_m: int           # sau drift: học mẫu mới m lần ...
    boost_n: int           # ... trong N phiên
    quota: int
    decay: float
    floor: float
    warmup: int
    cooldown: int
    respond_to_drift: bool = True   # False chỉ dùng cho test suy biến

    @classmethod
    def build(cls, section: dict, k: int, boost_m: int, boost_n: int,
              respond_to_drift: bool = True) -> "ContinualConfig":
        """Gộp khối ``continual`` của ``experiment.yaml`` với k, m, N của model."""
        return cls(k=int(k), boost_m=int(boost_m), boost_n=int(boost_n), quota=section["quota"],
                   decay=section["decay"], floor=section["floor"], warmup=section["warmup"],
                   cooldown=section["cooldown"], respond_to_drift=respond_to_drift)


@dataclass
class DriftEvent:
    """Một lần P3 xác nhận drift."""

    step: int
    kinds: tuple[str, ...]


class ContinualLearner:
    """P3: bọc một model, thêm replay luôn bật và phản ứng khi drift."""

    def __init__(self, model: Model, config: ContinualConfig, detectors: DriftDetectors | RegimeDrift,
                 feature_warning: FeatureShiftWarning, rng: np.random.Generator):
        self.model = model
        self.config = config
        self.detectors = detectors
        self.feature_warning = feature_warning
        self.memory = ReplayMemory(config.quota, config.decay, config.floor, rng)
        self.events: list[DriftEvent] = []
        self.warnings: list[int] = []
        self.n_train_calls = 0
        self._sessions = 0
        self._last_drift = -10**9
        self._boost_left = 0

    def remember_pretrain(self, X: np.ndarray, y: np.ndarray, steps: np.ndarray) -> None:
        """Đưa đoạn pretrain vào đoạn nhớ 0 rồi mở đoạn cho dữ liệu online."""
        for x, target, step in zip(X, y, steps):
            self.memory.add(x, float(target), int(step))
        self.memory.open_segment()

    def predict(self, x: np.ndarray) -> float:
        """Dự báo bằng model hiện tại."""
        return self.model.predict(x)

    def _confirm(self, kinds: list[str]) -> bool:
        """Drift chỉ được xác nhận ngoài giai đoạn khởi động và giai đoạn nghỉ sau drift trước."""
        return (bool(kinds) and self.config.respond_to_drift and self._sessions > self.config.warmup
                and self._sessions - self._last_drift > self.config.cooldown)

    def _train(self, x: np.ndarray, y: float) -> None:
        """Một lời gọi ``train`` (đếm để báo cáo chi phí)."""
        self.model.train(x, y)
        self.n_train_calls += 1

    def learn(self, x: np.ndarray, y_scaled: float, y_raw: float, prediction_raw: float, step: int) -> None:
        """Học một phiên vừa có nhãn: phát hiện drift → (phản ứng) → học mẫu mới → ôn k mẫu cũ → ghi nhớ."""
        self._sessions += 1
        if self.feature_warning.update(x):
            self.warnings.append(step)
        kinds = self.detectors.update(abs(y_raw - prediction_raw), y_raw, y_scaled, step)
        if self._confirm(kinds):
            self.events.append(DriftEvent(step, tuple(kinds)))
            self._last_drift = self._sessions
            self.detectors.reset()
            self.memory.open_segment()
            self.model.reset_average()
            self._boost_left = self.config.boost_n

        repeats = self.config.boost_m if self._boost_left > 0 else 1
        self._boost_left = max(0, self._boost_left - 1)
        for _ in range(repeats):
            self._train(x, y_scaled)
        for old_x, old_y in self.memory.sample(self.config.k, step):
            self._train(old_x, old_y)
        self.memory.add(x, y_scaled, step)
        self.model.end_session()

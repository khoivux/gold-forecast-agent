"""Dữ liệu cho thử nghiệm: snapshot → mảng numpy theo từng thiết kế đánh giá.

Quy ước (protocol mục 3.2, 3.4, D4, D5, D8, D12):

- Nhãn gốc ``y`` = ``target_return`` = ln(P_{t+1}/P_t). Model học ``y / σ20`` (σ20 = cột ``vol_20`` chưa chuẩn
  hoá); dự báo nhân lại σ20 rồi chấm điểm trên ``y`` gốc.
- Feature chuẩn hoá z-score với trung bình / độ lệch chuẩn tính **một lần** trên toàn bộ đoạn trước test
  (``offline_end``), kẹp ±3σ, rồi **đóng băng** — dùng chung cho mọi pipeline.
- Phiên đề thi (D5): phiên test thứ 10, 20, 30, ... — chấm điểm như thường nhưng không ai được học.
"""

from __future__ import annotations

import os
import sqlite3
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from final.data_pipeline.download_raw import FINAL, load_config as load_data_config
from final.data_pipeline.snapshot import load_snapshot
from final.features.build_features import TARGET, feature_names


def read_live(path: Path | str | None = None) -> pd.DataFrame:
    """Dữ liệu "sống": bảng feature trong SQLite của module-1, mở ở chế độ chỉ đọc.

    Trả về index ``timestamp`` (ngày phiên), cột ``gold_price``, 21 feature, ``target_return`` (NaN ở phiên cuối);
    ``attrs["built_at"]`` là lúc M1 ghi bảng. Đường dẫn: tham số ``path``, rồi biến ``M1_DB_PATH``, rồi
    ``data.live_db`` trong ``data.yaml``.
    """
    cfg = load_data_config()["data"]
    path = Path(path or os.environ.get("M1_DB_PATH") or FINAL / cfg["live_db"]).resolve()
    table = cfg["live_table"]
    if not path.exists():
        raise FileNotFoundError(f"không thấy database của module-1: {path} (chạy python -m scripts.backfill trong "
                                "module-1, hoặc đặt M1_DB_PATH)")
    connection = sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)
    try:
        found = connection.execute("SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?", (table,))
        if found.fetchone() is None:
            raise ValueError(f"{path} chưa có bảng {table}: cần module-1 dựng Feature Store")
        rows = pd.read_sql_query(f'SELECT * FROM "{table}" ORDER BY date', connection)
    finally:
        connection.close()
    columns = ["gold_price", *feature_names(), TARGET]
    missing = [c for c in ["date", "built_at", *columns] if c not in rows.columns]
    if missing:
        raise ValueError(f"bảng {table} thiếu cột {missing}")
    if rows.empty:
        raise ValueError(f"bảng {table} trống")
    frame = rows[columns].astype(float)
    frame.index = pd.DatetimeIndex(pd.to_datetime(rows["date"]), name="timestamp")
    frame.attrs["built_at"] = str(rows["built_at"].max())
    return frame


@dataclass(frozen=True)
class Design:
    """Một thiết kế đánh giá (khối ``designs`` trong ``experiment.yaml``)."""

    name: str
    offline_end: pd.Timestamp   # P1 và bộ chuẩn hoá học trên [đầu dữ liệu, mốc này]
    online_end: pd.Timestamp    # P2/P3 pretrain trên [đầu dữ liệu, mốc này]
    test_start: pd.Timestamp    # phiên đầu tiên được chấm điểm
    exams: bool                 # có phiên đề thi D5 không
    snapshots: bool             # có chụp model cuối mỗi chế độ không (ma trận quên)
    data_end: pd.Timestamp | None = None   # cắt dữ liệu (thiết kế tune: hết 2008)

    @classmethod
    def from_config(cls, name: str, config: dict) -> "Design":
        """Dựng thiết kế ``name`` từ cấu hình chính."""
        spec = config["designs"][name]
        end = spec.get("data_end")
        design = cls(
            name=name,
            offline_end=pd.Timestamp(spec["offline_end"]),
            online_end=pd.Timestamp(spec["online_end"]),
            test_start=pd.Timestamp(spec["test_start"]),
            exams=bool(spec["exams"]),
            snapshots=bool(spec["snapshots"]),
            data_end=pd.Timestamp(end) if end else None,
        )
        if not design.online_end <= design.offline_end < design.test_start:
            raise ValueError(f"thiết kế {name}: cần online_end ≤ offline_end < test_start")
        return design


@dataclass(frozen=True)
class Dataset:
    """Toàn bộ snapshot dưới dạng mảng: một dòng = một phiên."""

    dates: pd.DatetimeIndex
    feature_names: tuple[str, ...]
    X_raw: np.ndarray       # feature chưa chuẩn hoá
    sigma: np.ndarray       # σ20 dùng để chia nhãn
    y: np.ndarray           # target_return gốc (NaN ở phiên cuối, chưa có nhãn)

    @classmethod
    def load(cls, config: dict) -> "Dataset":
        """Đọc snapshot (có kiểm tra SHA-256) và lấy 21 feature theo thứ tự trong ``concepts.yaml``."""
        _, frame, _ = load_snapshot(config["data"]["snapshot"])
        return cls.from_frame(frame, config, "snapshot")

    @classmethod
    def from_frame(cls, frame: pd.DataFrame, config: dict, source: str) -> "Dataset":
        """Lấy 21 feature theo thứ tự trong ``concepts.yaml`` từ bảng ``features_daily``, kể từ ``data.start``."""
        frame = frame.loc[pd.Timestamp(config["data"]["start"]):]
        names = feature_names()
        sigma = frame[config["data"]["sigma_column"]].to_numpy(float)
        if (sigma <= 0).any() or np.isnan(frame[names].to_numpy()).any():
            raise ValueError(f"{source} có σ20 ≤ 0 hoặc feature thiếu sau phiên bắt đầu")
        return cls(dates=frame.index, feature_names=tuple(names), X_raw=frame[names].to_numpy(float),
                   sigma=sigma, y=frame[TARGET].to_numpy(float))

    def until(self, end: pd.Timestamp | None) -> "Dataset":
        """Bản cắt đến hết ngày ``end`` (dùng cho tune: không bao giờ chạm dữ liệu sau 2008)."""
        if end is None:
            return self
        keep = self.dates <= end
        return Dataset(self.dates[keep], self.feature_names, self.X_raw[keep], self.sigma[keep], self.y[keep])


@dataclass(frozen=True)
class Scaler:
    """Z-score đóng băng, kẹp ±clip (D4)."""

    mean: np.ndarray
    std: np.ndarray
    clip: float

    @classmethod
    def fit(cls, X: np.ndarray, clip: float) -> "Scaler":
        """Tính trung bình / độ lệch chuẩn trên ``X`` (chỉ đoạn trước test)."""
        std = X.std(axis=0, ddof=1)
        std[std == 0] = 1.0
        return cls(mean=X.mean(axis=0), std=std, clip=clip)

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Chuẩn hoá rồi kẹp ±clip."""
        return np.clip((X - self.mean) / self.std, -self.clip, self.clip)


@dataclass(frozen=True)
class Prepared:
    """Dữ liệu của một thiết kế, sẵn sàng cho ``runner``. Mọi chỉ số là vị trí dòng trong ``dates``."""

    design: Design
    dates: pd.DatetimeIndex
    feature_names: tuple[str, ...]
    X: np.ndarray               # feature đã chuẩn hoá đóng băng
    y: np.ndarray               # nhãn gốc
    y_scaled: np.ndarray        # nhãn / σ20 (nhãn học)
    sigma: np.ndarray
    offline_idx: np.ndarray     # P1 học các phiên này (theo thứ tự)
    pretrain_idx: np.ndarray    # P2/P3 pretrain các phiên này
    online_idx: np.ndarray      # P2/P3 đi qua các phiên này: phần trước test_start học không chấm, phần sau là test
    test_idx: np.ndarray        # các phiên được chấm điểm
    exam: np.ndarray            # bool theo dòng: phiên đề thi D5
    regime: np.ndarray          # int theo dòng: số chế độ (D8), 0 = ngoài đoạn test
    roll: np.ndarray            # bool theo dòng: nhãn bị nhiễm do roll hợp đồng GC=F (D12)
    error_scale: float          # 3 × độ lệch chuẩn nhãn gốc trên đoạn pretrain của P2/P3 (thang cho bộ phát hiện)

    @property
    def n_features(self) -> int:
        """Số feature."""
        return self.X.shape[1]


def _labelled(dataset: Dataset, start: pd.Timestamp | None, end: pd.Timestamp | None) -> np.ndarray:
    """Vị trí các phiên có nhãn, ngày trong [start, end]."""
    keep = ~np.isnan(dataset.y)
    if start is not None:
        keep &= dataset.dates >= start
    if end is not None:
        keep &= dataset.dates <= end
    return np.flatnonzero(keep)


def exam_mask(n_rows: int, test_idx: np.ndarray, every: int) -> np.ndarray:
    """D5: phiên test thứ ``every``, 2×``every``, ... (đếm từ 1) là đề thi."""
    mask = np.zeros(n_rows, dtype=bool)
    mask[test_idx[every - 1::every]] = True
    return mask


def regime_ids(dates: pd.DatetimeIndex, regimes: list[dict]) -> np.ndarray:
    """D8: số chế độ của từng phiên (0 nếu không thuộc chế độ nào)."""
    ids = np.zeros(len(dates), dtype=int)
    for regime in regimes:
        inside = dates >= pd.Timestamp(regime["start"])
        if regime["end"] is not None:
            inside &= dates <= pd.Timestamp(regime["end"])
        ids[inside] = regime["id"]
    return ids


def roll_mask(dates: pd.DatetimeIndex, months: list[int], first_sessions: int) -> np.ndarray:
    """D12(1): nhãn của phiên t là lợi suất t → t+1, nên bị nhiễm khi phiên t+1 nằm trong ``first_sessions`` phiên
    đầu của một tháng giao hàng (Yahoo nối hợp đồng GC=F không điều chỉnh)."""
    order = dates.to_series().groupby([dates.year, dates.month]).cumcount().to_numpy()
    window = np.isin(dates.month, months) & (order < first_sessions)
    mask = np.zeros(len(dates), dtype=bool)
    mask[:-1] = window[1:]
    return mask


def prepare(dataset: Dataset, design: Design, config: dict) -> Prepared:
    """Dựng dữ liệu của một thiết kế: chuẩn hoá đóng băng, chia phiên, các mặt nạ."""
    data = dataset.until(design.data_end)
    offline_idx = _labelled(data, None, design.offline_end)
    pretrain_idx = _labelled(data, None, design.online_end)
    online_idx = _labelled(data, design.online_end + pd.Timedelta(days=1), None)
    test_idx = _labelled(data, design.test_start, None)

    scaler = Scaler.fit(data.X_raw[offline_idx], config["data"]["clip_sigma"])
    n_rows = len(data.dates)
    exam = exam_mask(n_rows, test_idx, config["exam_every"]) if design.exams else np.zeros(n_rows, dtype=bool)
    return Prepared(
        design=design,
        dates=data.dates,
        feature_names=data.feature_names,
        X=scaler.transform(data.X_raw),
        y=data.y,
        y_scaled=data.y / data.sigma,
        sigma=data.sigma,
        offline_idx=offline_idx,
        pretrain_idx=pretrain_idx,
        online_idx=online_idx,
        test_idx=test_idx,
        exam=exam,
        regime=regime_ids(data.dates, config["regimes"]) * np.isin(np.arange(n_rows), test_idx),
        roll=roll_mask(data.dates, config["roll"]["months"], config["roll"]["first_sessions"]),
        error_scale=float(3.0 * np.std(data.y[pretrain_idx])),
    )

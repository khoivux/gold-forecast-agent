"""Thử nghiệm riêng: P3 bỏ replay mẫu cũ; sau mỗi lần drift thì ôn 2 mẫu GẦN NHẤT thay vì mẫu từ đoạn nhớ cũ.

Bổ sung sau kết quả (quy tắc L10), chỉ để đối chiếu; KHÔNG đổi code, cấu hình hay kết quả của thí nghiệm chính.

Ý tưởng: replay của P3 kéo model về dữ liệu đã cũ (đoạn nhớ trước drift), nên làm kém. Ở đây thay bằng "ôn dữ liệu
mới": trong N = 50 phiên sau mỗi lần xác nhận drift, mỗi phiên học 3 mẫu gần nhất, trong đó mẫu mới nhất học 2 lần:

    mẫu t−2 (×1), mẫu t−1 (×1), mẫu t (×2)        — t−1, t−2 là hai phiên được học gần nhất trước t (bỏ phiên đề thi)

Ngoài 50 phiên đó: chỉ học mẫu mới ×1 (như P2). Mọi thứ khác giữ như P3 chính: detector L0 (``detectors.yaml``),
khởi động 200, nghỉ 50, đặt lại Polyak khi drift, k = 0 (không lấy mẫu từ đoạn nhớ cũ).

Lưu ý: trong cửa sổ 50 phiên, mỗi mẫu được học tổng cộng 4 lần (2 lần khi là mẫu mới, 1 lần khi là t−1, 1 lần khi là
t−2), tức tốc độ học dữ liệu mới gấp 4 lần bình thường, so với gấp 2 lần ở P3 không replay.

Kiểm tra: với ``recent = 0`` (không ôn mẫu gần) lớp này phải tái tạo đúng biến thể "P3 không replay" đã lưu.

Kết quả: ``results/p3_recent/<model>/seed<s>/{predictions,drift_events}.csv``, ``results/p3_recent/summary.csv``.

Đã chuyển vào ``module-3/experiments/p3_trials/`` (thử nghiệm, không thuộc code chính). Chạy từ ``module-3/``::

    python -m experiments.p3_trials.p3_recent
"""

from __future__ import annotations

import argparse
from pathlib import Path
from collections import deque
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from final.experiment.config import RESULTS_DIR, load_detectors, load_experiment, load_tuned
from final.experiment.continual import (ContinualConfig, ContinualLearner, DetectorConfig, DriftDetectors,
                                        DriftEvent, FeatureShiftWarning)
from final.experiment.data import Dataset, Design, Prepared, prepare
from final.experiment.metrics import diebold_mariano, holm
from final.experiment.models import model_params
from final.experiment.runner import pretrain

OUT = Path(__file__).resolve().parent / "results" / "p3_recent"   # lưu cạnh file (experiments/p3_trials)
DESIGN = "A"
MODELS = ("sgd", "pa", "arf", "sgbr")
SEEDS = (1, 2, 3, 4, 5)
RECENT = 2           # số mẫu gần nhất (ngoài mẫu mới) được ôn trong cửa sổ sau drift


class RecentReplayLearner(ContinualLearner):
    """P3 k = 0; trong ``boost_n`` phiên sau drift học t−2, t−1 (×1) rồi mẫu mới t (× ``boost_m``)."""

    def __init__(self, *args, recent: int = RECENT, **kwargs):
        super().__init__(*args, **kwargs)
        self.recent = deque(maxlen=max(recent, 1))
        self.n_recent = recent

    def learn(self, x: np.ndarray, y_scaled: float, y_raw: float, prediction_raw: float, step: int) -> None:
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

        boosting = self._boost_left > 0
        repeats = self.config.boost_m if boosting else 1
        self._boost_left = max(0, self._boost_left - 1)
        if boosting and self.n_recent:
            for old_x, old_y in self.recent:                 # t−2 rồi t−1
                self._train(old_x, old_y)
        for _ in range(repeats):
            self._train(x, y_scaled)
        for old_x, old_y in self.memory.sample(self.config.k, step):   # k = 0: rỗng (giữ để trùng P3 không replay)
            self._train(old_x, old_y)
        self.memory.add(x, y_scaled, step)
        if self.n_recent:
            self.recent.append((x, y_scaled))
        self.model.end_session()


def _prepared() -> tuple[dict, dict, Prepared]:
    config = load_experiment()
    return config, load_tuned(), prepare(Dataset.load(config), Design.from_config(DESIGN, config), config)


def run_p3(model: str, seed: int, recent: int) -> tuple[pd.DataFrame, np.ndarray, int]:
    """Chạy riêng P3 đúng vòng prequential của ``runner.run`` (phiên đề thi không học)."""
    config, tuned, p = _prepared()
    params = model_params(config["models"][model], tuned["models"][model])
    section = config["continual"]
    ks = section["feature_ks"]
    p3 = RecentReplayLearner(
        pretrain(model, params, p, p.pretrain_idx, seed).clone(),
        ContinualConfig.build(section, **{**tuned["continual"], "k": 0}),
        DriftDetectors(DetectorConfig.from_dict(load_detectors()), p.error_scale),
        FeatureShiftWarning(p.X[p.pretrain_idx], ks["window"], ks["every"], ks["alpha"], ks["min_ratio"]),
        np.random.default_rng(seed), recent=recent)
    p3.remember_pretrain(p.X[p.pretrain_idx], p.y_scaled[p.pretrain_idx], p.pretrain_idx)
    forecasts, pending = {}, None
    for t in p.online_idx:
        if pending is not None:
            p3.learn(p.X[pending], p.y_scaled[pending], p.y[pending], forecasts[pending], pending)
        forecasts[t] = p3.predict(p.X[t]) * p.sigma[t]
        pending = None if p.exam[t] else t
    events = pd.DataFrame({"timestamp": [p.dates[e.step] for e in p3.events],
                           "kinds": ["+".join(e.kinds) for e in p3.events]})
    return events, np.array([forecasts[t] for t in p.test_idx]), p3.n_train_calls


def job(args: tuple[str, int]) -> str:
    model, seed = args
    folder = OUT / model / f"seed{seed}"
    if (folder / "predictions.csv").exists():
        return f"bỏ qua {model}/seed{seed} (đã có)"
    events, forecast, calls = run_p3(model, seed, RECENT)
    _, _, p = _prepared()
    folder.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"y": p.y[p.test_idx], "p3": forecast},
                 index=pd.Index(p.dates[p.test_idx], name="timestamp")).to_csv(folder / "predictions.csv",
                                                                               float_format="%.10g")
    events.to_csv(folder / "drift_events.csv", index=False)
    return f"xong {model}/seed{seed}: {len(events)} lần drift, {calls} lời gọi train"


def check(model: str) -> str:
    """recent = 0 phải trùng biến thể P3 không replay đã lưu (seed 1)."""
    _, forecast, _ = run_p3(model, 1, 0)
    ref = pd.read_csv(RESULTS_DIR / "variants" / DESIGN / "p3_k0" / model / "seed1" / "predictions.csv",
                      index_col=0)["p3_k0"].to_numpy()
    return f"kiểm tra {model}: recent = 0 trùng P3 không replay đã lưu = {np.allclose(forecast, ref, rtol=1e-9, atol=1e-14)}"


def summarize() -> pd.DataFrame:
    rows, tests = [], []
    for model in MODELS:
        main = {s: pd.read_csv(RESULTS_DIR / DESIGN / model / f"seed{s}" / "predictions.csv", index_col=0) for s in SEEDS}
        k0 = {s: pd.read_csv(RESULTS_DIR / "variants" / DESIGN / "p3_k0" / model / f"seed{s}" / "predictions.csv",
                             index_col=0) for s in SEEDS}
        y = main[1]["y"].to_numpy()
        ref = {"P1": [main[s]["p1"] for s in SEEDS], "P2": [main[s]["p2"] for s in SEEDS],
               "P3": [main[s]["p3"] for s in SEEDS], "P3 không replay": [k0[s]["p3_k0"] for s in SEEDS]}
        ref = {n: [np.abs(y - np.asarray(f)) for f in v] for n, v in ref.items()}
        mine = [np.abs(y - pd.read_csv(OUT / model / f"seed{s}" / "predictions.csv", index_col=0)["p3"].to_numpy())
                for s in SEEDS]
        pooled = np.mean(mine, axis=0)
        drifts = [len(pd.read_csv(OUT / model / f"seed{s}" / "drift_events.csv")) for s in SEEDS]
        row = {"model": model, "MAE ôn 3 mẫu gần": pooled.mean() * 100,
               **{f"MAE {n}": np.mean(v, axis=0).mean() * 100 for n, v in ref.items()},
               "drifts (5 seed)": " ".join(map(str, drifts))}
        for name, v in ref.items():
            other = np.mean(v, axis=0)
            _, pvalue = diebold_mariano(pooled, other)
            row[f"vs {name} %"] = (pooled.mean() / other.mean() - 1) * 100
            row[f"p vs {name}"] = pvalue
            row[f"seed tốt hơn {name}"] = f"{sum(a.mean() < b.mean() for a, b in zip(mine, v))}/5"
            tests.append((model, name, pvalue))
        rows.append(row)
    table = pd.DataFrame(rows)
    adjusted = holm(pd.Series([t[-1] for t in tests])).sort_index().tolist()
    lookup = {t[:2]: a for t, a in zip(tests, adjusted)}
    for name in ("P1", "P2", "P3", "P3 không replay"):
        table[f"p vs {name} (Holm)"] = [lookup[(m, name)] for m in table["model"]]
    table.to_csv(OUT / "summary.csv", index=False, float_format="%.6g")
    return table


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    with ProcessPoolExecutor(args.workers) as pool:
        checks = list(pool.map(check, MODELS))
        for message in checks:
            print(message, flush=True)
        if not all(m.endswith("True") for m in checks):
            raise SystemExit("lớp mới lệch P3 không replay, dừng")
        for message in pool.map(job, [(m, s) for m in MODELS for s in SEEDS]):
            print(message, flush=True)
    pd.set_option("display.width", 320)
    pd.set_option("display.max_columns", 40)
    table = summarize()
    cols = ["model", "MAE ôn 3 mẫu gần", "MAE P1", "MAE P2", "MAE P3", "MAE P3 không replay", "vs P2 %",
            "p vs P2 (Holm)", "seed tốt hơn P2", "vs P3 không replay %", "p vs P3 không replay (Holm)",
            "seed tốt hơn P3 không replay", "vs P3 %", "p vs P3 (Holm)", "drifts (5 seed)"]
    print(table[cols].to_string(index=False))


if __name__ == "__main__":
    main()

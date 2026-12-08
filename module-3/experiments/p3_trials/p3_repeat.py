"""Thử nghiệm riêng: P3 không replay, chỉ đổi SỐ LẦN học mẫu mới — lúc bình thường và trong 50 phiên sau drift.

Bổ sung sau kết quả (quy tắc L10), chỉ để đối chiếu; KHÔNG đổi code, cấu hình hay kết quả của thí nghiệm chính.

Mọi thứ khác giữ như P3 chính: detector L0 (``detectors.yaml``), khởi động 200, nghỉ 50, đặt lại Polyak khi drift,
k = 0 (không ôn mẫu cũ), cửa sổ sau drift N = 50 phiên.

===========  ===========  =================  ==================================================================
Biến thể     Bình thường  50 phiên sau drift  Để làm gì
===========  ===========  =================  ==================================================================
``x2_x8``    ×2           ×8                 đề xuất cần thử
``x1_x8``    ×1           ×8                 tách riêng tác dụng của phản ứng mạnh khi drift
``x2_none``  ×2           (không phản ứng)   đối chứng: P2 học mỗi mẫu 2 lần (không detector, không reset)
===========  ===========  =================  ==================================================================

Với bước học rất nhỏ (η = 1e-4), học một mẫu r lần gần bằng học 1 lần với bước r·η, nên "×2 bình thường" về bản chất
là tăng bước học của P2 lên khoảng gấp đôi; ``x2_none`` tách đúng phần đó ra. Lưới tune của η (D3) là
{1e-3, 1e-4, 3e-4, 3e-3} và đã chọn 1e-4 trên 2007–2008.

Kiểm tra: (×1, ×2) phải tái tạo đúng biến thể "P3 không replay" đã lưu.

Kết quả: ``results/p3_repeat/<biến thể>/<model>/seed<s>/{predictions,drift_events}.csv``,
``results/p3_repeat/summary.csv``.

Đã chuyển vào ``module-3/experiments/p3_trials/`` (thử nghiệm, không thuộc code chính). Chạy từ ``module-3/``::

    python -m experiments.p3_trials.p3_repeat
"""

from __future__ import annotations

import argparse
from pathlib import Path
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

OUT = Path(__file__).resolve().parent / "results" / "p3_repeat"   # lưu cạnh file (experiments/p3_trials)
DESIGN = "A"
MODELS = ("sgd", "pa", "arf", "sgbr")
SEEDS = (1, 2, 3, 4, 5)
VARIANTS = {"x2_x8": (2, 8, True), "x1_x8": (1, 8, True), "x2_none": (2, 2, False)}   # (thường, sau drift, phản ứng)


class RepeatLearner(ContinualLearner):
    """P3 k = 0; học mẫu mới ``normal`` lần lúc bình thường, ``boost_m`` lần trong ``boost_n`` phiên sau drift."""

    def __init__(self, *args, normal: int = 1, **kwargs):
        super().__init__(*args, **kwargs)
        self.normal = int(normal)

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
        repeats = self.config.boost_m if self._boost_left > 0 else self.normal
        self._boost_left = max(0, self._boost_left - 1)
        for _ in range(repeats):
            self._train(x, y_scaled)
        for old_x, old_y in self.memory.sample(self.config.k, step):   # k = 0: rỗng
            self._train(old_x, old_y)
        self.memory.add(x, y_scaled, step)
        self.model.end_session()


def _prepared() -> tuple[dict, dict, Prepared]:
    config = load_experiment()
    return config, load_tuned(), prepare(Dataset.load(config), Design.from_config(DESIGN, config), config)


def run_p3(model: str, seed: int, normal: int, boost: int, respond: bool) -> tuple[pd.DataFrame, np.ndarray]:
    """Chạy riêng P3 đúng vòng prequential của ``runner.run`` (phiên đề thi không học)."""
    config, tuned, p = _prepared()
    params = model_params(config["models"][model], tuned["models"][model])
    section = config["continual"]
    ks = section["feature_ks"]
    p3 = RepeatLearner(
        pretrain(model, params, p, p.pretrain_idx, seed).clone(),
        ContinualConfig.build(section, **{**tuned["continual"], "k": 0, "boost_m": boost}, respond_to_drift=respond),
        DriftDetectors(DetectorConfig.from_dict(load_detectors()), p.error_scale),
        FeatureShiftWarning(p.X[p.pretrain_idx], ks["window"], ks["every"], ks["alpha"], ks["min_ratio"]),
        np.random.default_rng(seed), normal=normal)
    p3.remember_pretrain(p.X[p.pretrain_idx], p.y_scaled[p.pretrain_idx], p.pretrain_idx)
    forecasts, pending = {}, None
    for t in p.online_idx:
        if pending is not None:
            p3.learn(p.X[pending], p.y_scaled[pending], p.y[pending], forecasts[pending], pending)
        forecasts[t] = p3.predict(p.X[t]) * p.sigma[t]
        pending = None if p.exam[t] else t
    events = pd.DataFrame({"timestamp": [p.dates[e.step] for e in p3.events],
                           "kinds": ["+".join(e.kinds) for e in p3.events]})
    return events, np.array([forecasts[t] for t in p.test_idx])


def job(args: tuple[str, str, int]) -> str:
    variant, model, seed = args
    folder = OUT / variant / model / f"seed{seed}"
    if (folder / "predictions.csv").exists():
        return f"bỏ qua {variant}/{model}/seed{seed} (đã có)"
    events, forecast = run_p3(model, seed, *VARIANTS[variant])
    _, _, p = _prepared()
    folder.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"y": p.y[p.test_idx], "p3": forecast},
                 index=pd.Index(p.dates[p.test_idx], name="timestamp")).to_csv(folder / "predictions.csv",
                                                                               float_format="%.10g")
    events.to_csv(folder / "drift_events.csv", index=False)
    return f"xong {variant}/{model}/seed{seed}: {len(events)} lần drift"


def check(model: str) -> str:
    """(×1, ×2, có phản ứng) phải trùng biến thể P3 không replay đã lưu (seed 1)."""
    _, forecast = run_p3(model, 1, 1, 2, True)
    ref = pd.read_csv(RESULTS_DIR / "variants" / DESIGN / "p3_k0" / model / "seed1" / "predictions.csv",
                      index_col=0)["p3_k0"].to_numpy()
    return f"kiểm tra {model}: (×1, ×2) trùng P3 không replay đã lưu = {np.allclose(forecast, ref, rtol=1e-9, atol=1e-14)}"


def summarize() -> pd.DataFrame:
    rows, tests = [], []
    for model in MODELS:
        main = {s: pd.read_csv(RESULTS_DIR / DESIGN / model / f"seed{s}" / "predictions.csv", index_col=0) for s in SEEDS}
        k0 = {s: pd.read_csv(RESULTS_DIR / "variants" / DESIGN / "p3_k0" / model / f"seed{s}" / "predictions.csv",
                             index_col=0) for s in SEEDS}
        y = main[1]["y"].to_numpy()
        ref = {"P2": [main[s]["p2"] for s in SEEDS], "P3 không replay": [k0[s]["p3_k0"] for s in SEEDS]}
        ref = {n: [np.abs(y - np.asarray(f)) for f in v] for n, v in ref.items()}
        for variant in VARIANTS:
            mine = [np.abs(y - pd.read_csv(OUT / variant / model / f"seed{s}" / "predictions.csv",
                                           index_col=0)["p3"].to_numpy()) for s in SEEDS]
            pooled = np.mean(mine, axis=0)
            drifts = [len(pd.read_csv(OUT / variant / model / f"seed{s}" / "drift_events.csv")) for s in SEEDS]
            row = {"model": model, "variant": variant, "MAE": pooled.mean() * 100,
                   "MAE P2": np.mean(ref["P2"], axis=0).mean() * 100,
                   "MAE P3 không replay": np.mean(ref["P3 không replay"], axis=0).mean() * 100,
                   "drifts (5 seed)": " ".join(map(str, drifts))}
            for name, v in ref.items():
                other = np.mean(v, axis=0)
                _, pvalue = diebold_mariano(pooled, other)
                row[f"vs {name} %"] = (pooled.mean() / other.mean() - 1) * 100
                row[f"seed tốt hơn {name}"] = f"{sum(a.mean() < b.mean() for a, b in zip(mine, v))}/5"
                tests.append((model, variant, name, pvalue))
            rows.append(row)
    table = pd.DataFrame(rows)
    adjusted = holm(pd.Series([t[-1] for t in tests])).sort_index().tolist()
    raw = {t[:3]: t[-1] for t in tests}
    lookup = {t[:3]: a for t, a in zip(tests, adjusted)}
    for name in ("P2", "P3 không replay"):
        table[f"p vs {name}"] = [raw[(m, v, name)] for m, v in zip(table["model"], table["variant"])]
        table[f"p vs {name} (Holm)"] = [lookup[(m, v, name)] for m, v in zip(table["model"], table["variant"])]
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
        for message in pool.map(job, [(v, m, s) for v in VARIANTS for m in MODELS for s in SEEDS]):
            print(message, flush=True)
    pd.set_option("display.width", 320)
    pd.set_option("display.max_columns", 40)
    table = summarize()
    cols = ["model", "variant", "MAE", "MAE P2", "MAE P3 không replay", "vs P2 %", "p vs P2", "p vs P2 (Holm)",
            "seed tốt hơn P2", "vs P3 không replay %", "p vs P3 không replay", "p vs P3 không replay (Holm)",
            "seed tốt hơn P3 không replay", "drifts (5 seed)"]
    print(table[cols].to_string(index=False))


if __name__ == "__main__":
    main()

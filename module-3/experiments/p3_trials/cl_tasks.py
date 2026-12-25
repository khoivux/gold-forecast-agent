"""Thử nghiệm riêng: continual learning "thuần tuý" (theo task) với task = đoạn giữa hai lần drift P3 tự phát hiện.

Bổ sung sau kết quả (quy tắc L10), chỉ để đối chiếu; KHÔNG đổi code, cấu hình hay kết quả của thí nghiệm chính.

Khác P3 (online continual) ở đúng một chỗ: model **không học trong lúc triển khai**. Nó đứng yên suốt một task, chỉ
khi bộ phát hiện xác nhận drift (task vừa kết thúc) mới học cả task đó một lượt, rồi đứng yên dự báo task kế tiếp.

- Ranh giới task = các ngày trong ``drift_events.csv`` của lượt P3 chính cùng model, cùng seed. Phiên s mà P3 xác
  nhận drift khi học nó mở task mới. Nhãn của s biết ở phiên s + 1, nên task cũ được học xong trước khi dự báo
  phiên s + 1. Dùng cùng ranh giới cho cả có và không replay để chỉ replay là khác nhau.
- Task đầu = các phiên test trước drift đầu tiên; trước đó là pretrain (đoạn nhớ 0), như P3.
- Phiên đề thi D5 không ai học; chúng dùng để chấm ma trận task (quên).

===========  ===========================================  ================================================
Biến thể     Học một task                                  Cơ chế
===========  ===========================================  ================================================
``seq_k2``   theo thứ tự thời gian, 1 lượt                 đủ cơ chế P3: replay k = 2, đặt lại Polyak, học
                                                           mẫu mới m = 2 lần trong N = 50 phiên đầu task
``seq_k0``   như trên                                      như trên nhưng k = 0 (không replay)
``ep5_k2``   xáo trộn trong task, 5 epoch (CL kinh điển)  replay k = 2, đặt lại Polyak; bỏ "học m lần"
                                                           (5 epoch thay cho nó)
``ep5_k0``   như trên                                      như trên nhưng k = 0
===========  ===========================================  ================================================

``seq_k2`` gọi ``train`` đúng chuỗi mẫu như P3 online, chỉ khác lúc gọi. Vì vậy model sau mỗi task trùng model P3
ngay trước phiên drift, và ma trận quên của ``seq_*`` cũng chính là của P3 online trên cùng các task.

Kiểm tra (seed 1, từng model):
1. P3 chạy lại với drift ép đúng các ngày đã lưu phải tái tạo đúng dự báo P3 chính.
2. Model cuối của ``seq_k2`` phải dự báo trùng model cuối của P3 đó.

Kết quả: ``results/cl_tasks/<biến thể>/<model>/seed<s>/{predictions.csv, task_matrix.csv, tasks.json}``,
``results/cl_tasks/summary.csv``.

Chạy từ ``module-3/``::

    python -m experiments.p3_trials.cl_tasks
    python -m experiments.p3_trials.cl_tasks --summary
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from final.experiment.config import RESULTS_DIR, load_experiment, load_tuned
from final.experiment.continual import ContinualConfig, ContinualLearner, FeatureShiftWarning, ReplayMemory
from final.experiment.data import Dataset, Design, Prepared, prepare
from final.experiment.metrics import diebold_mariano, holm
from final.experiment.models import Model, model_params
from final.experiment.runner import pretrain

OUT = Path(__file__).resolve().parent / "results" / "cl_tasks"   # lưu cạnh file (experiments/p3_trials)
DESIGN = "A"
MODELS = ("sgd", "pa", "arf", "sgbr")
SEEDS = (1, 2, 3, 4, 5)
VARIANTS = {"seq_k2": ("seq", 1, 2), "seq_k0": ("seq", 1, 0),
            "ep5_k2": ("shuffle", 5, 2), "ep5_k0": ("shuffle", 5, 0)}   # (cách học task, số epoch, k)


class FixedDrift:
    """Bộ "phát hiện" báo drift đúng các phiên cho trước (để chạy lại P3 với ranh giới đã lưu)."""

    def __init__(self, steps: np.ndarray):
        self.steps = {int(s) for s in steps}

    def reset(self) -> None:
        """Không có trạng thái."""

    def update(self, abs_error: float, ret: float, ret_scaled: float, step: int | None = None) -> list[str]:
        return ["p3"] if step in self.steps else []


def _prepared() -> tuple[dict, dict, Prepared]:
    config = load_experiment()
    return config, load_tuned(), prepare(Dataset.load(config), Design.from_config(DESIGN, config), config)


def drift_steps(p: Prepared, model: str, seed: int) -> np.ndarray:
    """Vị trí các phiên P3 chính xác nhận drift (cùng model, cùng seed)."""
    events = pd.read_csv(RESULTS_DIR / DESIGN / model / f"seed{seed}" / "drift_events.csv", parse_dates=["timestamp"])
    steps = p.dates.get_indexer(events["timestamp"])
    assert (steps >= 0).all()
    return np.sort(steps)


def run_online_p3(model: str, seed: int) -> tuple[np.ndarray, Model]:
    """P3 chính với drift ép đúng các ngày đã lưu: dự báo test và model cuối."""
    config, tuned, p = _prepared()
    params = model_params(config["models"][model], tuned["models"][model])
    section = config["continual"]
    ks = section["feature_ks"]
    p3 = ContinualLearner(
        pretrain(model, params, p, p.pretrain_idx, seed).clone(),
        ContinualConfig.build(section, **tuned["continual"]), FixedDrift(drift_steps(p, model, seed)),
        FeatureShiftWarning(p.X[p.pretrain_idx], ks["window"], ks["every"], ks["alpha"], ks["min_ratio"]),
        np.random.default_rng(seed))
    p3.remember_pretrain(p.X[p.pretrain_idx], p.y_scaled[p.pretrain_idx], p.pretrain_idx)
    forecasts, pending = {}, None
    for t in p.online_idx:
        if pending is not None:
            p3.learn(p.X[pending], p.y_scaled[pending], p.y[pending], forecasts[pending], pending)
        forecasts[t] = p3.predict(p.X[t]) * p.sigma[t]
        pending = None if p.exam[t] else t
    if pending is not None:
        p3.learn(p.X[pending], p.y_scaled[pending], p.y[pending], forecasts[pending], pending)
    assert [e.step for e in p3.events] == drift_steps(p, model, seed).tolist()
    return np.array([forecasts[t] for t in p.test_idx]), p3.model


def run_cl(model: str, seed: int, mode: str, epochs: int, k: int) -> dict:
    """CL theo task: đứng yên trong task, học cả task khi drift được xác nhận."""
    config, tuned, p = _prepared()
    params = model_params(config["models"][model], tuned["models"][model])
    c = ContinualConfig.build(config["continual"], **{**tuned["continual"], "k": k})
    net = pretrain(model, params, p, p.pretrain_idx, seed).clone()
    memory = ReplayMemory(c.quota, c.decay, c.floor, np.random.default_rng(seed))
    for x, target, step in zip(p.X[p.pretrain_idx], p.y_scaled[p.pretrain_idx], p.pretrain_idx):
        memory.add(x, float(target), int(step))
    memory.open_segment()
    shuffler = np.random.default_rng(10_000 + seed)

    online = p.online_idx
    boundaries = drift_steps(p, model, seed)
    learnable = online[~p.exam[online]]
    tasks = np.split(learnable, np.searchsorted(learnable, boundaries))
    starts = [int(online[0]), *boundaries.tolist()]

    def train_task(i: int) -> None:
        sessions = tasks[i]
        if i > 0:                                    # P3: drift → đặt lại Polyak
            net.reset_average()
        for epoch in range(epochs):
            order = sessions if mode == "seq" else shuffler.permutation(sessions)
            for n, t in enumerate(order):
                repeats = c.boost_m if (mode == "seq" and i > 0 and n < c.boost_n) else 1
                for _ in range(repeats):
                    net.train(p.X[t], p.y_scaled[t])
                for old_x, old_y in memory.sample(c.k, int(t)):
                    net.train(old_x, old_y)
                if epoch == 0:
                    memory.add(p.X[t], p.y_scaled[t], int(t))
                net.end_session()
        memory.open_segment()

    snapshots: list[Model] = []
    forecasts, done = {}, 0
    for t in online:
        while done < len(boundaries) and t > boundaries[done]:   # nhãn của phiên drift đã biết → học task vừa hết
            train_task(done)
            snapshots.append(net.clone())
            done += 1
        forecasts[t] = net.predict(p.X[t]) * p.sigma[t]
    while done < len(tasks):                                  # task cuối: học nốt để chấm ma trận quên
        train_task(done)
        snapshots.append(net.clone())
        done += 1

    ends = [*starts[1:], int(online[-1]) + 1]
    exams = [online[(online >= a) & (online < b) & p.exam[online]] for a, b in zip(starts, ends)]
    matrix = np.array([[np.mean(np.abs(p.y[e] - np.array([s.predict(p.X[t]) for t in e]) * p.sigma[e])) * 100
                        if e.size else np.nan for e in exams] for s in snapshots])
    return {"forecast": np.array([forecasts[t] for t in p.test_idx]), "matrix": matrix, "model": net,
            "tasks": [{"start": str(p.dates[a].date()), "sessions_learned": int(len(s)), "exams": int(len(e))}
                      for a, s, e in zip(starts, tasks, exams)]}


def check(model: str) -> str:
    """Hai kiểm tra ở seed 1 (xem docstring)."""
    _, _, p = _prepared()
    online_forecast, p3_model = run_online_p3(model, 1)
    ref = pd.read_csv(RESULTS_DIR / DESIGN / model / "seed1" / "predictions.csv", index_col=0)["p3"].to_numpy()
    same_p3 = np.allclose(online_forecast, ref, rtol=1e-9, atol=1e-14)
    cl = run_cl(model, 1, "seq", 1, 2)["model"]
    X = p.X[p.test_idx]
    same_end = np.allclose([cl.predict(x) for x in X], [p3_model.predict(x) for x in X], rtol=1e-9, atol=1e-14)
    return f"kiểm tra {model}: P3 ép drift trùng P3 chính = {same_p3}; seq_k2 cuối trùng P3 cuối = {same_end} -> {same_p3 and same_end}"


def job(args: tuple[str, str, int]) -> str:
    variant, model, seed = args
    folder = OUT / variant / model / f"seed{seed}"
    if (folder / "predictions.csv").exists():
        return f"bỏ qua {variant}/{model}/seed{seed} (đã có)"
    out = run_cl(model, seed, *VARIANTS[variant])
    _, _, p = _prepared()
    folder.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"y": p.y[p.test_idx], "cl": out["forecast"]},
                 index=pd.Index(p.dates[p.test_idx], name="timestamp")).to_csv(folder / "predictions.csv",
                                                                               float_format="%.10g")
    pd.DataFrame(out["matrix"]).to_csv(folder / "task_matrix.csv", index=False, float_format="%.6g")
    (folder / "tasks.json").write_text(json.dumps(out["tasks"], ensure_ascii=False, indent=1), encoding="utf-8")
    return f"xong {variant}/{model}/seed{seed}: {len(out['tasks'])} task"


def matrix_stats(m: np.ndarray) -> tuple[float, float, float]:
    """ACC = MAE trung bình hàng cuối; BWT = trung bình (MAE cuối − MAE ngay sau khi học task j), > 0 là quên;
    FWD = MAE trung bình trên task kế tiếp trước khi học nó (dự báo thật)."""
    n = len(m)
    acc = np.nanmean(m[-1])
    bwt = np.nanmean([m[-1, j] - m[j, j] for j in range(n - 1)]) if n > 1 else np.nan
    fwd = np.nanmean([m[j - 1, j] for j in range(1, n)]) if n > 1 else np.nan
    return acc, bwt, fwd


def summarize() -> pd.DataFrame:
    rows, tests = [], []
    for model in MODELS:
        main = {s: pd.read_csv(RESULTS_DIR / DESIGN / model / f"seed{s}" / "predictions.csv", index_col=0) for s in SEEDS}
        k0 = {s: pd.read_csv(RESULTS_DIR / "variants" / DESIGN / "p3_k0" / model / f"seed{s}" / "predictions.csv",
                             index_col=0) for s in SEEDS}
        retrain = pd.read_csv(RESULTS_DIR / DESIGN / model / "seed1" / "p1_retrain.csv", index_col=0)   # chỉ seed 1
        y = main[1]["y"].to_numpy()
        ref = {"P1": [main[s]["p1"] for s in SEEDS],
               "P2": [main[s]["p2"] for s in SEEDS], "P3": [main[s]["p3"] for s in SEEDS],
               "P3 không replay": [k0[s]["p3_k0"] for s in SEEDS]}
        ref = {n: [np.abs(y - np.asarray(f)) for f in v] for n, v in ref.items()}
        for variant in VARIANTS:
            folder = {s: OUT / variant / model / f"seed{s}" for s in SEEDS}
            mine = [np.abs(y - pd.read_csv(folder[s] / "predictions.csv", index_col=0)["cl"].to_numpy())
                    for s in SEEDS]
            stats = np.array([matrix_stats(pd.read_csv(folder[s] / "task_matrix.csv").to_numpy()) for s in SEEDS])
            pooled = np.mean(mine, axis=0)
            row = {"model": model, "variant": variant, "MAE": pooled.mean() * 100,
                   **{f"MAE {n}": np.mean(v, axis=0).mean() * 100 for n, v in ref.items()},
                   "MAE P1 train lại 63 (seed 1)": np.abs(y - retrain["p1_retrain"].to_numpy()).mean() * 100,
                   "ACC task": np.nanmean(stats[:, 0]), "BWT (quên)": np.nanmean(stats[:, 1]),
                   "FWD (task kế)": np.nanmean(stats[:, 2]),
                   "số task": " ".join(str(len(json.loads((folder[s] / "tasks.json").read_text(encoding="utf-8"))))
                                       for s in SEEDS)}
            for name, v in ref.items():
                other = np.mean(v, axis=0)
                _, pvalue = diebold_mariano(pooled, other)
                row[f"vs {name} %"] = (pooled.mean() / other.mean() - 1) * 100
                row[f"seed tốt hơn {name}"] = f"{sum(a.mean() < b.mean() for a, b in zip(mine, v))}/5"
                tests.append((model, variant, name, pvalue))
            rows.append(row)
    table = pd.DataFrame(rows)
    adjusted = holm(pd.Series([t[-1] for t in tests])).sort_index().tolist()
    lookup = {t[:3]: a for t, a in zip(tests, adjusted)}
    for name in ("P1", "P2", "P3", "P3 không replay"):
        table[f"p vs {name} (Holm)"] = [lookup[(m, v, name)] for m, v in zip(table["model"], table["variant"])]
    table.to_csv(OUT / "summary.csv", index=False, float_format="%.6g")
    return table


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--summary", action="store_true", help="chỉ tổng hợp")
    args = parser.parse_args()
    if not args.summary:
        with ProcessPoolExecutor(args.workers) as pool:
            checks = list(pool.map(check, MODELS))
            for message in checks:
                print(message, flush=True)
            if not all(m.endswith("True") for m in checks):
                raise SystemExit("vòng CL lệch P3, dừng")
            for message in pool.map(job, [(v, m, s) for v in VARIANTS for m in MODELS for s in SEEDS]):
                print(message, flush=True)
    pd.set_option("display.width", 320)
    pd.set_option("display.max_columns", 60)
    table = summarize()
    print(table.to_string(index=False, float_format=lambda v: f"{v:.4f}"))


if __name__ == "__main__":
    main()

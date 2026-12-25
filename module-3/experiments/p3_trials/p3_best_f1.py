"""Thử nghiệm riêng: P3 với bộ tham số detector "best_f1" — bộ báo drift sát 7 ranh giới D8 nhất (F1 cao nhất).

Bổ sung sau kết quả (quy tắc L10), chỉ để đối chiếu; KHÔNG đổi code, cấu hình hay kết quả của thí nghiệm chính.
Bộ tham số được chọn bằng cách dò 384 cấu hình trên M-SGD, thiết kế A, seed 1 (cố ý "tune theo đáp án" D8):
clock ADWIN ∈ {32, 16, 4} × δ ADWIN ∈ {0,05; 0,2; 0,5; 0,9} × λ Page-Hinkley kênh lỗi ∈ {25, 10, 6, 3} × λ Page-Hinkley
kênh trung bình ∈ {40, 15, 10, 5} × thời gian nghỉ ∈ {50, 20}; xếp theo F1 so với D8, rồi trễ trung vị, rồi số lần báo.
Kết quả dò lúc đó: F1 cao nhất 0,444 (bộ dưới đây); không cấu hình nào bắt được ranh giới chế độ 4; muốn trúng 6/7 phải
báo 53 lần (46 lần lạc). File này chỉ giữ bộ tốt nhất, không giữ lưới.

Khác P3 chính (L0) ở đúng các tham số detector:

==================  ====  =======
Tham số             L0    best_f1
==================  ====  =======
clock ADWIN (MOA)   32    4
δ ADWIN             0,05  0,2
λ PH kênh lỗi       25    3
λ PH kênh trung bình 40   10
thời gian nghỉ      50    50
==================  ====  =======

Clock là số phần tử giữa hai lần ADWIN của MOA tìm điểm cắt (MOA cố định 32, không có trong ``detectors.yaml``); ở đây
đặt qua reflection của JPype trên đối tượng ADWIN bên trong ``ADWINChangeDetector``.

Chấm so với D8: trúng ranh giới nếu có lần báo trong 60 phiên sau ngày đầu chế độ; độ chính xác = lần báo trúng / số
lần báo; độ phủ = ranh giới trúng / 7; trễ = số phiên giao dịch từ ngày đầu chế độ tới lần báo đầu tiên.

Kết quả: ``results/p3_best_f1/<k>/<model>/seed<s>/{predictions,drift_events}.csv`` (k2 = có replay, k0 = bỏ replay),
``results/p3_best_f1/summary.csv``, ``results/p3_best_f1/regimes_vs_detected_best_f1.png``.

Đã chuyển vào ``module-3/experiments/p3_trials/`` (thử nghiệm, không thuộc code chính). Chạy từ ``module-3/``::

    python -m experiments.p3_trials.p3_best_f1                    # M-SGD seed 1 (k = 2 và k = 0) + 4 model × 5 seed k = 0
"""

from __future__ import annotations

import argparse
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from final.experiment.config import RESULTS_DIR, load_experiment, load_tuned
from final.experiment.continual import (ContinualConfig, ContinualLearner, DetectorConfig, DriftDetectors,
                                        FeatureShiftWarning)
from final.experiment.data import Dataset, Design, Prepared, prepare
from final.experiment.metrics import diebold_mariano, holm
from final.experiment.models import model_params
from final.experiment.runner import pretrain

OUT = Path(__file__).resolve().parent / "results" / "p3_best_f1"   # lưu cạnh file (experiments/p3_trials)
DESIGN = "A"
MODELS = ("sgd", "pa", "arf", "sgbr")
SEEDS = (1, 2, 3, 4, 5)
WINDOW = 60
BEST = {"clock": 4, "adwin_delta": 0.2, "error_lambda": 3, "mean_lambda": 10, "cooldown": 50}
L0 = {"clock": 32, "adwin_delta": 0.05, "error_lambda": 25, "mean_lambda": 40, "cooldown": 50}


def detector_dict(c: dict) -> dict:
    """Ngưỡng theo cấu trúc ``detectors.yaml``; δ Page-Hinkley và clip giữ như bản chính."""
    return {"error": {"adwin_delta": c["adwin_delta"], "ph_delta": 0.005, "ph_threshold": c["error_lambda"]},
            "mean": {"ph_delta": 0.05, "ph_threshold": c["mean_lambda"], "clip": 5.0},
            "volatility": {"adwin_delta": c["adwin_delta"]}}


class ClockedDetectors(DriftDetectors):
    """``DriftDetectors`` của bản chính, đặt clock của hai ADWIN (lỗi, biến động) mỗi lần tạo mới."""

    def __init__(self, config: DetectorConfig, error_scale: float, clock: int):
        self.clock = clock
        super().__init__(config, error_scale)

    def reset(self) -> None:
        super().reset()
        for detector in (self.error_adwin, self.vol_adwin):
            field = detector.moa_detector.getClass().getDeclaredField("adwin")
            field.setAccessible(True)
            field.get(detector.moa_detector).setClock(self.clock)


def _prepared() -> tuple[dict, dict, Prepared]:
    config = load_experiment()
    return config, load_tuned(), prepare(Dataset.load(config), Design.from_config(DESIGN, config), config)


def run_p3(model: str, seed: int, combo: dict, k: int | None = None) -> tuple[pd.DataFrame, np.ndarray]:
    """Chạy riêng P3 đúng vòng prequential của ``runner.run`` (học phiên vừa có nhãn rồi dự báo; đề thi không học)."""
    config, tuned, p = _prepared()
    params = model_params(config["models"][model], tuned["models"][model])
    section = {**config["continual"], "cooldown": combo["cooldown"]}
    ks = section["feature_ks"]
    knm = {**tuned["continual"], **({} if k is None else {"k": k})}
    p3 = ContinualLearner(
        pretrain(model, params, p, p.pretrain_idx, seed).clone(), ContinualConfig.build(section, **knm),
        ClockedDetectors(DetectorConfig.from_dict(detector_dict(combo)), p.error_scale, combo["clock"]),
        FeatureShiftWarning(p.X[p.pretrain_idx], ks["window"], ks["every"], ks["alpha"], ks["min_ratio"]),
        np.random.default_rng(seed))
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


def job(args: tuple) -> str:
    """Một lượt (nhãn k, model, seed, bộ tham số, k) ghi ra đĩa."""
    label, model, seed, combo, k = args
    folder = OUT / label / model / f"seed{seed}"
    if (folder / "predictions.csv").exists():
        return f"bỏ qua {label}/{model}/seed{seed} (đã có)"
    events, forecast = run_p3(model, seed, combo, k)
    _, _, p = _prepared()
    folder.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"y": p.y[p.test_idx], "p3": forecast},
                 index=pd.Index(p.dates[p.test_idx], name="timestamp")).to_csv(folder / "predictions.csv",
                                                                               float_format="%.10g")
    events.to_csv(folder / "drift_events.csv", index=False)
    return f"xong {label}/{model}/seed{seed}: {len(events)} lần drift"


def d8_match(p: Prepared, config: dict, timestamps) -> tuple[dict, dict]:
    """Trễ tới từng ranh giới D8 (2–8) và các thước đo so với D8."""
    position = {d: i for i, d in enumerate(p.dates)}
    hits = [position[pd.Timestamp(t)] for t in timestamps]
    matched, lags = set(), {}
    for r in config["regimes"][1:]:
        start = int(p.dates.searchsorted(pd.Timestamp(r["start"])))
        inside = [h for h in hits if 0 <= h - start < WINDOW]
        lags[r["id"]] = inside[0] - start if inside else None
        matched.update(inside)
    found = [v for v in lags.values() if v is not None]
    n, false = len(hits), sum(h not in matched for h in hits)
    precision = (n - false) / n if n else 0.0
    recall = len(found) / 7
    return lags, {"drifts": n, "hits": len(found), "false": false, "precision": precision, "recall": recall,
                  "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
                  "median_lag": float(np.median(found)) if found else np.nan}


def summarize() -> pd.DataFrame:
    config, _, p = _prepared()
    rows, tests = [], []
    for model in MODELS:
        main = {s: pd.read_csv(RESULTS_DIR / DESIGN / model / f"seed{s}" / "predictions.csv", index_col=0)
                for s in SEEDS}
        k0_main = {s: pd.read_csv(RESULTS_DIR / "variants" / DESIGN / "p3_k0" / model / f"seed{s}" / "predictions.csv",
                                  index_col=0) for s in SEEDS}
        y = main[1]["y"].to_numpy()
        ref = {"P1": [main[s]["p1"] for s in SEEDS], "P2": [main[s]["p2"] for s in SEEDS],
               "P3": [main[s]["p3"] for s in SEEDS], "P3 không replay": [k0_main[s]["p3_k0"] for s in SEEDS]}
        ref = {n: [np.abs(y - np.asarray(f)) for f in v] for n, v in ref.items()}
        for label in ("k2", "k0"):
            folders = [OUT / label / model / f"seed{s}" for s in SEEDS]
            if not all((f / "predictions.csv").exists() for f in folders):
                continue
            mine = [np.abs(y - pd.read_csv(f / "predictions.csv", index_col=0)["p3"].to_numpy()) for f in folders]
            pooled = np.mean(mine, axis=0)
            match = pd.DataFrame([d8_match(p, config, pd.read_csv(f / "drift_events.csv")["timestamp"])[1]
                                  for f in folders]).mean()
            row = {"model": model, "best_f1": "có replay (k=2)" if label == "k2" else "không replay (k=0)",
                   "MAE": pooled.mean() * 100, **{f"MAE {n}": np.mean(v, axis=0).mean() * 100 for n, v in ref.items()},
                   **{k: round(v, 3) for k, v in match.items()}}
            for name, v in ref.items():
                other = np.mean(v, axis=0)
                _, pvalue = diebold_mariano(pooled, other)
                row[f"vs {name} %"] = (pooled.mean() / other.mean() - 1) * 100
                row[f"p vs {name}"] = pvalue
                row[f"seed tốt hơn {name}"] = f"{sum(a.mean() < b.mean() for a, b in zip(mine, v))}/5"
                tests.append((model, label, name, pvalue))
            rows.append(row)
    table = pd.DataFrame(rows)
    adjusted = holm(pd.Series([t[-1] for t in tests])).sort_index().tolist()
    lookup = {t[:3]: a for t, a in zip(tests, adjusted)}
    for name in ("P1", "P2", "P3", "P3 không replay"):
        table[f"p vs {name} (Holm)"] = [lookup[(m, "k2" if b.startswith("có") else "k0", name)]
                                        for m, b in zip(table["model"], table["best_f1"])]
    table.to_csv(OUT / "summary.csv", index=False, float_format="%.6g")
    return table


def plot() -> None:
    """Ảnh 2 tầng: giá vàng và biến động 20 phiên, ranh giới D8, lần báo của best_f1 (M-SGD seed 1) và của L0."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    from final.data_pipeline.snapshot import load_snapshot

    config, _, p = _prepared()
    gold, feat, _ = load_snapshot(config["data"]["snapshot"])
    gold = gold.loc["2009-01-01":, "gold_price"]
    vol = feat.loc["2009-01-01":, "vol_20"] * 100
    regimes = [(r["id"], pd.Timestamp(r["start"]), pd.Timestamp(r["end"]) if r["end"] else vol.index[-1])
               for r in config["regimes"]]
    new = pd.read_csv(OUT / "k2" / "sgd" / "seed1" / "drift_events.csv", parse_dates=["timestamp"])
    old = pd.read_csv(RESULTS_DIR / DESIGN / "sgd" / "seed1" / "drift_events.csv", parse_dates=["timestamp"])
    lag, m = d8_match(p, config, new["timestamp"])
    _, m_old = d8_match(p, config, old["timestamp"])
    median = vol.median()

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(13, 8.4), sharex=True)
    for ax in (ax1, ax2):
        for i, (_, a, b) in enumerate(regimes):
            ax.axvspan(a, b, color="#f1f3f5" if i % 2 == 0 else "white", zorder=0)
            ax.axvline(a, color="#1f3b73", lw=1.3, ls="--", zorder=2)
        for t in old["timestamp"]:
            ax.axvline(t, color="#adb5bd", lw=2.2, zorder=2.5)
        for t in new["timestamp"]:
            ax.axvline(t, color="#e8590c", lw=1.6, zorder=3)
    ax1.plot(gold.index, gold, color="#343a40", lw=1)
    ax1.set_yscale("log")
    ax1.set_yticks([1000, 1500, 2000, 3000, 4000, 5000])
    ax1.set_yticklabels(["1.000", "1.500", "2.000", "3.000", "4.000", "5.000"])
    ax1.set_ylabel("Giá vàng\n(USD/oz, thang log)")
    for j, a, b in regimes:
        ax1.text(a + (b - a) / 2, 0.965, str(j), transform=ax1.get_xaxis_transform(), ha="center", va="top",
                 fontsize=11, fontweight="bold", color="#1f3b73")
        if j > 1:
            ax1.text(a, 0.06, " trễ " + (f"{lag[j]}" if lag[j] is not None else "—"), transform=ax1.get_xaxis_transform(),
                     fontsize=8, color="#e8590c", rotation=90, va="bottom")
    ax2.plot(vol.index, vol, color="#1971c2", lw=0.9)
    ax2.axhline(median, color="black", lw=1)
    ax2.set_ylabel("Biến động 20 phiên\n(%/ngày)")
    ax2.set_ylim(0, vol.max() * 1.08)
    title = (f"best_f1: {m['drifts']} lần drift, trúng {m['hits']}/7 ranh giới, trễ trung vị {m['median_lag']:.0f} "
             f"phiên, {m['false']} báo động lạc   |   bản chính L0: {m_old['drifts']} lần, trúng {m_old['hits']}/7, "
             f"trễ trung vị {m_old['median_lag']:.0f} phiên")
    handles = [Line2D([], [], color="#1f3b73", ls="--", lw=1.3, label="Ranh giới 8 chế độ D8 (đặt tay)"),
               Line2D([], [], color="#e8590c", lw=1.6, label="P3 tự phát hiện drift, best_f1"),
               Line2D([], [], color="#adb5bd", lw=2.2, label="P3 bản chính (L0)"),
               Line2D([], [], color="black", lw=1, label=f"Trung vị biến động: {median:.2f}%/ngày".replace(".", ","))]
    fig.legend(handles=handles, loc="upper center", ncol=4, frameon=False, fontsize=9.5, bbox_to_anchor=(0.5, 0.995))
    fig.text(0.5, 0.945, title, ha="center", fontsize=10)
    fig.text(0.01, 0.01, f"M-SGD, thiết kế A, seed 1. Trễ = số phiên từ ngày đầu chế độ tới lần drift đầu tiên trong "
             f"{WINDOW} phiên (— = không phát hiện). Bổ sung sau kết quả, chỉ để đối chiếu.", fontsize=8, color="#495057")
    fig.tight_layout(rect=(0, 0.03, 1, 0.935))
    fig.savefig(OUT / "regimes_vs_detected_best_f1.png", dpi=160)
    print("đã vẽ", OUT / "regimes_vs_detected_best_f1.png")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    # kiểm tra: bộ L0 qua đúng đường code này phải tái tạo P3 chính (M-SGD, seed 1)
    _, check = run_p3("sgd", 1, L0)
    ref = pd.read_csv(RESULTS_DIR / DESIGN / "sgd" / "seed1" / "predictions.csv", index_col=0)["p3"].to_numpy()
    same = np.allclose(check, ref, rtol=1e-9, atol=1e-14)
    print(f"kiểm tra: bộ L0 qua file này tái tạo đúng P3 chính = {same}", flush=True)
    if not same:
        raise SystemExit("lệch P3 chính, dừng")
    jobs = [(label, m, s, BEST, k) for label, k in (("k2", None), ("k0", 0)) for m in MODELS for s in SEEDS]
    with ProcessPoolExecutor(args.workers) as pool:
        for message in pool.map(job, jobs):
            print(message, flush=True)
    pd.set_option("display.width", 320)
    pd.set_option("display.max_columns", 50)
    table = summarize()
    cols = ["model", "best_f1", "MAE", "MAE P1", "MAE P2", "MAE P3", "MAE P3 không replay", "vs P2 %",
            "p vs P2 (Holm)", "vs P3 %", "p vs P3 (Holm)", "vs P3 không replay %", "p vs P3 không replay (Holm)",
            "drifts", "hits", "false", "precision", "recall", "f1", "median_lag"]
    print(table[cols].to_string(index=False))
    print("best_f1 M-SGD seed 1:", " ".join(pd.read_csv(OUT / "k2" / "sgd" / "seed1" / "drift_events.csv")["timestamp"]))
    plot()


if __name__ == "__main__":
    main()

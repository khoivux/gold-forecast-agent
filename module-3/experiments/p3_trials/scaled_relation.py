"""Thử nghiệm riêng: kênh relation của P3 đo trên sai số ĐÃ CHUẨN HOÁ |z − ẑ| (z = y/σ20) thay vì |y − ŷ|.

Bổ sung sau kết quả (quy tắc L10), chỉ để đối chiếu; KHÔNG đổi code, cấu hình hay kết quả của thí nghiệm chính.

Vì sao: kênh relation đặt ra để bắt drift của P(Y|X), nhưng bản chính đưa vào ADWIN / Page-Hinkley sai số thang gốc
|e| = |y − ŷ| = σ20 · |z − ẑ|. Khi biến động (P(Y)) tăng, |e| tăng theo σ20 dù quan hệ X → z không đổi, nên kênh
relation thực chất bắt cả drift biến động. Model học chính nhãn z, nên sai số đúng nghĩa của model là |z − ẑ|.

Biến thể (mọi thứ khác giữ như P3 chính: ngưỡng detector L0, k / m / N, khởi động 200, nghỉ 50):

==========  ========================================================================================
``goc``     như bản chính: relation trên |e|/thang_e, cộng kênh mean và volatility (phải trùng P3 chính)
``z_all``   relation trên |z − ẑ|/thang_z, giữ kênh mean và volatility
``z_only``  CHỈ relation trên |z − ẑ|/thang_z — detector P(Y|X) thuần (bỏ hai kênh đo P(Y))
``raw_only`` CHỈ relation trên |e|/thang_e — để so: relation thang gốc tự nó bắt những gì
==========  ========================================================================================

thang_e = 3 × độ lệch chuẩn nhãn gốc trên đoạn pretrain (như bản chính); thang_z = 3 × độ lệch chuẩn của z trên đoạn
pretrain (cùng cách dựng). Cả hai đều cắt ở 1 vì ADWIN cần dòng bị chặn.

Kết quả: ``results/scaled_relation/<biến thể>/<model>/seed<s>/{predictions,drift_events}.csv``,
``results/scaled_relation/summary.csv``, ``results/scaled_relation/errors_raw_vs_scaled.png``.

Đã chuyển vào ``module-3/experiments/p3_trials/`` (thử nghiệm, không thuộc code chính). Chạy từ ``module-3/``::

    python -m experiments.p3_trials.scaled_relation                 # 4 model × 5 seed × 3 biến thể + kiểm tra ``goc``
    python -m experiments.p3_trials.scaled_relation --summary       # chỉ tổng hợp + vẽ
"""

from __future__ import annotations

import argparse
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from final.experiment.config import RESULTS_DIR, load_detectors, load_experiment, load_tuned
from final.experiment.continual import (ContinualConfig, ContinualLearner, DetectorConfig, DriftDetectors,
                                        FeatureShiftWarning)
from final.experiment.data import Dataset, Design, Prepared, prepare
from final.experiment.metrics import diebold_mariano, holm
from final.experiment.models import model_params
from final.experiment.runner import pretrain

OUT = Path(__file__).resolve().parent / "results" / "scaled_relation"   # lưu cạnh file (experiments/p3_trials)
DESIGN = "A"
MODELS = ("sgd", "pa", "arf", "sgbr")
SEEDS = (1, 2, 3, 4, 5)
VARIANTS = {"goc": ("raw", ("relation", "mean", "volatility")),
            "z_all": ("z", ("relation", "mean", "volatility")),
            "z_only": ("z", ("relation",)),
            "raw_only": ("raw", ("relation",))}
WINDOW = 60          # trúng ranh giới D8 nếu báo trong 60 phiên sau ngày đầu chế độ (bằng event_hit_window)


class ScaledDetectors(DriftDetectors):
    """Như ``DriftDetectors`` của bản chính, nhưng chọn thang sai số cho kênh relation và chọn kênh được báo."""

    def __init__(self, config: DetectorConfig, error_scale: float, sigma: np.ndarray, z_scale: float,
                 relation: str, channels: tuple[str, ...]):
        self.sigma, self.z_scale, self.relation, self.channels = sigma, float(z_scale), relation, set(channels)
        super().__init__(config, error_scale)

    def update(self, abs_error: float, ret: float, ret_scaled: float, step: int | None = None) -> list[str]:
        if self.relation == "z":
            error = min(abs_error / self.sigma[step] / self.z_scale, 1.0)     # |z − ẑ| / thang_z
        else:
            error = min(abs_error / self.error_scale, 1.0)                  # đúng như bản chính
        vol = min(abs(ret) / self.error_scale, 1.0)
        z = float(np.clip(ret_scaled, -self.config.mean_clip, self.config.mean_clip))
        for detector, value in ((self.error_adwin, error), (self.error_ph, error),
                                (self.mean_up, z), (self.mean_down, -z), (self.vol_adwin, vol)):
            detector.add_element(value)
        kinds = []
        if "relation" in self.channels and (self.error_adwin.detected_change() or self.error_ph.detected_change()):
            kinds.append("relation")
        if "mean" in self.channels and (self.mean_up.detected_change() or self.mean_down.detected_change()):
            kinds.append("mean")
        if "volatility" in self.channels and self.vol_adwin.detected_change():
            kinds.append("volatility")
        return kinds


def _prepared() -> tuple[dict, dict, Prepared]:
    config = load_experiment()
    return config, load_tuned(), prepare(Dataset.load(config), Design.from_config(DESIGN, config), config)


def run_one(job: tuple[str, str, int]) -> str:
    """Chạy riêng P3 (đúng vòng prequential của ``runner.run``) cho một (biến thể, model, seed)."""
    variant, model, seed = job
    folder = OUT / variant / model / f"seed{seed}"
    if (folder / "predictions.csv").exists():
        return f"bỏ qua {variant}/{model}/seed{seed} (đã có)"
    config, tuned, p = _prepared()
    params = model_params(config["models"][model], tuned["models"][model])
    section = config["continual"]
    ks = section["feature_ks"]
    relation, channels = VARIANTS[variant]
    detectors = ScaledDetectors(DetectorConfig.from_dict(load_detectors()), p.error_scale, p.sigma,
                                3.0 * np.std(p.y_scaled[p.pretrain_idx]), relation, channels)
    p3 = ContinualLearner(
        pretrain(model, params, p, p.pretrain_idx, seed).clone(),
        ContinualConfig.build(section, **tuned["continual"]), detectors,
        FeatureShiftWarning(p.X[p.pretrain_idx], ks["window"], ks["every"], ks["alpha"], ks["min_ratio"]),
        np.random.default_rng(seed))
    p3.remember_pretrain(p.X[p.pretrain_idx], p.y_scaled[p.pretrain_idx], p.pretrain_idx)
    forecasts, pending = {}, None
    for t in p.online_idx:
        if pending is not None:
            p3.learn(p.X[pending], p.y_scaled[pending], p.y[pending], forecasts[pending], pending)
        forecasts[t] = p3.predict(p.X[t]) * p.sigma[t]
        pending = None if p.exam[t] else t
    folder.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"y": p.y[p.test_idx], "p3": [forecasts[t] for t in p.test_idx]},
                 index=pd.Index(p.dates[p.test_idx], name="timestamp")).to_csv(folder / "predictions.csv",
                                                                               float_format="%.10g")
    pd.DataFrame({"timestamp": [p.dates[e.step] for e in p3.events],
                  "kinds": ["+".join(e.kinds) for e in p3.events]}).to_csv(folder / "drift_events.csv", index=False)
    return f"xong {variant}/{model}/seed{seed}: {len(p3.events)} lần drift"


def d8_match(p: Prepared, config: dict, timestamps: pd.Series) -> dict:
    """Độ phủ / độ chính xác / trễ so với 7 ranh giới D8."""
    position = {d: i for i, d in enumerate(p.dates)}
    hits = [position[pd.Timestamp(t)] for t in timestamps]
    matched, lags = set(), {}
    for r in config["regimes"][1:]:
        start = int(p.dates.searchsorted(pd.Timestamp(r["start"])))
        inside = [h for h in hits if 0 <= h - start < WINDOW]
        lags[r["id"]] = inside[0] - start if inside else None
        matched.update(inside)
    found = [v for v in lags.values() if v is not None]
    n = len(hits)
    return {"drifts": n, "hits": len(found), "false": sum(h not in matched for h in hits),
            "precision": (n - sum(h not in matched for h in hits)) / n if n else np.nan, "recall": len(found) / 7,
            "median_lag": float(np.median(found)) if found else np.nan}


def summarize() -> pd.DataFrame:
    config, _, p = _prepared()
    rows, tests = [], []
    for model in MODELS:
        main = {s: pd.read_csv(RESULTS_DIR / DESIGN / model / f"seed{s}" / "predictions.csv", index_col=0)
                for s in SEEDS}
        y = main[1]["y"].to_numpy()
        ref = {name: np.mean([np.abs(y - main[s][name].to_numpy()) for s in SEEDS], axis=0)
               for name in ("p1", "p2", "p3")}
        for variant in VARIANTS:
            folders = [OUT / variant / model / f"seed{s}" for s in SEEDS]
            if not all((f / "predictions.csv").exists() for f in folders):
                continue
            err = np.mean([np.abs(y - pd.read_csv(f / "predictions.csv", index_col=0)["p3"].to_numpy())
                           for f in folders], axis=0)
            events = [pd.read_csv(f / "drift_events.csv") for f in folders]
            match = pd.DataFrame([d8_match(p, config, e["timestamp"]) for e in events]).mean()
            kinds = pd.Series([k for e in events for k in e["kinds"]]).value_counts().to_dict()
            row = {"model": model, "variant": variant, "MAE": err.mean() * 100,
                   **{f"drifts_seed{s}": len(e) for s, e in zip(SEEDS, events)},
                   "drift_dates_seed1": " ".join(events[0]["timestamp"]), "kinds_all_seeds": kinds,
                   **{k: round(v, 3) for k, v in match.items()}}
            for name in ("p2", "p3"):
                _, pvalue = diebold_mariano(err, ref[name])
                row[f"vs_{name}_pct"] = (err.mean() / ref[name].mean() - 1) * 100
                row[f"p_{name}"] = pvalue
                tests.append((model, variant, name, pvalue))
            rows.append(row)
    table = pd.DataFrame(rows)
    adjusted = holm(pd.Series([t[-1] for t in tests])).sort_index().tolist()
    lookup = {t[:3]: a for t, a in zip(tests, adjusted)}
    for name in ("p2", "p3"):
        table[f"p_{name}_holm"] = [lookup[(m, v, name)] for m, v in zip(table["model"], table["variant"])]
    table.to_csv(OUT / "summary.csv", index=False, float_format="%.6g")
    return table


def plot() -> None:
    """Sai số của P2 (đã lưu) trên thang gốc và thang chuẩn hoá, cùng mốc D8 và các lần drift của z_only / goc."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    config, _, p = _prepared()
    main = pd.read_csv(RESULTS_DIR / DESIGN / "sgd" / "seed1" / "predictions.csv", index_col=0, parse_dates=True)
    idx = p.test_idx
    raw = np.abs(main["y"].to_numpy() - main["p2"].to_numpy())
    scaled = raw / p.sigma[idx]
    frame = pd.DataFrame({"raw": raw / np.median(raw), "scaled": scaled / np.median(scaled)}, index=main.index)
    roll = frame.rolling(60, min_periods=20).mean()
    starts = [pd.Timestamp(r["start"]) for r in config["regimes"]]
    drift = {v: pd.read_csv(OUT / v / "sgd" / "seed1" / "drift_events.csv", parse_dates=["timestamp"])
             for v in ("goc", "z_only")}

    fig, axes = plt.subplots(2, 1, figsize=(13, 7.5), sharex=True, sharey=True)
    for ax, col, variant, title in (
            (axes[0], "raw", "goc", "Sai số thang gốc |y − ŷ| (bản chính đưa vào kênh relation)"),
            (axes[1], "scaled", "z_only", "Sai số đã chuẩn hoá |z − ẑ| = |y − ŷ| / σ20 (thang model thật sự học)")):
        for i, (a, b) in enumerate(zip(starts, starts[1:] + [frame.index[-1]])):
            ax.axvspan(a, b, color="#f1f3f5" if i % 2 == 0 else "white", zorder=0)
            ax.axvline(a, color="#1f3b73", lw=1.1, ls="--", zorder=1)
            ax.text(a, 0.97, f" {i + 1}", transform=ax.get_xaxis_transform(), va="top", fontsize=9,
                    fontweight="bold", color="#1f3b73")
        ax.plot(roll.index, roll[col], color="#1971c2", lw=1.1)
        ax.axhline(1, color="black", lw=0.8)
        for t in drift[variant]["timestamp"]:
            ax.axvline(t, color="#e8590c", lw=1.8, zorder=2)
        ax.set_title(f"{title}; vạch cam = lần drift của biến thể {variant} ({len(drift[variant])} lần)", fontsize=10)
        ax.set_ylabel("TB trượt 60 phiên\n(÷ trung vị cả giai đoạn)")
    handles = [Line2D([], [], color="#1f3b73", ls="--", label="Ranh giới D8"),
               Line2D([], [], color="#1971c2", label="Sai số tuyệt đối của P2, TB trượt 60 phiên"),
               Line2D([], [], color="#e8590c", lw=1.8, label="P3 báo drift (M-SGD, seed 1)")]
    fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False, fontsize=9.5)
    fig.text(0.01, 0.005, "M-SGD, thiết kế A. Bổ sung sau kết quả, chỉ để đối chiếu.", fontsize=8, color="#495057")
    fig.tight_layout(rect=(0, 0.02, 1, 0.96))
    fig.savefig(OUT / "errors_raw_vs_scaled.png", dpi=150)
    print("đã vẽ", OUT / "errors_raw_vs_scaled.png")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--summary", action="store_true", help="chỉ tổng hợp và vẽ")
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    if not args.summary:
        jobs = [("goc", m, 1) for m in MODELS] + [(v, m, s) for v in ("z_all", "z_only", "raw_only")
                                                   for m in MODELS for s in SEEDS]
        with ProcessPoolExecutor(args.workers) as pool:
            for message in pool.map(run_one, jobs):
                print(message, flush=True)
        for model in MODELS:     # biến thể goc phải trùng hệt P3 chính
            mine = pd.read_csv(OUT / "goc" / model / "seed1" / "predictions.csv", index_col=0)["p3"].to_numpy()
            ref = pd.read_csv(RESULTS_DIR / DESIGN / model / "seed1" / "predictions.csv", index_col=0)["p3"].to_numpy()
            print(f"kiểm tra goc = P3 chính ({model}, seed 1): {np.allclose(mine, ref, rtol=1e-9, atol=1e-14)}")
    pd.set_option("display.width", 300)
    pd.set_option("display.max_columns", 40)
    table = summarize()
    cols = ["model", "variant", "MAE", "vs_p2_pct", "p_p2_holm", "vs_p3_pct", "p_p3_holm", "drifts", "hits",
            "false", "precision", "recall", "median_lag", "kinds_all_seeds"]
    print(table[cols].to_string(index=False))
    for _, r in table[table["model"] == "sgd"].iterrows():
        print(f"sgd {r['variant']} seed1: {r['drift_dates_seed1']}")
    plot()


if __name__ == "__main__":
    main()

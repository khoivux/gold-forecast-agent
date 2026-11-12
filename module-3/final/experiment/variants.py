"""Đối chiếu (bổ sung sau kết quả, KHÔNG thuộc protocol): các biến thể của P3.

- ``p3_d8`` (P3-D8): drift báo đúng phiên học đầu tiên của mỗi chế độ D8 thay cho bộ phát hiện; bỏ khởi động và giai
  đoạn nghỉ để đủ 7 lần đổi chế độ. D8 cấm P3 biết các mốc này, và mốc được đặt khi đã biết lịch sử, nên đây là P3
  "biết trước": chặn trên cho phần phát hiện drift, không phải một pipeline dùng được thật.
- ``p3_k0`` (P3 không replay): k = 0, bỏ ôn mẫu cũ; giữ bộ phát hiện drift và phản ứng khi drift (đặt lại Polyak, học
  mẫu mới m lần trong N phiên).

Ngoài chỗ khác đã nêu, mọi thứ giữ nguyên như P3 chính, không tune lại: model, siêu tham số, k / m / N, seed. Mỗi lượt
chạy lại cả ba pipeline, **kiểm tra P1, P2 trùng hệt lượt chính** đã lưu, rồi chỉ ghi phần của biến thể vào
``final/results/variants/<thiết kế>/<biến thể>/<model>/seed<k>/`` (không ghi model, không ghi đè). ``--summary`` gộp
với kết quả chính thành bảng so sánh ``final/results/variants/<thiết kế>/summary.md`` (kèm CSV).

Chạy từ ``module-3/``::

    python -m final.experiment.variants --variant p3_k0 --design A --seeds 1 2 3 4 5
    python -m final.experiment.variants --design A --summary
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from final.experiment.config import RESULTS_DIR, load_detectors, load_experiment, load_tuned
from final.experiment.continual import ContinualConfig, DetectorConfig
from final.experiment.data import Dataset, Design, Prepared, prepare
from final.experiment.metrics import (compare_pairs, diebold_mariano, direction_hits, forgetting_summary, holm,
                                      point_metrics)
from final.experiment.models import model_params
from final.experiment.report import MODEL, number, p_value
from final.experiment.run import MODELS, provenance, run_dir
from final.experiment.runner import RunResult, run


@dataclass(frozen=True)
class Variant:
    """Một biến thể của P3: chỗ khác so với P3 chính."""

    key: str
    name: str
    description: str
    regime_drift: bool = False                       # drift theo mốc D8 thay cho bộ phát hiện
    continual: dict = field(default_factory=dict)    # ghi đè khối ``continual`` của experiment.yaml
    tuned: dict = field(default_factory=dict)        # ghi đè k / m / N đã tune

    def config(self, config: dict, tuned: dict) -> ContinualConfig:
        """Cấu hình lớp continual của biến thể."""
        return ContinualConfig.build({**config["continual"], **self.continual}, **{**tuned["continual"], **self.tuned})


VARIANTS = {v.key: v for v in (
    Variant("p3_d8", "P3-D8",
            "drift báo đúng phiên học đầu tiên của mỗi chế độ D8, thay cho bộ phát hiện; bỏ khởi động và giai đoạn "
            "nghỉ để đủ 7 lần. Đây là P3 \"biết trước\": chặn trên cho phần phát hiện drift.",
            regime_drift=True, continual={"warmup": 0, "cooldown": 0}),
    Variant("p3_k0", "P3 không replay",
            "k = 0, bỏ ôn mẫu cũ; giữ bộ phát hiện drift và phản ứng khi drift (đặt lại Polyak, học mẫu mới m lần "
            "trong N phiên).",
            tuned={"k": 0}),
)}
PIPELINES = ("p1", "p2", "p3")
AFTER = 60        # số phiên ngay sau mỗi lần đổi chế độ D8 (bằng cửa sổ D9)
NAMES = {"p1": "P1", "p2": "P2", "p3": "P3", "zero": "Dự báo 0", **{k: v.name for k, v in VARIANTS.items()}}
VARIANTS_DIR = RESULTS_DIR / "variants"


def variant_dir(design: str, variant: str, model: str, seed: int) -> Path:
    """Thư mục kết quả của một lượt biến thể."""
    return VARIANTS_DIR / design / variant / model / f"seed{seed}"


def check_unchanged(result: RunResult, folder: Path) -> None:
    """P1, P2 phải trùng hệt lượt chính đã lưu; chỉ P3 được phép khác."""
    saved = pd.read_csv(folder / "predictions.csv", index_col="timestamp", parse_dates=True)
    new = result.predictions
    same = saved.index.equals(new.index) and all(
        np.allclose(saved[p], new[p], rtol=1e-8, atol=1e-14) for p in ("y", "p1", "p2"))
    if not same:
        raise RuntimeError(f"{folder}: P1 / P2 không trùng lượt chính — dừng, không ghi")


def run_one(prepared: Prepared, config: dict, tuned: dict, detectors: dict, variant: Variant, model: str,
            seed: int) -> None:
    """Một lượt (biến thể, model, seed): chạy, kiểm P1 / P2, ghi phần của biến thể."""
    folder = variant_dir(prepared.design.name, variant.key, model, seed)
    main = run_dir(prepared.design.name, model, seed)
    if folder.exists():
        print(f"bỏ qua {folder} — đã có kết quả (không ghi đè)")
        return
    if not (main / "predictions.csv").exists():
        print(f"bỏ qua {folder} — chưa có lượt chính để đối chiếu")
        return
    params = model_params(config["models"][model], tuned["models"][model])
    continual = variant.config(config, tuned)
    result = run(prepared, model, params, continual, DetectorConfig.from_dict(detectors), seed,
                 config["continual"]["feature_ks"], regime_drift=variant.regime_drift)
    check_unchanged(result, main)
    folder.mkdir(parents=True)
    pd.DataFrame({"y": result.predictions["y"], variant.key: result.predictions["p3"]}).to_csv(
        folder / "predictions.csv", float_format="%.10g")
    result.drift_events.to_csv(folder / "drift_events.csv", index=False)
    if "p3" in result.forgetting:
        pd.DataFrame(result.forgetting["p3"]).to_csv(folder / f"forgetting_{variant.key}.csv", index=False,
                                                      float_format="%.10g")
    info = {**provenance(config, params, continual, detectors, seed), "variant": variant.key,
            "variant_name": variant.name, "cost": result.cost}
    (folder / "run_info.json").write_text(json.dumps(info, indent=2, ensure_ascii=False, default=str),
                                          encoding="utf-8")
    print(f"xong {folder}  {result.cost}", flush=True)


# ---------------------------------------------------------------------------------------------- tổng hợp

def load_runs(design: str) -> dict[str, dict[int, pd.DataFrame]]:
    """model → seed → dự báo lượt chính (y, p1, p2, p3, exam, regime, roll) kèm cột của mọi biến thể đã chạy."""
    runs: dict[str, dict[int, pd.DataFrame]] = {}
    for variant in VARIANTS:
        for folder in sorted((VARIANTS_DIR / design / variant).glob("*/seed*")):
            model, seed = folder.parent.name, int(folder.name.removeprefix("seed"))
            frames = runs.setdefault(model, {})
            if seed not in frames:
                frames[seed] = pd.read_csv(run_dir(design, model, seed) / "predictions.csv", index_col="timestamp",
                                           parse_dates=True)
            extra = pd.read_csv(folder / "predictions.csv", index_col="timestamp", parse_dates=True)
            if not (frames[seed].index.equals(extra.index) and np.allclose(frames[seed]["y"], extra["y"])):
                raise RuntimeError(f"{folder}: lệch phiên so với lượt chính")
            frames[seed] = frames[seed].assign(**{variant: extra[variant]})
    return {model: runs[model] for model in MODELS if model in runs}


def _da(y: np.ndarray, forecast: np.ndarray) -> float:
    """Tỉ lệ đúng chiều (quy ước của ``direction_hits``)."""
    used, hit = direction_hits(y, forecast)
    return float(hit[used].mean())


def _mae(frame: pd.DataFrame, pipeline: str, mask: np.ndarray | slice = slice(None)) -> float:
    """MAE của một pipeline trên các phiên ``mask``."""
    return float(np.mean(np.abs(frame["y"].to_numpy() - frame[pipeline].to_numpy())[mask]))


def metrics_table(runs: dict[str, dict[int, pd.DataFrame]]) -> pd.DataFrame:
    """Trung bình qua seed của 4 thước đo cho P1, P2, P3 và các biến thể; thêm dự báo 0 làm mốc (không tính DA)."""
    rows = []
    for model, by_seed in runs.items():
        for pipeline in (*PIPELINES, *VARIANTS, "zero"):
            frames = [f for f in by_seed.values() if pipeline == "zero" or pipeline in f]
            if not frames:
                continue
            values = pd.DataFrame([
                point_metrics(f["y"].to_numpy(), np.zeros(len(f)) if pipeline == "zero" else f[pipeline].to_numpy())
                for f in frames]).mean()
            if pipeline == "zero":
                values["DA"] = np.nan          # ŷ = 0 luôn tính là sai chiều nên DA không có nghĩa
            rows.append({"model": model, "pipeline": pipeline, "seeds": len(frames), **values.to_dict()})
    return pd.DataFrame(rows)


def _pairs(variant: str) -> tuple[tuple[str, str], ...]:
    """Ba cặp so sánh của một biến thể."""
    return (variant, "p3"), (variant, "p2"), (variant, "p1")


def pairs_by_seed(runs: dict[str, dict[int, pd.DataFrame]]) -> pd.DataFrame:
    """Từng seed: mỗi biến thể so với P3, P2, P1 (chênh lệch, DM, McNemar; p chưa hiệu chỉnh)."""
    tables = [compare_pairs(frame, _pairs(variant)).assign(variant=variant, model=model, seed=seed)
              for variant in VARIANTS for model, by_seed in runs.items() for seed, frame in by_seed.items()
              if variant in frame]
    return pd.concat(tables, ignore_index=True)


def pairs_pooled(runs: dict[str, dict[int, pd.DataFrame]]) -> pd.DataFrame:
    """Gộp seed: sai số mỗi phiên lấy trung bình qua seed rồi kiểm định DM (Newey–West); Holm trong từng biến thể."""
    tables = []
    for variant in VARIANTS:
        rows = []
        for model, by_seed in runs.items():
            frames = [f for f in by_seed.values() if variant in f]
            if not frames:
                continue
            y = frames[0]["y"].to_numpy()

            def loss(pipeline: str, power: int) -> np.ndarray:
                """Sai số tuyệt đối (power 1) hoặc bình phương (power 2) mỗi phiên, trung bình qua seed."""
                return np.mean([np.abs(y - f[pipeline].to_numpy()) ** power for f in frames], axis=0)

            for a, b in _pairs(variant):
                abs_a, abs_b, sq_a, sq_b = loss(a, 1), loss(b, 1), loss(a, 2), loss(b, 2)
                dm_abs, p_abs = diebold_mariano(abs_a, abs_b)
                dm_sq, p_sq = diebold_mariano(sq_a, sq_b)
                rows.append({
                    "variant": variant, "model": model, "pair": f"{a}_vs_{b}", "seeds": len(frames),
                    "dMAE_pct": 100 * (abs_a.mean() / abs_b.mean() - 1), "DM_MAE": dm_abs, "p_MAE": p_abs,
                    "dMSE_pct": 100 * (sq_a.mean() / sq_b.mean() - 1), "DM_MSE": dm_sq, "p_MSE": p_sq,
                    "dRMSE_pct": 100 * (np.sqrt(sq_a.mean() / sq_b.mean()) - 1),
                    "dDA_pp": 100 * np.mean([_da(y, f[a].to_numpy()) - _da(y, f[b].to_numpy()) for f in frames]),
                    "wins": int(sum(_mae(f, a) < _mae(f, b) for f in frames)),
                })
        if rows:
            table = pd.DataFrame(rows)
            table["p_MAE_holm"] = holm(table["p_MAE"])
            table["p_MSE_holm"] = holm(table["p_MSE"])
            tables.append(table)
    return pd.concat(tables, ignore_index=True)


def _drifts(folder: Path) -> list[str]:
    """Ngày các lần drift đã xác nhận của một lượt."""
    return pd.read_csv(folder / "drift_events.csv")["timestamp"].tolist()


def _train_calls(folder: Path) -> int:
    """Số lời gọi ``train`` của P3 (hoặc biến thể) trong một lượt."""
    return json.loads((folder / "run_info.json").read_text(encoding="utf-8"))["cost"]["train_calls_p3"]


def drift_table(design: str, runs: dict[str, dict[int, pd.DataFrame]]) -> pd.DataFrame:
    """Số lần drift, số lời gọi ``train`` (trung bình qua seed), số seed có mốc drift trùng hệt P3 chính."""
    rows = []
    for model, by_seed in runs.items():
        main = {seed: run_dir(design, model, seed) for seed in by_seed}
        rows.append({"model": model, "pipeline": "p3", "seeds": len(main),
                     "drifts": np.mean([len(_drifts(f)) for f in main.values()]),
                     "train_calls": np.mean([_train_calls(f) for f in main.values()]), "same_drifts": np.nan})
        for variant in VARIANTS:
            folders = {seed: variant_dir(design, variant, model, seed) for seed in by_seed}
            folders = {seed: f for seed, f in folders.items() if f.exists()}
            if folders:
                rows.append({"model": model, "pipeline": variant, "seeds": len(folders),
                             "drifts": np.mean([len(_drifts(f)) for f in folders.values()]),
                             "train_calls": np.mean([_train_calls(f) for f in folders.values()]),
                             "same_drifts": sum(_drifts(f) == _drifts(main[seed]) for seed, f in folders.items())})
    return pd.DataFrame(rows)


def after_changes(runs: dict[str, dict[int, pd.DataFrame]]) -> pd.DataFrame:
    """MAE trong ``AFTER`` phiên ngay sau mỗi lần đổi chế độ D8 (gộp các mốc) và phần còn lại, trung bình qua seed."""
    rows = []
    for model, by_seed in runs.items():
        frames = list(by_seed.values())
        regime = frames[0]["regime"].to_numpy()
        window = np.zeros(regime.size, dtype=bool)
        for start in np.flatnonzero(np.diff(regime) != 0) + 1:
            window[start:start + AFTER] = True
        for part, mask in (("sau mốc", window), ("còn lại", ~window)):
            if not mask.any():                 # vd. thiết kế B: đoạn test nằm trọn trong một chế độ D8
                continue
            row = {"model": model, "part": part, "n": int(mask.sum())}
            for pipeline in ("p2", "p3", *VARIANTS):
                used = [f for f in frames if pipeline in f]
                if used:
                    row[f"MAE_{pipeline}"] = float(np.mean([_mae(f, pipeline, mask) for f in used]))
            rows.append(row)
    return pd.DataFrame(rows)


def forgetting_table(design: str, runs: dict[str, dict[int, pd.DataFrame]]) -> pd.DataFrame:
    """Quên D5: MAE trên đề của 7 chế độ đầu tăng bao nhiêu % đến cuối đoạn test; trung bình qua chế độ và seed."""
    def relative(path: Path) -> float:
        matrix = pd.read_csv(path).to_numpy()
        return float(np.nanmean(100 * forgetting_summary(matrix) / np.diag(matrix)[:-1]))

    rows = []
    for model, by_seed in runs.items():
        paths = {p: [run_dir(design, model, s) / f"forgetting_{p}.csv" for s in by_seed] for p in ("p2", "p3")}
        for variant in VARIANTS:
            found = [variant_dir(design, variant, model, s) / f"forgetting_{variant}.csv" for s in by_seed]
            if any(path.exists() for path in found):
                paths[variant] = [path for path in found if path.exists()]
        if all(path.exists() for group in paths.values() for path in group):
            rows.append({"model": model, **{f"forget_{p}_pct": np.mean([relative(path) for path in group])
                                            for p, group in paths.items()}})
    return pd.DataFrame(rows)


def markdown(design: str, metrics: pd.DataFrame, pooled: pd.DataFrame, drift: pd.DataFrame, after: pd.DataFrame,
             forgetting: pd.DataFrame, d8_dates: list[str]) -> list[str]:
    """Bảng tóm tắt (tiếng Việt, số kiểu Việt Nam)."""
    seeds = int(metrics["seeds"].max())
    present = [v for v in VARIANTS if v in set(metrics["pipeline"])]
    lines = [f"# Đối chiếu: các biến thể của P3 — thiết kế {design}", "",
             "> Bổ sung sau kết quả, **chỉ để đối chiếu**: không thuộc protocol, không đổi kết luận chính. Sinh bởi "
             f"`python -m final.experiment.variants --design {design} --summary`.", "",
             "Ngoài chỗ khác ghi dưới đây, mọi thứ giữ nguyên như P3 chính (model, siêu tham số, k / m / N, seed):", ""]
    for key in present:
        dates = ", ".join(pd.Timestamp(d).strftime("%d/%m/%Y") for d in d8_dates) if key == "p3_d8" else ""
        lines.append(f"- **{VARIANTS[key].name}**: {VARIANTS[key].description}" + (f" Mốc: {dates}." if dates else ""))
    lines += ["", f"Mọi con số là trung bình qua {seeds} seed.", "",
              "## 1. Bốn thước đo", "", "DA %, MSE %², MAE %, RMSE %. Dự báo 0 để làm mốc (không tính DA).", "",
              "| Model | Pipeline | DA | MSE | MAE | RMSE |", "|---|---|---|---|---|---|"]
    for _, r in metrics.iterrows():
        da = "—" if np.isnan(r.DA) else number(100 * r.DA, 2)
        lines.append(f"| {MODEL[r.model]} | {NAMES[r.pipeline]} | {da} | {number(1e4 * r.MSE)} | "
                     f"{number(100 * r.MAE)} | {number(100 * r.RMSE)} |")

    lines += ["", "## 2. Mỗi biến thể so với P3, P2, P1", "",
              f"Gộp {seeds} seed: sai số mỗi phiên lấy trung bình qua seed rồi kiểm định Diebold–Mariano (Newey–West); "
              "Holm trên 12 so sánh của mỗi biến thể. Âm = biến thể tốt hơn.", "",
              "| Model | Cặp | ΔMAE % · p thô → Holm | ΔMSE % · p thô → Holm | ΔRMSE % | ΔDA (điểm %) | "
              "Số seed biến thể có MAE thấp hơn |", "|---|---|---|---|---|---|---|"]
    for _, r in pooled.iterrows():
        a, b = r.pair.split("_vs_")
        lines.append(f"| {MODEL[r.model]} | {NAMES[a]} vs {NAMES[b]} | {number(r.dMAE_pct, 2)} · "
                     f"{p_value(r.p_MAE, r.p_MAE_holm)} | {number(r.dMSE_pct, 2)} · {p_value(r.p_MSE, r.p_MSE_holm)} | "
                     f"{number(r.dRMSE_pct, 2)} | {number(r.dDA_pp, 2)} | {r.wins}/{r.seeds} |")

    lines += ["", "## 3. Drift và chi phí", "",
              "| Model | Pipeline | Số lần drift | Số lời gọi train | Số seed có mốc drift trùng hệt P3 |",
              "|---|---|---|---|---|"]
    for _, r in drift.iterrows():
        same = "—" if np.isnan(r.same_drifts) else f"{int(r.same_drifts)}/{r.seeds}"
        calls = f"{r.train_calls:,.0f}".replace(",", ".")       # dấu chấm phân nghìn
        lines.append(f"| {MODEL[r.model]} | {NAMES[r.pipeline]} | {number(r.drifts, 1)} | {calls} | {same} |")

    columns = [p for p in ("p3", *present) if f"MAE_{p}" in after]
    lines += ["", f"## 4. {AFTER} phiên ngay sau mỗi lần đổi chế độ D8, và phần còn lại", "",
              "MAE %; trong ngoặc: chênh so với P2.", "",
              "| Model | Phần | Số phiên | P2 | " + " | ".join(NAMES[p] for p in columns) + " |",
              "|---|---|---|---|" + "---|" * len(columns)]
    for _, r in after.iterrows():
        cells = [f"{number(100 * r[f'MAE_{p}'])} ({number(100 * (r[f'MAE_{p}'] / r.MAE_p2 - 1), 2)}%)" for p in columns]
        lines.append(f"| {MODEL[r.model]} | {r.part} | {r.n} | {number(100 * r.MAE_p2)} | " + " | ".join(cells) + " |")

    if not forgetting.empty:
        kept = [p for p in ("p2", "p3", *present) if f"forget_{p}_pct" in forgetting]
        lines += ["", "## 5. Quên (D5)", "",
                  "MAE trên đề thi của 7 chế độ đầu tăng bao nhiêu % từ lúc hết chế độ đó đến cuối đoạn test (trung bình "
                  "qua chế độ và seed). Phép đo kém nhạy (vòng thẩm định 11/11/2026: mức nhỏ nhất phân biệt được 0,5–18% "
                  "tuỳ model), nên chênh nhỏ không có nghĩa.", "",
                  "| Model | " + " | ".join(NAMES[p] for p in kept) + " |", "|---|" + "---|" * len(kept)]
        for _, r in forgetting.iterrows():
            lines.append(f"| {MODEL[r.model]} | " + " | ".join(number(r[f'forget_{p}_pct'], 2) for p in kept) + " |")
    return lines


def summarize(design: str) -> None:
    """Gộp các lượt đã chạy thành bảng so sánh (CSV + Markdown)."""
    runs = load_runs(design)
    if not runs:
        raise SystemExit("chưa có lượt biến thể nào để gộp")
    out = VARIANTS_DIR / design
    metrics, pooled, drift = metrics_table(runs), pairs_pooled(runs), drift_table(design, runs)
    after, forgetting = after_changes(runs), forgetting_table(design, runs)
    for name, table in (("metrics", metrics), ("pairs_by_seed", pairs_by_seed(runs)), ("pairs_pooled", pooled),
                        ("drift", drift), ("after_changes", after), ("forgetting", forgetting)):
        table.to_csv(out / f"{name}.csv", index=False, float_format="%.10g")
    d8 = sorted((out / "p3_d8").glob("*/seed*"))
    d8_dates = _drifts(d8[0]) if d8 else []
    lines = markdown(design, metrics, pooled, drift, after, forgetting, d8_dates)
    (out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"→ {out / 'summary.md'}")


def main() -> None:
    """Đọc tham số dòng lệnh rồi chạy một biến thể hoặc tổng hợp."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--variant", choices=list(VARIANTS), help="biến thể cần chạy")
    parser.add_argument("--design", default="A", help="thiết kế đánh giá (mặc định A — có đủ 8 chế độ D8)")
    parser.add_argument("--models", nargs="+", default=list(MODELS), choices=MODELS)
    parser.add_argument("--seeds", nargs="+", type=int, default=[1])
    parser.add_argument("--summary", action="store_true", help="chỉ gộp các lượt đã chạy thành bảng so sánh")
    args = parser.parse_args()
    if args.summary:
        summarize(args.design)
        return
    if args.variant is None:
        parser.error("cần --variant (hoặc --summary)")
    config = load_experiment()
    prepared = prepare(Dataset.load(config), Design.from_config(args.design, config), config)
    tuned, detectors = load_tuned(), load_detectors()
    for model in args.models:
        for seed in args.seeds:
            run_one(prepared, config, tuned, detectors, VARIANTS[args.variant], model, seed)


if __name__ == "__main__":
    main()

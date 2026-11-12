"""Bảng tổng hợp: 4 thước đo (DA, MSE, MAE, RMSE) × 4 model × 5 pipeline × 5 thiết kế.

Pipeline: P1, P2, P3 (thử nghiệm chính theo protocol) và hai biến thể đối chiếu làm sau khi đã có kết quả
(``variants.py``): P3 không replay, P3-D8. Thêm hai mốc ngây thơ để đọc số: dự báo 0 và trung bình lịch sử (trung bình
mọi lợi suất đã biết trước phiên dự báo).

Mọi bảng dùng seed 1 (kết quả chính, protocol mục 5.5); riêng thiết kế A có thêm bảng trung bình 5 seed. Ô "—" là lượt
chưa chạy. Ghi ``final/results/metrics_all_pipelines.md`` và ``metrics_all_pipelines.csv``.

Chạy từ ``module-3/``::

    python -m final.experiment.tables
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from final.experiment.config import RESULTS_DIR, load_experiment
from final.experiment.data import Dataset, Design, prepare
from final.experiment.metrics import point_metrics
from final.experiment.report import MODEL, number
from final.experiment.run import MODELS, run_dir
from final.experiment.variants import NAMES, VARIANTS, variant_dir

DESIGNS = ("A", "B", "S2012", "S2016", "S2020")
PIPELINES = ("p1", "p2", "p3", "p3_k0", "p3_d8")
BENCHMARKS = {"zero": "Dự báo 0", "hist": "Trung bình lịch sử"}
METRICS = (("DA", 100, 2, True), ("MSE", 1e4, 4, False), ("MAE", 100, 4, False), ("RMSE", 100, 4, False))
SEEDS_A = (1, 2, 3, 4, 5)
OUT = RESULTS_DIR / "metrics_all_pipelines"

assert set(PIPELINES[3:]) <= set(VARIANTS), "PIPELINES phải khớp các biến thể trong variants.py"


def forecasts(design: str, model: str, seed: int) -> pd.DataFrame | None:
    """Dự báo của một lượt: y, P1, P2, P3 (lượt chính) và cột của các biến thể đã chạy."""
    path = run_dir(design, model, seed) / "predictions.csv"
    if not path.exists():
        return None
    frame = pd.read_csv(path, index_col="timestamp", parse_dates=True)
    for variant in VARIANTS:
        extra = variant_dir(design, variant, model, seed) / "predictions.csv"
        if extra.exists():
            column = pd.read_csv(extra, index_col="timestamp", parse_dates=True)[variant]
            if not column.index.equals(frame.index):
                raise RuntimeError(f"{extra}: lệch phiên so với lượt chính")
            frame[variant] = column
    return frame


def benchmarks(design: str, config: dict, data: Dataset) -> pd.DataFrame:
    """Hai mốc ngây thơ trên đúng các phiên test: dự báo 0 và trung bình lịch sử (mọi nhãn đã biết trước phiên t)."""
    prepared = prepare(data, Design.from_config(design, config), config)
    y, first, test = prepared.y.astype(float), int(prepared.pretrain_idx[0]), prepared.test_idx
    total = np.concatenate([[0.0], np.cumsum(y)])              # total[t] = tổng nhãn của các phiên trước t
    history = (total[test] - total[first]) / (test - first)
    return pd.DataFrame({"y": y[test], "zero": 0.0, "hist": history},
                        index=pd.Index(prepared.dates[test], name="timestamp"))


def table(design: str, seeds: tuple[int, ...], bench: pd.DataFrame) -> pd.DataFrame:
    """Thước đo (trung bình qua ``seeds``) của từng model × pipeline, cộng hai mốc ngây thơ."""
    rows = []
    for model in MODELS:
        frames = [f for f in (forecasts(design, model, s) for s in seeds) if f is not None]
        for frame in frames:
            if not (frame.index.equals(bench.index) and np.allclose(frame["y"], bench["y"])):
                raise RuntimeError(f"{design}/{model}: phiên test không khớp dữ liệu")
        for pipeline in PIPELINES:
            used = [f for f in frames if pipeline in f]
            row = {"model": model, "pipeline": pipeline, "seeds": len(used)}
            if used and len(used) == len(seeds):          # thiếu lượt nào thì để trống, không trộn số seed
                values = [point_metrics(f["y"].to_numpy(), f[pipeline].to_numpy()) for f in used]
                row.update(pd.DataFrame(values).mean().to_dict())
            rows.append(row)
    y = bench["y"].to_numpy()
    for key in BENCHMARKS:
        values = point_metrics(y, bench[key].to_numpy())
        if key == "zero":
            values["DA"] = np.nan                         # ŷ = 0 luôn tính là sai chiều nên DA không có nghĩa
        rows.append({"model": "benchmark", "pipeline": key, "seeds": np.nan, **values})
    return pd.DataFrame(rows)


def _cell(value: float, scale: float, digits: int, best: bool) -> str:
    """Một ô số kiểu Việt Nam; in đậm nếu là giá trị tốt nhất."""
    if value is None or np.isnan(value):
        return "—"
    text = number(scale * value, digits)
    return f"**{text}**" if best else text


def _best(part: pd.DataFrame, metric: str, higher: bool) -> float:
    """Giá trị tốt nhất của một thước đo trong các pipeline của một model."""
    values = part[metric].dropna() if metric in part else pd.Series(dtype=float)
    if values.empty:
        return np.nan
    return values.max() if higher else values.min()


def design_block(title: str, frame: pd.DataFrame) -> list[str]:
    """Bảng 4 thước đo của một thiết kế: model × pipeline, rồi hai mốc ngây thơ."""
    lines = [title, "", "| Model | Pipeline | DA (%) | MSE (%²) | MAE (%) | RMSE (%) |", "|---|---|---|---|---|---|"]
    for model in MODELS:
        part = frame[frame.model == model]
        best = {metric: _best(part, metric, higher) for metric, _, _, higher in METRICS}
        for i, (_, r) in enumerate(part.iterrows()):
            cells = [_cell(r.get(metric, np.nan), scale, digits, r.get(metric, np.nan) == best[metric])
                     for metric, scale, digits, _ in METRICS]
            lines.append(f"| {MODEL[model] if i == 0 else ''} | {NAMES[r.pipeline]} | " + " | ".join(cells) + " |")
    for _, r in frame[frame.model == "benchmark"].iterrows():
        cells = [_cell(r[metric], scale, digits, False) for metric, scale, digits, _ in METRICS]
        lines.append(f"| Mốc | {BENCHMARKS[r.pipeline]} | " + " | ".join(cells) + " |")
    return lines


def overview(tables: dict[str, pd.DataFrame]) -> list[str]:
    """MAE (%) của mọi model × pipeline ở 5 thiết kế (seed 1) trong một bảng."""
    lines = ["| Model | Pipeline | " + " | ".join(DESIGNS) + " |", "|---|---|" + "---|" * len(DESIGNS)]
    for model in MODELS:
        for i, pipeline in enumerate(PIPELINES):
            cells = []
            for design in DESIGNS:
                part = tables[design][tables[design].model == model]
                value = part.loc[part.pipeline == pipeline, "MAE"].iloc[0] if "MAE" in part else np.nan
                cells.append(_cell(value, 100, 4, value == _best(part, "MAE", False)))
            lines.append(f"| {MODEL[model] if i == 0 else ''} | {NAMES[pipeline]} | " + " | ".join(cells) + " |")
    for key, name in BENCHMARKS.items():
        cells = []
        for design in DESIGNS:
            frame = tables[design]
            cells.append(number(100 * frame.loc[(frame.model == "benchmark") & (frame.pipeline == key), "MAE"].iloc[0], 4))
        lines.append(f"| Mốc | {name} | " + " | ".join(cells) + " |")
    return lines


def header(config: dict, bench: dict[str, pd.DataFrame]) -> list[str]:
    """Phần đầu: cách đọc và mốc thời gian của 5 thiết kế."""
    lines = ["# Kết quả: 4 thước đo × 4 model × 5 pipeline × 5 thiết kế", "",
             "> Sinh bởi `python -m final.experiment.tables` (chạy từ `module-3/`). Số liệu đầy đủ: "
             "`metrics_all_pipelines.csv`.", "",
             "- **Pipeline.** P1 (offline, đóng băng), P2 (online), P3 (online + continual) là thử nghiệm chính theo "
             "protocol. **P3 không replay** (k = 0, giữ phát hiện và phản ứng khi drift) và **P3-D8** (drift báo đúng 8 "
             "chế độ D8, thay cho bộ phát hiện) là hai biến thể đối chiếu, làm sau khi đã có kết quả (nhật ký mục 9–11).",
             "- **Thước đo.** DA = tỉ lệ đúng chiều (%, bỏ phiên y = 0); MSE (%²); **MAE (%), thước đo chính**; RMSE (%). "
             "Số **đậm** = tốt nhất trong 5 pipeline của model đó (DA: cao nhất; MSE, MAE, RMSE: thấp nhất).",
             "- **Seed.** Mọi bảng dùng seed 1 (kết quả chính); thiết kế A có thêm bảng trung bình 5 seed ở cuối. SGD và "
             "PA không xáo trộn nên P1, P2 không phụ thuộc seed.",
             "- **Mốc ngây thơ.** Dự báo 0; trung bình lịch sử = trung bình mọi lợi suất đã biết trước phiên dự báo (từ "
             "18/02/2003).",
             "- **MAE giữa các thiết kế không so trực tiếp được:** mỗi thiết kế chấm trên một đoạn thời gian có độ biến "
             "động khác nhau (xem dòng \"Dự báo 0\"). So các pipeline và model **trong cùng một thiết kế**.", "",
             "| Thiết kế | Đoạn test | Số phiên | P1 học trên | P2, P3 và biến thể |", "|---|---|---|---|---|"]
    for design in DESIGNS:
        dates = bench[design].index
        offline_end = pd.Timestamp(config["designs"][design]["offline_end"]).year
        online = ("học online từ 2009, chấm từ đầu đoạn test" if design == "A"
                  else "học online từ 2009, không chấm đến hết " + str(offline_end))
        lines.append(f"| {design} | {dates[0]:%d/%m/%Y} → {dates[-1]:%d/%m/%Y} | {_count(len(dates))} | "
                     f"2003–{offline_end} | {online} |")
    return lines


def _count(n: int) -> str:
    """Số nguyên kiểu Việt Nam (dấu chấm phân nghìn)."""
    return f"{n:,}".replace(",", ".")


def main() -> None:
    """Ghi ``results/metrics_all_pipelines.md`` và ``.csv``."""
    config = load_experiment()
    data = Dataset.load(config)
    bench = {design: benchmarks(design, config, data) for design in DESIGNS}
    tables = {design: table(design, (1,), bench[design]) for design in DESIGNS}
    mean_a = table("A", SEEDS_A, bench["A"])

    lines = header(config, bench) + ["", "## Tổng quan MAE (%), seed 1", ""] + overview(tables)
    for design in DESIGNS:
        dates = bench[design].index
        title = (f"## Thiết kế {design} — test {dates[0]:%d/%m/%Y} → {dates[-1]:%d/%m/%Y}, {_count(len(dates))} phiên, "
                 "seed 1")
        lines += [""] + design_block(title, tables[design])
    lines += [""] + design_block("## Thiết kế A — trung bình 5 seed (1–5)", mean_a)
    OUT.with_suffix(".md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    frames = [tables[d].assign(design=d, seed="1") for d in DESIGNS] + [mean_a.assign(design="A", seed="mean_1-5")]
    pd.concat(frames, ignore_index=True).to_csv(OUT.with_suffix(".csv"), index=False, float_format="%.10g")
    print(f"→ {OUT.with_suffix('.md')}")


if __name__ == "__main__":
    main()

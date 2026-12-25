"""Bảng tổng hợp: 4 thước đo (MAE, DA, MSE, RMSE) × 4 model × 4 pipeline × 2 thiết kế (A, B).

Pipeline: P1, P2, P3 (thử nghiệm chính theo protocol) và P3 không replay (P3-NR, ``p3_k0``), thêm sau khi đã có kết
quả để đối chiếu; cả bốn nằm trong cùng ``predictions.csv`` của mỗi lượt. Thêm hai mốc ngây thơ để đọc số: dự báo 0 và trung bình lịch sử (trung bình
mọi lợi suất đã biết trước phiên dự báo).

Mọi bảng dùng seed 1 (kết quả chính, protocol mục 5.5). Ô "—" là lượt chưa chạy. Ghi ``final/results/metrics_all_pipelines.md`` và ``metrics_all_pipelines.csv``.

Dataset thử nghiệm phụ (``datasets.py``): ``--data <tên>`` đọc ``results/data_<tên>/`` và ghi bảng vào đó; bỏ phần
"Kết luận" và ghi chú tổ hợp đã chốt (chỉ đúng cho dataset chính). ``--designs`` chọn thiết kế (mặc định A, B).

Chạy từ ``module-3/``::

    python -m final.experiment.tables
    python -m final.experiment.tables --data f5 --designs A
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from final.experiment.config import DESIGNS, MODELS, RESULTS_DIR, load_experiment, results_dir
from final.experiment.data import Dataset, Design, prepare
from final.experiment.metrics import point_metrics
from final.experiment.report import MODEL, NAMES, POST_HOC, count, number, signed
from final.experiment.run import run_dir
from final.experiment.runner import PIPELINES

BENCHMARKS = {"zero": "Dự báo 0", "hist": "Trung bình lịch sử"}
METRICS = (("MAE", 100, 4, False), ("DA", 100, 2, True), ("MSE", 1e4, 4, False), ("RMSE", 100, 4, False))
OUT = RESULTS_DIR / "metrics_all_pipelines"
BEST = ("sgd", "p2")          # chốt 12/11/2026 (KhanhDQ): tổ hợp tốt nhất trong các pipeline chốt trước
DEMO = ("sgd", "p3")          # chốt 12/11/2026 (KhanhDQ): demo dùng P3 vì đề tài là online + continual learning


def ranking_note(n_combos: int, n_designs: int) -> str:
    return (f"Xếp hạng {n_combos} tổ hợp **trong từng thiết kế** (hạng 1 = MAE thấp nhất; với 4 thước đo: "
            f"MAE, MSE, RMSE thấp nhất, DA cao nhất), rồi lấy trung bình qua {n_designs} thiết kế. \"So với trung bình "
            f"lịch sử\" = trung bình qua {n_designs} "
            "thiết kế của (MAE của tổ hợp ÷ MAE của trung bình lịch sử cùng thiết kế − 1); âm là tốt hơn. Phải xếp "
            "hạng trong từng thiết kế vì MAE giữa các thiết kế không cộng trực tiếp được.")


def forecasts(design: str, model: str, seed: int, data: str | None = None) -> pd.DataFrame | None:
    """Dự báo của một lượt: y và cột của từng pipeline."""
    path = run_dir(design, model, seed, data) / "predictions.csv"
    return pd.read_csv(path, index_col="timestamp", parse_dates=True) if path.exists() else None


def benchmarks(design: str, config: dict, data: Dataset) -> pd.DataFrame:
    """Hai mốc ngây thơ trên đúng các phiên test: dự báo 0 và trung bình lịch sử (mọi nhãn đã biết trước phiên t)."""
    prepared = prepare(data, Design.from_config(design, config), config)
    y, first, test = prepared.y.astype(float), int(prepared.pretrain_idx[0]), prepared.test_idx
    total = np.concatenate([[0.0], np.cumsum(y)])              # total[t] = tổng nhãn của các phiên trước t
    history = (total[test] - total[first]) / (test - first)
    return pd.DataFrame({"y": y[test], "zero": 0.0, "hist": history},
                        index=pd.Index(prepared.dates[test], name="timestamp"))


def table(design: str, seeds: tuple[int, ...], bench: pd.DataFrame, data: str | None = None) -> pd.DataFrame:
    """Thước đo (trung bình qua ``seeds``) của từng model × pipeline, cộng hai mốc ngây thơ."""
    rows = []
    for model in MODELS:
        frames = [f for f in (forecasts(design, model, s, data) for s in seeds) if f is not None]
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
    lines = [title, "", "| Model | Pipeline | MAE (%) | DA (%) | MSE (%²) | RMSE (%) |", "|---|---|---|---|---|---|"]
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
    """MAE (%) của mọi model × pipeline ở mọi thiết kế (seed 1) trong một bảng."""
    designs = list(tables)
    lines = ["| Model | Pipeline | " + " | ".join(designs) + " |", "|---|---|" + "---|" * len(designs)]
    for model in MODELS:
        for i, pipeline in enumerate(PIPELINES):
            cells = []
            for design in designs:
                part = tables[design][tables[design].model == model]
                value = part.loc[part.pipeline == pipeline, "MAE"].iloc[0] if "MAE" in part else np.nan
                cells.append(_cell(value, 100, 4, value == _best(part, "MAE", False)))
            lines.append(f"| {MODEL[model] if i == 0 else ''} | {NAMES[pipeline]} | " + " | ".join(cells) + " |")
    for key, name in BENCHMARKS.items():
        cells = []
        for design in designs:
            frame = tables[design]
            cells.append(number(100 * frame.loc[(frame.model == "benchmark") & (frame.pipeline == key), "MAE"].iloc[0], 4))
        lines.append(f"| Mốc | {name} | " + " | ".join(cells) + " |")
    return lines


def header(config: dict, bench: dict[str, pd.DataFrame], data: Dataset, name: str | None = None) -> list[str]:
    """Phần đầu: cách đọc và mốc thời gian của các thiết kế."""
    designs = list(bench)
    title = f"# Kết quả: 4 thước đo × 4 model × {len(PIPELINES)} pipeline × {len(designs)} thiết kế"
    command = "python -m final.experiment.tables"
    if name is not None:
        title += f" — dataset {name}"
        command += f" --data {name} --designs {' '.join(designs)}"
    lines = [title, "",
             f"> Sinh bởi `{command}` (chạy từ `module-3/`). Số liệu đầy đủ: `metrics_all_pipelines.csv`.", ""]
    if name is not None:
        lines += [f"- **Dataset {name}** ({len(data.feature_names)} feature): {', '.join(data.feature_names)}."]
    lines += [
        "- **Pipeline.** P1 (offline, đóng băng), P2 (online), P3 (online + continual) là thử nghiệm chính theo "
        "protocol. **P3 không replay** (k = 0, giữ phát hiện và phản ứng khi drift) là biến thể đối chiếu, làm sau "
        "khi đã có kết quả.",
        "- **Thước đo.** **MAE (%), thước đo chính**; DA = tỉ lệ đúng chiều (%, bỏ phiên y = 0); MSE (%²); RMSE (%). "
        "Số **đậm** = tốt nhất trong 4 pipeline của model đó (MAE, MSE, RMSE: thấp nhất; DA: cao nhất).",
        "- **Seed.** Mọi bảng dùng seed 1 (kết quả chính).",
        "- **Mốc ngây thơ.** Dự báo 0; trung bình lịch sử = trung bình mọi lợi suất đã biết trước phiên dự báo (từ "
        f"{data.dates[0]:%d/%m/%Y}).",
        "- **MAE giữa các thiết kế không so trực tiếp được:** mỗi thiết kế chấm trên một đoạn thời gian có độ biến "
        "động khác nhau (xem dòng \"Dự báo 0\"). So các pipeline và model **trong cùng một thiết kế**.", "",
        "| Thiết kế | Đoạn test | Số phiên | P1 học trên | P2, P3 và biến thể |", "|---|---|---|---|---|"]
    for design in designs:
        dates = bench[design].index
        spec = config["designs"][design]
        offline_end, online_end = pd.Timestamp(spec["offline_end"]).year, pd.Timestamp(spec["online_end"]).year
        online = (f"học online từ {online_end + 1}, chấm từ đầu đoạn test" if online_end == offline_end
                  else f"học online từ {online_end + 1}, không chấm đến hết {offline_end}")
        lines.append(f"| {design} | {dates[0]:%d/%m/%Y} → {dates[-1]:%d/%m/%Y} | {count(len(dates))} | "
                     f"{data.dates[0].year}–{offline_end} | {online} |")
    return lines


def ranking(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Xếp hạng gộp các tổ hợp model × pipeline: hạng trong từng thiết kế, rồi trung bình qua các thiết kế."""
    parts = []
    for design, frame in tables.items():
        combos = frame[(frame.model != "benchmark") & frame["MAE"].notna()].copy()     # bỏ lượt chưa chạy
        history = frame.loc[(frame.model == "benchmark") & (frame.pipeline == "hist"), "MAE"].iloc[0]
        for metric, _, _, higher in METRICS:
            combos[f"rank_{metric}"] = combos[metric].rank(ascending=not higher)
        combos["vs_hist_pct"] = 100 * (combos["MAE"] / history - 1)
        parts.append(combos.assign(design=design))
    grouped = pd.concat(parts, ignore_index=True).groupby(["model", "pipeline"])
    rank = pd.DataFrame({
        "rank_MAE": grouped["rank_MAE"].mean(),
        "rank_all": grouped[[f"rank_{metric}" for metric, *_ in METRICS]].mean().mean(axis=1),
        "vs_hist_pct": grouped["vs_hist_pct"].mean(),
        "wins_vs_hist": grouped["vs_hist_pct"].apply(lambda s: int((s < 0).sum())),
        "designs": grouped["design"].nunique(),
    })
    return rank.reset_index().sort_values(["rank_MAE", "rank_all"], ignore_index=True)


def ranking_block(rank: pd.DataFrame, chosen: bool = True) -> list[str]:
    """Bảng xếp hạng gộp; đánh dấu tổ hợp tốt nhất đã chốt và tổ hợp dùng cho demo (``chosen``: dataset chính)."""
    notes = {BEST: "**Tốt nhất (chốt)**", DEMO: "Dùng cho demo"} if chosen else {}
    lines = ["| Hạng | Model | Pipeline | Hạng TB theo MAE | Hạng TB theo 4 thước đo | So với trung bình lịch sử (MAE) | "
             "Số thiết kế hơn trung bình lịch sử | Ghi chú |", "|---|---|---|---|---|---|---|---|"]
    for i, r in rank.iterrows():
        lines.append(f"| {i + 1} | {MODEL[r.model]} | {NAMES[r.pipeline]} | {number(r.rank_MAE, 1)} | "
                     f"{number(r.rank_all, 1)} | {signed(r.vs_hist_pct)}% | {r.wins_vs_hist}/{r.designs} | "
                     f"{notes.get((r.model, r.pipeline), '')} |")
    return lines


def conclusion(rank: pd.DataFrame, tables: dict[str, pd.DataFrame]) -> list[str]:
    """Các câu chốt: model tốt nhất, tổ hợp tốt nhất, so với mốc ngây thơ, tổ hợp dùng cho demo."""
    model, combos = BEST[0], {d: f[f.model != "benchmark"] for d, f in tables.items()}
    history = {d: f.loc[(f.model == "benchmark") & (f.pipeline == "hist"), "MAE"].iloc[0] for d, f in tables.items()}
    wins = sum(f.loc[f.MAE.idxmin(), "model"] == model for f in combos.values())
    lead = int((rank.model == model).cummin().sum())
    tail_model = rank.model.iloc[-1]
    tail = int((rank.model[::-1] == tail_model).cummin().sum())
    spread = max(100 * (s.max() / s.min() - 1) for s in
                 (f.loc[f.model == model, "MAE"] for f in combos.values()))
    gaps = [100 * (f.loc[f.model == tail_model, "MAE"].min() / f.loc[f.model == model, "MAE"].min() - 1)
            for f in combos.values()]

    def row(name: str, pipeline: str) -> pd.Series:
        return rank[(rank.model == name) & (rank.pipeline == pipeline)].iloc[0]

    best, p1, top = row(*BEST), row(model, "p1"), rank.iloc[0]
    lost = [d for d, f in combos.items()
            if f.loc[(f.model == BEST[0]) & (f.pipeline == BEST[1]), "MAE"].iloc[0] >= history[d]]
    name, demo = f"{MODEL[model]} + {NAMES[BEST[1]]}", f"{MODEL[DEMO[0]]} + {NAMES[DEMO[1]]}"
    return [
        f"- **Mô hình tốt nhất: {MODEL[model]}.** {MODEL[model]} có MAE thấp nhất ở {wins}/{len(combos)} thiết kế và "
        f"chiếm {lead} hạng đầu bảng xếp hạng gộp; {MODEL[tail_model]} chiếm {tail} hạng cuối. Chọn model quan trọng hơn "
        f"chọn pipeline nhiều: trong cùng thiết kế, các pipeline của {MODEL[model]} chênh nhau tối đa "
        f"{number(spread, 2)}% MAE, còn MAE tốt nhất của {MODEL[tail_model]} cao hơn của "
        f"{MODEL[model]} {number(min(gaps), 1)}–{number(max(gaps), 1)}%.",
        f"- **Tổ hợp tốt nhất: {name} (online thuần).** Trong ba pipeline chốt trước theo protocol, {name} có hạng trung "
        f"bình theo 4 thước đo tốt nhất ({number(best.rank_all, 1)}; P1: {number(p1.rank_all, 1)}) và hơn trung bình lịch "
        f"sử ở {best.wins_vs_hist}/{best.designs} thiết kế (P1: {p1.wins_vs_hist}/{p1.designs}); theo riêng MAE thì "
        f"{MODEL[model]} + P1 nhỉnh hơn một chút (hạng {number(p1.rank_MAE, 1)} so với {number(best.rank_MAE, 1)}). "
        + ((f"{MODEL[top.model]} + {NAMES[top.pipeline]} đứng hạng 1 theo số nhưng là biến thể làm sau khi đã có kết "
            "quả" + (", chỉ khác P2 ở phần phản ứng khi drift." if top.pipeline == "p3_k0" else "."))
           if top.pipeline in POST_HOC else ""),
        f"- **Không tổ hợp nào hơn rõ rệt cách dự báo ngây thơ:** {name} hơn trung bình lịch sử trung bình "
        f"{number(-best.vs_hist_pct, 2)}% MAE" + (f" và thua ở thiết kế {', '.join(lost)}." if lost else "."),
        f"- **Demo dùng {demo}** (chốt 12/11/2026): đề tài là online + continual learning nên demo cần đủ lớp continual "
        f"(phát hiện drift, replay, phản ứng khi drift). {demo} không phải tổ hợp tốt nhất; tổ hợp tốt nhất vẫn là "
        f"{name}. Khi trình diễn, báo động drift của P3 nên ghi đúng là đợt biến động tăng.",
    ]


def main(out_dir: Path | None = None, data: str | None = None, designs: tuple[str, ...] = DESIGNS) -> None:
    """Ghi ``metrics_all_pipelines.md``, ``.csv`` và ``metrics_all_pipelines_ranking.csv`` vào ``out_dir``
    (mặc định ``results/``, hoặc ``results/data_<data>/`` cho dataset thử nghiệm phụ)."""
    out_dir = results_dir(data) if out_dir is None else out_dir
    out = out_dir / OUT.name
    config = load_experiment()
    dataset = Dataset.load(config, data)
    bench = {design: benchmarks(design, config, dataset) for design in designs}
    tables = {design: table(design, (1,), bench[design], data) for design in designs}

    rank = ranking(tables)
    lines = header(config, bench, dataset, data)
    if data is None:
        lines += ["", "## Kết luận", ""] + conclusion(rank, tables)
    lines += (["", f"## Xếp hạng gộp {len(rank)} tổ hợp model × pipeline (seed 1)", "", ranking_note(len(rank), len(designs)), ""]
              + ranking_block(rank, chosen=data is None) + ["", "## Tổng quan MAE (%), seed 1", ""] + overview(tables))
    for design in designs:
        dates = bench[design].index
        title = (f"## Thiết kế {design} — test {dates[0]:%d/%m/%Y} → {dates[-1]:%d/%m/%Y}, {count(len(dates))} phiên, "
                 "seed 1")
        lines += [""] + design_block(title, tables[design])
    out_dir.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    frames = [tables[d].assign(design=d, seed="1") for d in designs]
    pd.concat(frames, ignore_index=True).to_csv(out.with_suffix(".csv"), index=False, float_format="%.10g")
    rank.to_csv(out_dir / "metrics_all_pipelines_ranking.csv", index=False, float_format="%.10g")
    print(f"→ {out.with_suffix('.md')}")


def cli(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", help="dataset thử nghiệm phụ (datasets.py); bỏ trống = dataset chính")
    parser.add_argument("--designs", nargs="+", default=list(DESIGNS))
    args = parser.parse_args(argv)
    main(data=args.data, designs=tuple(args.designs))


if __name__ == "__main__":
    cli()

"""Thử nghiệm bổ sung (làm sau khi đã có kết quả, KHÔNG thuộc protocol): SGD và PA với một phần bộ feature.

Hai bộ (``--set``):

- ``gold_only``: chỉ giữ 4 feature tính từ chính giá vàng (concept Market Momentum: ``ret_1``, ``mom_2``, ``mom_5``,
  ``vol_20``), bỏ 17 feature vĩ mô / liên thị trường.
- ``no_gold``: ngược lại, bỏ 5 feature có dùng giá vàng lịch sử (4 feature trên và ``gold_silver_ratio_chg_5``, vì tỉ
  số vàng / bạc dùng giá vàng phiên t − 1), giữ 16 feature còn lại. Lưu ý: nhãn học vẫn là lợi suất / ``vol_20`` và
  dự báo nhân lại ``vol_20`` như lượt chính, nên độ lớn dự báo vẫn theo biến động của vàng; model cũng vẫn học hệ
  số chặn từ nhãn quá khứ. Chỉ phần đầu vào bị bỏ thông tin giá vàng.

Câu hỏi: bộ đó dự báo tốt hơn hay kém hơn bộ 21 feature?

Giữ nguyên mọi thứ khác như lượt chính, không tune lại: siêu tham số (``tuned.yaml``, vốn tune trên 21 feature),
ngưỡng bộ phát hiện drift (``detectors.yaml``), lớp continual, chuẩn hoá đóng băng, mốc thời gian, seed 1. Pipeline:
P1, P2, P3 (lượt chính) và P3 không replay (k = 0, như ``variants.p3_k0``). Nhãn học vẫn là lợi suất / ``vol_20``.

So sánh với kết quả 21 feature đã lưu (``results/<thiết kế>/<model>/seed1`` và ``results/variants/<thiết kế>/p3_k0``)
trên đúng các phiên test. Kiểm định Diebold–Mariano (Newey–West) trên |sai số|, Holm trong từng thiết kế (8 phép thử).
Kết quả ghi vào ``experiments/feature_trials/results/<bộ>/`` (không ghi đè, không đụng code và kết quả của
``final/``).

Chạy từ ``module-3/``::

    python -m experiments.feature_trials.feature_subsets                         # bộ gold_only: chạy 5 thiết kế rồi tổng hợp
    python -m experiments.feature_trials.feature_subsets --set no_gold           # bộ no_gold
    python -m experiments.feature_trials.feature_subsets --set no_gold --summary # chỉ tổng hợp lại từ dự báo đã lưu
"""

from __future__ import annotations

import argparse
import dataclasses
import json
from pathlib import Path

import numpy as np
import pandas as pd

from final.experiment.config import load_detectors, load_experiment, load_tuned
from final.experiment.continual import ContinualConfig, DetectorConfig
from final.experiment.data import Dataset, Design, prepare
from final.experiment.metrics import diebold_mariano, holm, point_metrics
from final.experiment.models import model_params
from final.experiment.report import number
from final.experiment.run import run_dir
from final.experiment.runner import run
from final.experiment.tables import benchmarks
from final.experiment.variants import variant_dir

GOLD_FEATURES = ("ret_1", "mom_2", "mom_5", "vol_20")
GOLD_DERIVED = (*GOLD_FEATURES, "gold_silver_ratio_chg_5")      # mọi feature có dùng giá vàng lịch sử
SETS = {
    "gold_only": {"title": "chỉ dùng feature từ giá vàng", "short": "bộ 4",
                  "desc": "chỉ 4 feature giá vàng " + ", ".join(f"`{n}`" for n in GOLD_FEATURES)
                          + " (concept Market Momentum)"},
    "no_gold": {"title": "bỏ mọi feature có giá vàng lịch sử", "short": "bộ 16",
                "desc": "16 feature còn lại sau khi bỏ " + ", ".join(f"`{n}`" for n in GOLD_DERIVED)
                        + ". Nhãn học vẫn là lợi suất / `vol_20` (dự báo nhân lại `vol_20`) và model vẫn học hệ số "
                          "chặn từ nhãn quá khứ: chỉ đầu vào bị bỏ thông tin giá vàng"},
}
MODELS = ("sgd", "pa")
PIPELINES = ("p1", "p2", "p3", "p3_k0")
NAMES = {"p1": "P1", "p2": "P2", "p3": "P3", "p3_k0": "P3 không replay"}
MODEL_NAMES = {"sgd": "SGD", "pa": "PA"}
DESIGNS = ("A", "B", "S2012", "S2016", "S2020")
SEED = 1
HERE = Path(__file__).resolve().parent / "results"     # lưu cạnh file (experiments/feature_trials)
OUT = HERE / "gold_only"                                 # đổi theo --set trong main()


def set_names(key: str, data: Dataset) -> tuple[str, ...]:
    """Tên feature của bộ ``key`` theo thứ tự trong ``concepts.yaml``."""
    if key == "gold_only":
        return GOLD_FEATURES
    return tuple(n for n in data.feature_names if n not in GOLD_DERIVED)


def gold_subset(data: Dataset, names: tuple[str, ...] = GOLD_FEATURES) -> Dataset:
    """Bản ``Dataset`` chỉ giữ các cột ``names`` (theo thứ tự đó); ngày, σ20, nhãn giữ nguyên."""
    missing = [n for n in names if n not in data.feature_names]
    if missing:
        raise KeyError(f"thiếu feature {missing}")
    cols = [data.feature_names.index(n) for n in names]
    return dataclasses.replace(data, feature_names=tuple(names), X_raw=data.X_raw[:, cols])


def run_design(design: str, config: dict, data: Dataset, tuned: dict, detectors: dict) -> None:
    """Chạy SGD, PA × (P1, P2, P3, P3 không replay) với 4 feature giá vàng; ghi dự báo từng model."""
    prepared = prepare(data, Design.from_config(design, config), config)
    for model in MODELS:
        path = OUT / design / model / "predictions.csv"
        if path.exists():
            print(f"bỏ qua {path} — đã có (không ghi đè)")
            continue
        params = model_params(config["models"][model], tuned["models"][model])
        detector = DetectorConfig.from_dict(detectors)
        ks = config["continual"]["feature_ks"]
        main = run(prepared, model, params, ContinualConfig.build(config["continual"], **tuned["continual"]),
                   detector, SEED, ks)
        k0 = run(prepared, model, params,
                 ContinualConfig.build(config["continual"], **{**tuned["continual"], "k": 0}), detector, SEED, ks)
        same = all(np.allclose(main.predictions[p], k0.predictions[p], rtol=1e-12, atol=0) for p in ("p1", "p2"))
        if not same:
            raise RuntimeError(f"{design}/{model}: P1 / P2 của hai lượt không trùng — dừng")
        frame = main.predictions[["y", "p1", "p2", "p3"]].assign(p3_k0=k0.predictions["p3"])
        path.parent.mkdir(parents=True)
        frame.to_csv(path, float_format="%.10g")
        events = {"p3": len(main.drift_events), "p3_k0": len(k0.drift_events)}
        (path.parent / "run_info.json").write_text(json.dumps(
            {"features": list(data.feature_names), "seed": SEED, "model_params": params, "drift_events": events,
             "cost": {"main": main.cost, "k0": k0.cost}}, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
        print(f"xong {path}", flush=True)


def full_forecasts(design: str, model: str) -> pd.DataFrame:
    """Dự báo 21 feature đã lưu: y, P1, P2, P3 (lượt chính) và P3 không replay (biến thể)."""
    frame = pd.read_csv(run_dir(design, model, SEED) / "predictions.csv", index_col="timestamp", parse_dates=True)
    k0 = pd.read_csv(variant_dir(design, "p3_k0", model, SEED) / "predictions.csv", index_col="timestamp",
                     parse_dates=True)
    if not k0.index.equals(frame.index):
        raise RuntimeError(f"{design}/{model}: P3 không replay lệch phiên")
    return frame[["y", "p1", "p2", "p3"]].assign(p3_k0=k0["p3_k0"])


def compare(design: str, hist: pd.Series) -> pd.DataFrame:
    """Một dòng cho mỗi model × pipeline: 4 thước đo của bộ 4 và bộ 21 feature, chênh MAE, DM, Holm."""
    rows = []
    for model in MODELS:
        gold = pd.read_csv(OUT / design / model / "predictions.csv", index_col="timestamp", parse_dates=True)
        full = full_forecasts(design, model)
        if not (gold.index.equals(full.index) and np.allclose(gold["y"], full["y"]) and gold.index.equals(hist.index)):
            raise RuntimeError(f"{design}/{model}: phiên test không khớp")
        y = gold["y"].to_numpy()
        mae_hist = float(np.mean(np.abs(y - hist.to_numpy())))
        for p in PIPELINES:
            g, f = point_metrics(y, gold[p].to_numpy()), point_metrics(y, full[p].to_numpy())
            stat, p_value = diebold_mariano(np.abs(y - gold[p].to_numpy()), np.abs(y - full[p].to_numpy()))
            rows.append({"design": design, "model": model, "pipeline": p,
                         **{f"{k}_gold": g[k] for k in ("DA", "MSE", "MAE", "RMSE")},
                         **{f"{k}_full": f[k] for k in ("DA", "MSE", "MAE", "RMSE")},
                         "dMAE_pct": 100 * (g["MAE"] / f["MAE"] - 1),
                         "gold_vs_hist_pct": 100 * (g["MAE"] / mae_hist - 1),
                         "full_vs_hist_pct": 100 * (f["MAE"] / mae_hist - 1),
                         "DM_MAE": stat, "p_MAE": p_value,
                         "share_up_gold": float(np.mean(gold[p].to_numpy() > 0))})
    out = pd.DataFrame(rows)
    out["p_holm"] = holm(out["p_MAE"]).to_numpy()
    return out


def _pct(x: float, digits: int = 2) -> str:
    return ("+" if x > 0 else "") + number(x, digits) + "%"


def markdown(table: pd.DataFrame, hist: dict[str, dict], key: str) -> str:
    """Báo cáo: bảng MAE từng thiết kế, bảng 4 thước đo, chênh lệch có kiểm định."""
    meta = SETS[key]
    short = meta["short"]
    lines = [f"# Thử nghiệm bổ sung: SGD, PA {meta['title']}", "",
             f"> Sinh bởi `python -m experiments.feature_trials.feature_subsets --set {key}` (chạy từ `module-3/`). Làm sau khi đã có kết quả, "
             "**không thuộc protocol** (quy tắc L10): là phân tích bổ sung, không thay kết luận chính.", "",
             f"- **{short[0].upper() + short[1:]}:** {meta['desc']}. **Bộ 21** = bộ chính thức.",
             "- Giữ nguyên như lượt chính, **không tune lại**: siêu tham số (tune trên bộ 21), ngưỡng phát hiện drift, "
             "lớp continual, chuẩn hoá đóng băng, mốc thời gian, seed 1. Pipeline P3 không replay = k = 0.",
             "- Chấm trên đúng các phiên test của từng thiết kế. DM = Diebold–Mariano trên |sai số| (Newey–West), "
             f"âm = {short} tốt hơn; Holm trong từng thiết kế (8 phép thử).",
             "- \"So với TB lịch sử\" = MAE ÷ MAE của trung bình lịch sử − 1 (âm là tốt hơn).", ""]

    lines += [f"## MAE (%): {short} / bộ 21", "", "| Model | Pipeline | " + " | ".join(DESIGNS) + " |",
              "|---|---|" + "---|" * len(DESIGNS)]
    for model in MODELS:
        for p in PIPELINES:
            cells = []
            for d in DESIGNS:
                r = table[(table.design == d) & (table.model == model) & (table.pipeline == p)].iloc[0]
                g, f = r["MAE_gold"], r["MAE_full"]
                cells.append(f"{'**' if g < f else ''}{number(100 * g, 4)}{'**' if g < f else ''} / "
                             f"{'**' if f < g else ''}{number(100 * f, 4)}{'**' if f < g else ''}")
            lines.append(f"| {MODEL_NAMES[model]} | {NAMES[p]} | " + " | ".join(cells) + " |")
    lines.append("| Mốc | TB lịch sử | " + " | ".join(number(100 * hist[d]["MAE"], 4) for d in DESIGNS) + " |")
    lines += ["", "Số đậm = bộ tốt hơn trong cặp.", ""]

    lines += [f"## Chênh MAE của {short} so với bộ 21 (âm = {short} tốt hơn), p Holm", "",
              "| Model | Pipeline | " + " | ".join(DESIGNS) + " |", "|---|---|" + "---|" * len(DESIGNS)]
    for model in MODELS:
        for p in PIPELINES:
            cells = []
            for d in DESIGNS:
                r = table[(table.design == d) & (table.model == model) & (table.pipeline == p)].iloc[0]
                star = "*" if r["p_holm"] < 0.05 else ""
                cells.append(f"{_pct(r['dMAE_pct'])}{star} (p={number(r['p_holm'], 3)})")
            lines.append(f"| {MODEL_NAMES[model]} | {NAMES[p]} | " + " | ".join(cells) + " |")
    lines += ["", "\\* = có ý nghĩa ở mức 5% sau Holm.", ""]

    lines += [f"## So với trung bình lịch sử (MAE): {short} / bộ 21", "",
              "| Model | Pipeline | " + " | ".join(DESIGNS) + f" | Số thiết kế hơn TB lịch sử ({short} / bộ 21) |",
              "|---|---|" + "---|" * (len(DESIGNS) + 1)]
    for model in MODELS:
        for p in PIPELINES:
            part = table[(table.model == model) & (table.pipeline == p)].set_index("design").loc[list(DESIGNS)]
            cells = [f"{_pct(r['gold_vs_hist_pct'])} / {_pct(r['full_vs_hist_pct'])}" for _, r in part.iterrows()]
            wins = f"{int((part['gold_vs_hist_pct'] < 0).sum())}/5 / {int((part['full_vs_hist_pct'] < 0).sum())}/5"
            lines.append(f"| {MODEL_NAMES[model]} | {NAMES[p]} | " + " | ".join(cells) + f" | {wins} |")
    lines.append("")

    for d in DESIGNS:
        lines += [f"## Thiết kế {d}: 4 thước đo ({short} / bộ 21)", "",
                  f"| Model | Pipeline | DA (%) | MSE (%²) | MAE (%) | RMSE (%) | Tỉ lệ dự báo tăng, {short} (%) |",
                  "|---|---|---|---|---|---|---|"]
        for model in MODELS:
            for p in PIPELINES:
                r = table[(table.design == d) & (table.model == model) & (table.pipeline == p)].iloc[0]
                cells = [f"{number(s * r[f'{k}_gold'], n)} / {number(s * r[f'{k}_full'], n)}"
                         for k, s, n in (("DA", 100, 2), ("MSE", 1e4, 4), ("MAE", 100, 4), ("RMSE", 100, 4))]
                lines.append(f"| {MODEL_NAMES[model]} | {NAMES[p]} | " + " | ".join(cells)
                             + f" | {number(100 * r['share_up_gold'], 1)} |")
        h = hist[d]
        lines.append(f"| Mốc | TB lịch sử | {number(100 * h['DA'], 2)} | {number(1e4 * h['MSE'], 4)} | "
                     f"{number(100 * h['MAE'], 4)} | {number(100 * h['RMSE'], 4)} | 100,0 |")
        lines.append("")
    return "\n".join(lines)


def summary(config: dict, data: Dataset, key: str) -> None:
    """Gộp 5 thiết kế thành ``summary.md`` và ``summary.csv``."""
    frames, hist = [], {}
    for d in DESIGNS:
        bench = benchmarks(d, config, data)
        hist[d] = point_metrics(bench["y"].to_numpy(), bench["hist"].to_numpy())
        frames.append(compare(d, bench["hist"]))
    table = pd.concat(frames, ignore_index=True)
    table.to_csv(OUT / "summary.csv", index=False, float_format="%.10g")
    (OUT / "summary.md").write_text(markdown(table, hist, key) + "\n", encoding="utf-8")
    print(f"ghi {OUT / 'summary.md'}")


def main() -> None:
    """Đọc tham số dòng lệnh rồi chạy."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--set", default="gold_only", choices=SETS, dest="key")
    parser.add_argument("--designs", nargs="+", default=list(DESIGNS), choices=DESIGNS)
    parser.add_argument("--summary", action="store_true", help="chỉ tổng hợp từ dự báo đã lưu")
    args = parser.parse_args()
    global OUT
    OUT = HERE / args.key
    config = load_experiment()
    data = Dataset.load(config)
    if not args.summary:
        subset, tuned, detectors = gold_subset(data, set_names(args.key, data)), load_tuned(), load_detectors()
        print(f"{args.key}: {len(subset.feature_names)} feature {subset.feature_names}", flush=True)
        for design in args.designs:
            run_design(design, config, subset, tuned, detectors)
    summary(config, data, args.key)


if __name__ == "__main__":
    main()

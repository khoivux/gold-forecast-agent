"""Offline đúng cơ chế, CÙNG thông tin với online: mỗi phiên test học lại theo lô trên mọi nhãn đã biết, rồi dự báo.

Bổ sung sau kết quả (quy tắc L10), chỉ để đối chiếu; không thay pipeline nào của protocol. Nhật ký mục 15.

**Câu hỏi:** offline (mỗi lần học tối ưu trên toàn bộ dữ liệu, theo lô, tới hội tụ) hay online (học từng mẫu một,
mỗi mẫu một bước) tốt hơn, khi hai bên **biết đúng cùng một lượng dữ liệu**?

**Tập test chung.** Mọi pipeline chấm đúng các phiên ``test_idx`` của lượt chính trong từng thiết kế (A, B, S2012,
S2016, S2020). Trước tập test, P2/P3 học online không chấm điểm (B, S20xx) hoặc chỉ pretrain (A); trong tập test, tại
mỗi phiên t mọi pipeline chỉ dùng nhãn của các phiên < t (trễ nhãn 1 phiên), không ai học phiên đề thi D5.

=========  ========================================================================================================
Pipeline   Trong tập test, tại phiên t
=========  ========================================================================================================
OFF-1      offline truyền thống: train theo lô MỘT lần trên đoạn trước test, đóng băng (``offline_batch``)
OFF-R      offline học lại toàn bộ: train lại TỪ ĐẦU theo lô trên mọi nhãn đã biết đến t − 1 (bỏ đề thi), dự báo t
P1         (phụ) online đóng băng: model online pretrain từng mẫu trên đoạn trước test rồi đóng băng (P1 của protocol)
P2         online: dự báo t rồi học nhãn mới, từng mẫu một bước
P3         online + continual: như P2, thêm replay và phản ứng khi drift
=========  ========================================================================================================

Bản theo lô, siêu tham số (tune D3 trên 2003–2008, quy tắc hoà 0,1%) và cách gọi dùng lại đúng ``offline_batch``.
Mỗi lần học lại đều train từ đầu (không khởi động từ nghiệm lần trước).

Kết quả: ``results/offline_refit/<thiết kế>/<model>/seed<s>/predictions.csv`` và ``results/offline_refit/summary.csv``,
``pairs.csv``, ``summary.md``.

Chạy từ ``module-3/`` (cần ``.venv``)::

    python -m final.experiment.offline_refit                    # 5 thiết kế, seed 1, học lại mỗi phiên
    python -m final.experiment.offline_refit --designs A --seeds 2 3 4 5
"""

from __future__ import annotations

import argparse
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning

from final.experiment import offline_batch as ob
from final.experiment.config import RESULTS_DIR, load_experiment
from final.experiment.data import Dataset, Design, Prepared, prepare
from final.experiment.evaluate import read_predictions
from final.experiment.metrics import diebold_mariano, holm, point_metrics

OUT_DIR = RESULTS_DIR / "offline_refit"
MODELS, DESIGNS, NAMES = ob.MODELS, ob.DESIGNS, ob.NAMES
PIPES = ("off1", "offr", "p1", "p2", "p3")
LABEL = {"off1": "OFF-1", "offr": "OFF-R", "p1": "P1 (online đóng băng)", "p2": "P2", "p3": "P3"}
# (A, B): Δ = MAE_A / MAE_B − 1, âm là A tốt hơn. Holm trên 4 model × các cặp này, riêng từng thiết kế.
PAIRS = (("offr", "p2"), ("offr", "p3"), ("off1", "p2"), ("off1", "p3"), ("off1", "offr"), ("p3", "p2"),
         ("off1", "p1"))


def learnable_mask(prepared: Prepared) -> np.ndarray:
    """Phiên được phép học: mọi phiên có nhãn (offline_idx ∪ online_idx), trừ phiên đề thi D5."""
    mask = np.zeros(len(prepared.dates), dtype=bool)
    mask[prepared.offline_idx] = True
    mask[prepared.online_idx] = True
    return mask & ~prepared.exam


def refit_forecasts(model: str, params: dict, prepared: Prepared, seed: int, every: int = 1,
                    steps: np.ndarray | None = None) -> tuple[np.ndarray, int, float]:
    """OFF-R: tại mỗi phiên test t (mỗi ``every`` phiên thì học lại), train theo lô trên mọi phiên học được < t.

    ``steps``: chỉ chạy các phiên test này (để test nhanh); mặc định toàn bộ ``test_idx``.
    Trả (dự báo ở thang lợi suất gốc, số lần train, số giây).
    """
    steps = prepared.test_idx if steps is None else steps
    learnable = learnable_mask(prepared)
    learner, fits, start = None, 0, time.perf_counter()
    forecasts = np.empty(len(steps))
    for i, t in enumerate(steps):
        if learner is None or i % every == 0:
            known = np.flatnonzero(learnable[:t])            # nhãn của phiên s < t đã biết tại phiên t
            learner = ob.build_batch(model, params, seed)    # train lại từ đầu, không khởi động từ nghiệm trước
            with warnings.catch_warnings():
                warnings.simplefilter("error", ConvergenceWarning)
                learner.fit(prepared.X[known], prepared.y_scaled[known])
            fits += 1
        forecasts[i] = learner.predict(prepared.X[t:t + 1])[0] * prepared.sigma[t]
    return forecasts, fits, time.perf_counter() - start


def off1_forecasts(design: str, model: str, params: dict, prepared: Prepared, seed: int) -> np.ndarray:
    """OFF-1: lấy từ ``results/offline_batch`` nếu đã có (kiểm khớp phiên), không thì train lại một lần."""
    path = ob.OUT_DIR / design / model / f"seed{seed}" / "predictions.csv"
    if path.exists():
        saved = pd.read_csv(path, index_col="timestamp", parse_dates=True)
        if saved.index.equals(pd.DatetimeIndex(prepared.dates[prepared.test_idx])):
            return saved["p1_batch"].to_numpy()
    return ob.fit_predict(model, params, prepared, prepared.offline_idx, prepared.test_idx, seed)


def run_design(design: str, config: dict, data: Dataset, params: dict[str, dict], seed: int, every: dict[str, int]
               ) -> tuple[dict[str, pd.DataFrame], list[dict]]:
    """Dự báo OFF-1, OFF-R của 4 model trên tập test chung, ghép với P1, P2, P3 của lượt chính."""
    prepared = prepare(data, Design.from_config(design, config), config)
    frames, costs = {}, []
    for model in MODELS:
        main = read_predictions(design, model, seed)
        if main is None:
            raise FileNotFoundError(f"chưa có lượt chính {design}/{model}/seed{seed}")
        if not main.index.equals(pd.DatetimeIndex(prepared.dates[prepared.test_idx], name="timestamp")):
            raise RuntimeError(f"{design}/{model}: tập test lệch lượt chính")
        if not np.allclose(main["y"].to_numpy(), prepared.y[prepared.test_idx]):
            raise RuntimeError(f"{design}/{model}: nhãn lệch lượt chính")
        offr, fits, seconds = refit_forecasts(model, params[model], prepared, seed, every[model])
        frame = main[["y", "p1", "p2", "p3", "exam", "roll"]].copy()
        frame.insert(1, "offr", offr)
        frame.insert(1, "off1", off1_forecasts(design, model, params[model], prepared, seed))
        path = OUT_DIR / design / model / f"seed{seed}" / "predictions.csv"
        path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(path)
        frames[model] = frame
        costs.append({"design": design, "model": model, "seed": seed, "every": every[model], "fits_offr": fits,
                      "seconds_offr": round(seconds, 2), "n_test": len(frame)})
        print(f"  {design} {model}: {fits} lần học lại, {seconds:.0f} s", flush=True)
    return frames, costs


def metrics_rows(design: str, frames: dict[str, pd.DataFrame], seed: int, drop_roll: bool) -> list[dict]:
    """Bốn thước đo của 5 pipeline × 4 model."""
    rows = []
    for model, frame in frames.items():
        part = frame[~frame["roll"]] if drop_roll else frame
        y = part["y"].to_numpy()
        for pipe in PIPES:
            rows.append({"design": design, "model": model, "seed": seed, "drop_roll": drop_roll, "pipeline": pipe,
                         **point_metrics(y, part[pipe].to_numpy())})
    return rows


def pair_rows(design: str, frames: dict[str, pd.DataFrame], seed: int, drop_roll: bool) -> pd.DataFrame:
    """DM (Newey–West) trên |e| cho các cặp ``PAIRS``; Holm trên 4 model × số cặp, riêng thiết kế này."""
    rows = []
    for model, frame in frames.items():
        part = frame[~frame["roll"]] if drop_roll else frame
        y = part["y"].to_numpy()
        for a, b in PAIRS:
            ea, eb = np.abs(y - part[a].to_numpy()), np.abs(y - part[b].to_numpy())
            stat, p = diebold_mariano(ea, eb)
            rows.append({"design": design, "model": model, "seed": seed, "drop_roll": drop_roll, "pair": f"{a}-{b}",
                         "a": a, "b": b, "dMAE%": 100 * (ea.mean() / eb.mean() - 1), "DM": stat, "p": p})
    table = pd.DataFrame(rows)
    table["p_holm"] = holm(table["p"]).to_numpy()
    return table


# ---------------------------------------------------------------------------------------------- báo cáo Markdown

def _n(x: float, digits: int = 4) -> str:
    return f"{x:.{digits}f}".replace(".", ",")


def _d(x: float) -> str:
    return f"{x:+.2f}%".replace(".", ",").replace("-", "−")


def _p(x: float) -> str:
    return "< 0,001" if x < 0.001 else _n(x, 3)


def _verdict(row: pd.Series, a: str, b: str) -> str:
    better = LABEL[a] if row["dMAE%"] < 0 else LABEL[b]
    return f"**{better}**" if row["p_holm"] < 0.05 else f"{better}, không ý nghĩa"


def mae_table(metrics: pd.DataFrame, seed: int, drop_roll: bool) -> list[str]:
    """MAE (%) của 5 pipeline; đậm = nhỏ nhất trong dòng."""
    part = metrics[(metrics["seed"] == seed) & (metrics["drop_roll"] == drop_roll)]
    lines = ["| Thiết kế | Model | OFF-1 | OFF-R | P2 | P3 | P1 (online đóng băng) |", "|---|---|---|---|---|---|---|"]
    for design in DESIGNS:
        for model in MODELS:
            cell = part[(part["design"] == design) & (part["model"] == model)].set_index("pipeline")["MAE"]
            if cell.empty:
                continue
            best = cell.min()
            fmt = {p: (f"**{_n(100 * cell[p])}**" if cell[p] == best else _n(100 * cell[p])) for p in PIPES}
            lines.append(f"| {design} | {model.upper()} | {fmt['off1']} | {fmt['offr']} | {fmt['p2']} | {fmt['p3']} | "
                         f"{fmt['p1']} |")
    return lines


def pair_table(pairs: pd.DataFrame, seed: int, drop_roll: bool, chosen: tuple[tuple[str, str], ...]) -> list[str]:
    """Δ MAE, p sau Holm và bên tốt hơn cho các cặp ``chosen``."""
    part = pairs[(pairs["seed"] == seed) & (pairs["drop_roll"] == drop_roll)]
    head = "| Thiết kế | Model | " + " | ".join(f"{LABEL[a]} vs {LABEL[b]}: Δ (p Holm) | Bên tốt hơn" for a, b in chosen) + " |"
    lines = [head, "|---|---|" + "---|---|" * len(chosen)]
    for design in DESIGNS:
        for model in MODELS:
            cells = []
            for a, b in chosen:
                row = part[(part["design"] == design) & (part["model"] == model) & (part["pair"] == f"{a}-{b}")]
                if row.empty:
                    break
                r = row.iloc[0]
                cells += [f"{_d(r['dMAE%'])} ({_p(r['p_holm'])})", _verdict(r, a, b)]
            if cells:
                lines.append(f"| {design} | {model.upper()} | " + " | ".join(cells) + " |")
    return lines


def count_table(pairs: pd.DataFrame, seed: int, a: str, bs: tuple[str, ...]) -> list[str]:
    """Đếm số ô (thiết kế) mỗi bên thắng, và thắng có ý nghĩa, theo model."""
    part = pairs[(pairs["seed"] == seed) & (~pairs["drop_roll"])]
    head = "| Model | " + " | ".join(f"{LABEL[a]} thắng {LABEL[b]} (có ý nghĩa) | {LABEL[b]} thắng (có ý nghĩa)" for b in bs)
    lines = [head + " |", "|---|" + "---|---|" * len(bs)]
    for model in [*MODELS, "Tổng"]:
        cells = []
        for b in bs:
            rows = part[part["pair"] == f"{a}-{b}"]
            rows = rows if model == "Tổng" else rows[rows["model"] == model]
            sig = rows["p_holm"] < 0.05
            win_a, win_b = rows["dMAE%"] < 0, rows["dMAE%"] >= 0
            cells += [f"{int(win_a.sum())}/{len(rows)} ({int((win_a & sig).sum())})",
                      f"{int(win_b.sum())}/{len(rows)} ({int((win_b & sig).sum())})"]
        name = f"**{model}**" if model == "Tổng" else model.upper()
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return lines


def markdown(metrics: pd.DataFrame, pairs: pd.DataFrame, costs: pd.DataFrame, chosen: dict, every: dict) -> str:
    lines = [
        "# Offline so với online trên cùng tập test",
        "",
        "> Sinh bởi `python -m final.experiment.offline_refit` (chạy từ `module-3/`). **Bổ sung sau kết quả (quy tắc L10),"
        " chỉ để đối chiếu.** Nhật ký mục 15.",
        "",
        "- **Tập test chung:** trong mỗi thiết kế, mọi pipeline chấm đúng cùng các phiên test của lượt chính. Tại phiên t,"
        " mọi pipeline chỉ dùng nhãn của các phiên < t; không ai học phiên đề thi D5.",
        "- **OFF-1** = offline truyền thống: train theo lô một lần trên đoạn trước test, đóng băng."
        " **OFF-R** = offline học lại toàn bộ: mỗi phiên test train lại từ đầu theo lô trên mọi nhãn đã biết"
        f" (học lại mỗi {', '.join(f'{m.upper()} {k}' for m, k in every.items())} phiên)."
        " **P2** = online (từng mẫu một bước). **P3** = online + continual. **P1** = model online pretrain từng mẫu rồi"
        " đóng băng (P1 của protocol, gọi lại là \"online đóng băng\"; chỉ để tham khảo).",
        "- Bản theo lô: " + "; ".join(f"M-{m.upper()} ↔ `{NAMES[m]}` ({', '.join(f'{k} = {v}' for k, v in chosen[m].items())})"
                                      for m in MODELS) + ". Tune D3 trên 2003–2008, dùng chung cho OFF-1 và OFF-R.",
        "- Δ = MAE(bên trái) / MAE(bên phải) − 1, âm là bên trái tốt hơn. p = Diebold–Mariano (Newey–West) trên |e|, hiệu"
        f" chỉnh Holm trên 4 model × {len(PAIRS)} cặp trong từng thiết kế. Bên tốt hơn in đậm khi p Holm < 0,05.",
        "- Hai mốc ngây thơ không đưa vào bảng.",
        "",
        "## Bảng 1. MAE (%) trên tập test chung, seed 1",
        "",
        *mae_table(metrics, 1, False),
        "",
        "## Bảng 2. Câu hỏi chính — offline học lại toàn bộ (OFF-R) so với online (P2) và online + continual (P3)",
        "",
        *pair_table(pairs, 1, False, (("offr", "p2"), ("offr", "p3"))),
        "",
        "## Bảng 3. Offline chuẩn (OFF-1, train một lần) so với online (P2) và online + continual (P3)",
        "",
        *pair_table(pairs, 1, False, (("off1", "p2"), ("off1", "p3"))),
        "",
        "## Bảng 4. Đếm theo model (5 thiết kế, seed 1)",
        "",
        "Ô = số thiết kế bên đó có MAE thấp hơn / 5 (trong ngoặc: số lần thắng có ý nghĩa sau Holm).",
        "",
        *count_table(pairs, 1, "offr", ("p2", "p3")),
        "",
        *count_table(pairs, 1, "off1", ("p2", "p3")),
        "",
        "## Bảng 5. Các cặp phụ: offline có cần học lại không (OFF-1 vs OFF-R), continual (P3 vs P2), cùng đóng băng"
        " (OFF-1 vs P1)",
        "",
        *pair_table(pairs, 1, False, (("off1", "offr"), ("p3", "p2"), ("off1", "p1"))),
        "",
        "## Bảng 6. Kiểm độ vững: bỏ các phiên chuyển hợp đồng GC=F (D12-1), seed 1",
        "",
        *mae_table(metrics, 1, True),
        "",
        *pair_table(pairs, 1, True, (("offr", "p2"), ("offr", "p3"), ("off1", "p2"), ("off1", "p3"))),
        "",
    ]
    if (metrics["seed"] != 1).any():
        a = metrics[(metrics["design"] == "A") & (~metrics["drop_roll"])]
        lines += ["## Bảng 7. Thiết kế A, MAE (%) trung bình qua các seed", "",
                  "| Model | Số seed | OFF-1 | OFF-R | P2 | P3 | P1 (online đóng băng) |", "|---|---|---|---|---|---|---|"]
        for model in MODELS:
            g = a[a["model"] == model].groupby("pipeline")["MAE"].mean()
            n = a[a["model"] == model]["seed"].nunique()
            lines.append(f"| {model.upper()} | {n} | " + " | ".join(_n(100 * g[p]) for p in ("off1", "offr", "p2", "p3", "p1"))
                         + " |")
        lines.append("")
    c = costs[costs["seed"] == 1]
    lines += ["## Bảng 8. Chi phí của OFF-R (seed 1)", "",
              "| Thiết kế | Model | Số phiên test | Học lại mỗi | Số lần train | Giây |", "|---|---|---|---|---|---|"]
    for _, r in c.iterrows():
        lines.append(f"| {r['design']} | {r['model'].upper()} | {r['n_test']} | {r['every']} | {r['fits_offr']} | "
                     f"{_n(r['seconds_offr'], 1)} |")
    lines += ["", "Để so: P2 của lượt chính cập nhật một bước mỗi phiên, cả đoạn 2009–2026 mất khoảng 1–3,5 giây mỗi model"
              " (`run_info.json`, mục `cost`)."]
    return "\n".join(lines) + "\n"


def _merge(path, new: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    """Gộp với file cũ: lượt mới thay các dòng cùng khoá."""
    if path.exists():
        old = pd.read_csv(path)
        old = old[~old.set_index(keys).index.isin(new.set_index(keys).index)]
        new = pd.concat([old, new], ignore_index=True)
    new.to_csv(path, index=False)
    return new


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--designs", nargs="+", default=list(DESIGNS), choices=DESIGNS)
    parser.add_argument("--seeds", nargs="+", type=int, default=[1])
    parser.add_argument("--every", type=int, default=1, help="học lại mỗi bao nhiêu phiên (mọi model)")
    parser.add_argument("--every-arf", type=int, default=None, help="riêng RandomForest (mặc định = --every)")
    args = parser.parse_args()
    every = {m: args.every for m in MODELS}
    if args.every_arf:
        every["arf"] = args.every_arf

    config = load_experiment()
    data = Dataset.load(config)
    chosen = ob.tune(config, data, seed=1)[0]["rule"]
    print("tham số theo lô (D3):", chosen, flush=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    metrics, pairs, costs = [], [], []
    for seed in args.seeds:
        for design in args.designs:
            if seed != 1 and design != "A":
                continue                                   # lượt chính chỉ có nhiều seed ở thiết kế A
            frames, cost = run_design(design, config, data, chosen, seed, every)
            costs += cost
            for drop_roll in (False, True):
                metrics += metrics_rows(design, frames, seed, drop_roll)
                pairs.append(pair_rows(design, frames, seed, drop_roll))
    keys = ["design", "model", "seed"]
    metrics = _merge(OUT_DIR / "summary.csv", pd.DataFrame(metrics), keys + ["drop_roll", "pipeline"])
    pairs = _merge(OUT_DIR / "pairs.csv", pd.concat(pairs, ignore_index=True), keys + ["drop_roll", "pair"])
    costs = _merge(OUT_DIR / "cost.csv", pd.DataFrame(costs), keys)
    for frame in (metrics, pairs):
        frame["drop_roll"] = frame["drop_roll"].astype(bool)
    order = {d: i for i, d in enumerate(DESIGNS)}
    costs = costs.sort_values(["seed", "design", "model"], key=lambda s: s.map(order) if s.name == "design" else
                              (s.map({m: i for i, m in enumerate(MODELS)}) if s.name == "model" else s))
    (OUT_DIR / "summary.md").write_text(markdown(metrics, pairs, costs, chosen, every), encoding="utf-8")
    print("ghi", OUT_DIR / "summary.md")


if __name__ == "__main__":
    main()

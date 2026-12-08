"""Offline truyền thống đúng nghĩa: 4 model THEO LÔ, tối ưu trên toàn bộ dữ liệu train tới hội tụ, rồi đóng băng.

Bổ sung sau kết quả (quy tắc L10), chỉ để đối chiếu; không thay P1 của protocol. P1 của protocol là chính model online
pretrain từng mẫu rồi đóng băng (protocol mục 3, "một thuật toán từ pretrain đến online"), nên không phải offline
truyền thống. Module này trả lời: nếu P1 là model theo lô chuẩn thì kết luận "online ≈ offline" có đổi không?

Bản theo lô tương ứng của 4 model online (cùng họ model, cùng loss, cùng đầu vào):

============  ===============================================  ==================================================
Model online  Bản theo lô (scikit-learn)                       Giữ giống model online
============  ===============================================  ==================================================
M-SGD         ``BatchHuber`` (L-BFGS tới hội tụ, xem dưới)       ĐÚNG hàm mục tiêu của SGDRegressor: Huber δ = 1,35 + L2
M-PA          ``LinearSVR`` (liblinear, loss ε-insensitive)     loss ε-insensitive, ε = 1,0
M-ARF         ``RandomForestRegressor`` (cây CART, bootstrap)   30 cây, mỗi lần tách xét 60% feature
M-SGBR        ``GradientBoostingRegressor`` (loss bình phương)  mỗi cây xét 75% feature
============  ===============================================  ==================================================

``BatchHuber`` thay cho ``sklearn.linear_model.HuberRegressor``: bản sklearn ước lượng thêm thang σ và dừng theo ngưỡng
tương đối của hàm mục tiêu (``ftol`` mặc định của L-BFGS-B), nên đổi hẳn nhãn một phiên mà nghiệm không đổi — chưa
hội tụ thật. ``BatchHuber`` tối ưu đúng hàm mục tiêu mà ``SGDRegressor(loss="huber")`` tối ưu từng mẫu:
trung bình loss Huber(δ) + α/2·‖w‖², bằng L-BFGS-B với gradient giải tích, ``ftol`` = 1e-15, ``gtol`` = 1e-10.

Quy trình, giữ đúng các quy ước của thí nghiệm chính:

1. **Cùng dữ liệu và cùng nhãn:** feature chuẩn hoá đóng băng ``Prepared.X``, học nhãn ``y / σ20``, dự báo nhân lại σ20
   rồi chấm trên lợi suất gốc.
2. **Tune** (D3): mỗi bộ trong lưới học trên 2003–2006, chấm MAE trên 2007–2008 (thiết kế ``tune``, không đọc dữ liệu sau
   2008). Chọn bằng ``tune.pick``: nhỏ nhất, chênh dưới 0,1% lấy bộ đứng trước (lưới viết từ đơn giản đến phức tạp).
3. **Train một lần** trên ``offline_idx`` của từng thiết kế (đúng cửa sổ của P1: A học 2003–2008, B học 2003–2023,
   S20xx học 2003–20xx), rồi **đóng băng**, dự báo mọi phiên test.
4. **So sánh** trên đúng các phiên test của lượt chính: với P1, P2, P3 và hai mốc ngây thơ. Diebold–Mariano trên |e|
   (Newey–West), Holm trên 4 model × 4 phép so trong mỗi thiết kế.

Kết quả: ``results/offline_batch/<thiết kế>/<model>/seed<s>/predictions.csv``, ``results/offline_batch/tuning.csv``,
``results/offline_batch/summary.csv`` và ``results/offline_batch/summary.md``.

Chạy từ ``module-3/``::

    python -m final.experiment.offline_batch                  # tune + 5 thiết kế, seed 1
    python -m final.experiment.offline_batch --seeds 1 2 3 4 5 --designs A
"""

from __future__ import annotations

import argparse
import itertools
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.exceptions import ConvergenceWarning
from scipy.optimize import minimize
from sklearn.svm import LinearSVR

from final.experiment.config import RESULTS_DIR, load_experiment
from final.experiment.data import Dataset, Design, Prepared, prepare
from final.experiment.evaluate import read_predictions
from final.experiment.metrics import diebold_mariano, holm, point_metrics
from final.experiment.tables import benchmarks
from final.experiment.tune import pick

OUT_DIR = RESULTS_DIR / "offline_batch"
MODELS = ("sgd", "pa", "arf", "sgbr")
DESIGNS = ("A", "B", "S2012", "S2016", "S2020")
NAMES = {"sgd": "BatchHuber", "pa": "LinearSVR", "arf": "RandomForestRegressor",
         "sgbr": "GradientBoostingRegressor"}

# Lưới tune, viết từ đơn giản đến phức tạp (bộ đứng trước thắng khi hoà).
#  - Tuyến tính: phạt mạnh (đơn giản) → phạt yếu. Huber: alpha lớn trước; SVR: C nhỏ trước.
#  - Cây: lá lớn / cây nông / ít vòng trước.
#  Lưới lần đầu (alpha ≤ 100, C ≥ 1e-4, lá ≤ 200, ≥ 50 vòng) cho cả 4 model chọn đúng mép phạt mạnh nhất, nên đã nới
#  thêm về phía đơn giản cho tới khi điểm chọn nằm trong lưới. Việc nới chỉ dựa trên MAE 2007–2008, làm trước khi xem
#  bất kỳ kết quả test nào.
GRIDS = {
    # BatchHuber: alpha nhân với ½‖w‖² cộng TRUNG BÌNH loss (đúng thang của SGDRegressor, ở đó alpha = 1e-4)
    "sgd": {"alpha": [1000.0, 300.0, 100.0, 30.0, 10.0, 3.0, 1.0, 0.3, 0.1, 0.03, 0.01, 0.003, 0.001, 0.0001]},
    "pa": {"C": [1e-7, 3e-7, 1e-6, 3e-6, 1e-5, 3e-5, 0.0001, 0.001, 0.01, 0.1, 1.0]},
    # lá tính theo tỉ lệ số mẫu train (float của sklearn), để cùng độ phức tạp ở mọi thiết kế (A học 1.469 phiên, B 5.200)
    "arf": {"min_samples_leaf": [0.5, 0.3, 0.2, 0.1, 0.05, 0.02, 0.01, 0.005, 0.002]},
    "sgbr": {"n_estimators": [10, 25, 50, 100, 200], "max_depth": [1, 2, 3], "learning_rate": [0.002, 0.005, 0.01, 0.05, 0.1]},
}


def grid(space: dict) -> list[dict]:
    """Mọi tổ hợp của lưới theo thứ tự viết (bộ đầu = đơn giản nhất)."""
    keys = list(space)
    return [dict(zip(keys, values)) for values in itertools.product(*(space[k] for k in keys))]


class BatchHuber:
    """Hồi quy tuyến tính theo lô: argmin_{w,b} mean(Huber_δ(y − Xw − b)) + α/2·‖w‖² (không phạt b).

    Đúng hàm mục tiêu của ``SGDRegressor(loss="huber", penalty="l2", epsilon=δ, alpha=α)``; khác ở cách tối ưu: toàn
    bộ dữ liệu cùng lúc, L-BFGS-B tới hội tụ (hàm lồi nên nghiệm duy nhất về giá trị hàm mục tiêu).
    """

    def __init__(self, alpha: float, epsilon: float = 1.35):
        self.alpha, self.epsilon = float(alpha), float(epsilon)

    def _objective(self, theta: np.ndarray, X: np.ndarray, y: np.ndarray) -> tuple[float, np.ndarray]:
        w, b = theta[:-1], theta[-1]
        r = y - X @ w - b
        big = np.abs(r) > self.epsilon
        loss = np.where(big, self.epsilon * (np.abs(r) - self.epsilon / 2), 0.5 * r * r).mean()
        g = np.where(big, self.epsilon * np.sign(r), r)            # −∂loss/∂(dự báo) từng mẫu
        grad = np.append(-(X.T @ g) / len(r) + self.alpha * w, -g.mean())
        return loss + 0.5 * self.alpha * (w @ w), grad

    def fit(self, X: np.ndarray, y: np.ndarray) -> "BatchHuber":
        result = minimize(self._objective, np.zeros(X.shape[1] + 1), args=(X, y), jac=True, method="L-BFGS-B",
                          options={"maxiter": 20_000, "ftol": 1e-15, "gtol": 1e-10})
        if not result.success and "ABNORMAL" not in str(result.message):
            raise RuntimeError(f"BatchHuber không hội tụ: {result.message}")
        self.coef_, self.intercept_, self.result_ = result.x[:-1], float(result.x[-1]), result
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return X @ self.coef_ + self.intercept_


def build_batch(model: str, params: dict, seed: int):
    """Model theo lô của ``model`` với siêu tham số ``params``."""
    if model == "sgd":
        return BatchHuber(alpha=params["alpha"], epsilon=1.35)
    if model == "pa":
        return LinearSVR(epsilon=1.0, C=params["C"], loss="epsilon_insensitive", dual=True, fit_intercept=True,
                         intercept_scaling=10.0, max_iter=200_000, tol=1e-6, random_state=seed)
    if model == "arf":
        return RandomForestRegressor(n_estimators=30, max_features=0.6, bootstrap=True,
                                     min_samples_leaf=params["min_samples_leaf"], n_jobs=-1, random_state=seed)
    if model == "sgbr":
        return GradientBoostingRegressor(loss="squared_error", max_features=0.75, random_state=seed, **params)
    raise ValueError(f"model lạ: {model}")


def fit_predict(model: str, params: dict, prepared: Prepared, train_idx: np.ndarray, predict_idx: np.ndarray,
                seed: int) -> np.ndarray:
    """Train theo lô trên ``train_idx`` (nhãn y/σ20) rồi dự báo ``predict_idx`` ở thang lợi suất gốc."""
    learner = build_batch(model, params, seed)
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)      # chưa hội tụ thì dừng, không âm thầm dùng
        learner.fit(prepared.X[train_idx], prepared.y_scaled[train_idx])
    return learner.predict(prepared.X[predict_idx]) * prepared.sigma[predict_idx]


def tune(config: dict, data: Dataset, seed: int = 1) -> tuple[dict[str, dict[str, dict]], pd.DataFrame]:
    """D3 cho bản theo lô: học 2003–2006, chấm MAE 2007–2008.

    Trả hai bộ tham số cho mỗi model: ``rule`` = quy tắc D3 (nhỏ nhất, hoà 0,1% lấy bộ đơn giản hơn) — kết quả chính;
    ``argmin`` = MAE nhỏ nhất tuyệt đối (bỏ quy tắc hoà) — kiểm độ nhạy.
    """
    prepared = prepare(data, Design.from_config("tune", config), config)
    if prepared.dates[prepared.test_idx].max() > pd.Timestamp("2008-12-31"):
        raise RuntimeError("tune đọc dữ liệu sau 2008")
    y = prepared.y[prepared.test_idx]
    rows, chosen = [], {"rule": {}, "argmin": {}}
    for model in MODELS:
        candidates = grid(GRIDS[model])
        scores = []
        for params in candidates:
            forecast = fit_predict(model, params, prepared, prepared.offline_idx, prepared.test_idx, seed)
            scores.append(float(np.mean(np.abs(y - forecast))))
            rows.append({"model": model, **{k: str(v) for k, v in params.items()}, "MAE": scores[-1]})
        best = pick(scores, config["tie_tolerance"])
        lowest = int(np.argmin(scores))
        chosen["rule"][model], chosen["argmin"][model] = candidates[best], candidates[lowest]
        block = rows[-len(candidates):]
        for i, row in enumerate(block):
            row["chosen"], row["argmin"] = i == best, i == lowest
    return chosen, pd.DataFrame(rows)


def run_design(design: str, config: dict, data: Dataset, params: dict[str, dict[str, dict]],
               seed: int) -> dict[str, pd.DataFrame]:
    """Train một lần trên cửa sổ của P1 rồi đóng băng; dự báo mọi phiên test của ``design``.

    Cột ``p1_batch`` dùng tham số theo quy tắc D3, cột ``p1_batch_argmin`` dùng tham số có MAE tune nhỏ nhất.
    """
    prepared = prepare(data, Design.from_config(design, config), config)
    index = pd.Index(prepared.dates[prepared.test_idx], name="timestamp")
    out = {}
    for model in MODELS:
        frame = pd.DataFrame({"y": prepared.y[prepared.test_idx]}, index=index)
        for column, key in (("p1_batch", "rule"), ("p1_batch_argmin", "argmin")):
            frame[column] = fit_predict(model, params[key][model], prepared, prepared.offline_idx,
                                        prepared.test_idx, seed)
        path = OUT_DIR / design / model / f"seed{seed}" / "predictions.csv"
        path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(path)
        out[model] = frame
    return out


COMPARE = (("p1_batch", "p1"), ("p1_batch", "p2"), ("p1_batch", "hist"), ("p1_batch", "zero"))
COLUMNS = ("p1_batch", "p1_batch_argmin", "p1", "p2", "p3", "hist", "zero")


def compare(design: str, batch: dict[str, pd.DataFrame], config: dict, data: Dataset, seed: int) -> pd.DataFrame:
    """Thước đo của P1-lô, P1, P2, P3, hai mốc; DM của P1-lô so với P1, P2, trung bình lịch sử, dự báo 0."""
    bench = benchmarks(design, config, data)
    rows = []
    for model in MODELS:
        main = read_predictions(design, model, seed)
        if main is None:
            raise FileNotFoundError(f"chưa có lượt chính {design}/{model}/seed{seed}")
        frame = main[["y", "p1", "p2", "p3"]].copy()
        if not (frame.index.equals(batch[model].index) and frame.index.equals(bench.index)):
            raise RuntimeError(f"{design}/{model}: lệch phiên test")
        if not np.allclose(frame["y"], bench["y"]):
            raise RuntimeError(f"{design}/{model}: lệch nhãn")
        frame["p1_batch"], frame["p1_batch_argmin"] = batch[model]["p1_batch"], batch[model]["p1_batch_argmin"]
        frame["hist"], frame["zero"] = bench["hist"], bench["zero"]
        y = frame["y"].to_numpy()
        row = {"design": design, "model": model, "batch_model": NAMES[model], "seed": seed, "n": len(frame)}
        for column in COLUMNS:
            m = point_metrics(y, frame[column].to_numpy())
            row.update({f"MAE_{column}": m["MAE"], f"MSE_{column}": m["MSE"], f"DA_{column}": m["DA"]})
        for a, b in COMPARE:
            stat, p = diebold_mariano(np.abs(y - frame[a].to_numpy()), np.abs(y - frame[b].to_numpy()))
            row[f"dMAE%_{a}_vs_{b}"] = 100 * (row[f"MAE_{a}"] / row[f"MAE_{b}"] - 1)
            row[f"DM_{a}_vs_{b}"], row[f"p_{a}_vs_{b}"] = stat, p
        rows.append(row)
    table = pd.DataFrame(rows)
    p_cols = [f"p_{a}_vs_{b}" for a, b in COMPARE]
    stacked = holm(pd.Series(table[p_cols].to_numpy().ravel()))   # Holm trên 4 model × 4 phép so
    table[[f"{c}_holm" for c in p_cols]] = stacked.to_numpy().reshape(len(table), len(p_cols))
    return table


def _pct(x: float, digits: int = 4) -> str:
    return f"{100 * x:.{digits}f}".replace(".", ",")


def _signed(x: float) -> str:
    return f"{x:+.2f}".replace(".", ",").replace("-", "−")


def _p(x: float) -> str:
    return ("< 0,001" if x < 0.001 else f"{x:.3f}".replace(".", ","))


def markdown(summary: pd.DataFrame, chosen: dict[str, dict[str, dict]], tuning: pd.DataFrame) -> str:
    """Bảng tổng hợp dạng Markdown."""
    lines = [
        "# Offline truyền thống đúng nghĩa (theo lô) so với P1, P2, P3",
        "",
        "> Sinh bởi `python -m final.experiment.offline_batch` (chạy từ `module-3/`). **Bổ sung sau kết quả (quy tắc L10),"
        " chỉ để đối chiếu**; không thay P1 của protocol.",
        "",
        "- **P1-lô** = model theo lô của scikit-learn, tối ưu trên toàn bộ cửa sổ train tới hội tụ, train **một lần** rồi"
        " đóng băng. Cửa sổ train giống hệt P1: A học 2003–2008, B học 2003–2023, S20xx học 2003–20xx.",
        "- **P1** (protocol) = chính model online pretrain từng mẫu rồi đóng băng. P2 = online. P3 = online + continual.",
        "- Cùng feature chuẩn hoá đóng băng, cùng nhãn y/σ20, cùng phiên test, seed 1. MAE tính bằng %.",
        "- Siêu tham số của P1-lô tune theo D3: học 2003–2006, chấm MAE 2007–2008, chọn theo quy tắc hoà 0,1% (bộ đơn"
        " giản hơn thắng). **P1-lô (min)** = kiểm độ nhạy: lấy bộ có MAE tune nhỏ nhất tuyệt đối, bỏ quy tắc hoà.",
        "- Cột Δ = MAE(P1-lô) / MAE(cột so) − 1, âm là P1-lô tốt hơn; p = Diebold–Mariano (Newey–West) trên |e|,"
        " hiệu chỉnh Holm trên 4 model × 4 phép so trong từng thiết kế. So với hai mốc ngây thơ (trung bình lịch sử, dự"
        " báo 0) không đưa vào bảng; số liệu nằm trong `summary.csv` (cột `MAE_hist`, `MAE_zero`, `p_p1_batch_vs_hist`…).",
        "",
        "## Bản theo lô và siêu tham số đã chọn",
        "",
        "| Model online | Bản theo lô | Giữ giống model online | Lưới tune | Chọn (quy tắc D3) | Chọn (MAE nhỏ nhất) |",
        "|---|---|---|---|---|---|",
    ]
    same = {"sgd": "đúng hàm mục tiêu của SGDRegressor: Huber δ = 1,35 + α/2‖w‖²", "pa": "loss ε-insensitive, ε = 1,0",
            "arf": "30 cây, xét 60% feature mỗi lần tách", "sgbr": "loss bình phương, mỗi cây xét 75% feature"}
    for model in MODELS:
        space = "; ".join(f"{k} ∈ {{{', '.join(str(v) for v in vals)}}}" for k, vals in GRIDS[model].items())
        rule = ", ".join(f"{k} = {v}" for k, v in chosen["rule"][model].items())
        lowest = ", ".join(f"{k} = {v}" for k, v in chosen["argmin"][model].items())
        lines.append(f"| M-{model.upper()} | `{NAMES[model]}` | {same[model]} | {space} | {rule} | {lowest} |")
    lines += ["", "## MAE (%) theo thiết kế, seed 1", "",
              "| Thiết kế | Model | P1-lô | P1-lô (min) | P1 | P2 | P3 |", "|---|---|---|---|---|---|---|"]
    main = summary[summary["seed"] == 1]
    for _, r in main.iterrows():
        lines.append(f"| {r['design']} | {r['model'].upper()} | **{_pct(r['MAE_p1_batch'])}** | "
                     f"{_pct(r['MAE_p1_batch_argmin'])} | {_pct(r['MAE_p1'])} | "
                     f"{_pct(r['MAE_p2'])} | {_pct(r['MAE_p3'])} |")
    lines += ["", "## P1-lô so với từng cách: Δ MAE (%) và p sau Holm", "",
              "| Thiết kế | Model | vs P1 | vs P2 |", "|---|---|---|---|"]
    for _, r in main.iterrows():
        cells = [f"{_signed(r[f'dMAE%_p1_batch_vs_{b}'])} (p {_p(r[f'p_p1_batch_vs_{b}_holm'])})"
                 for b in ("p1", "p2")]
        lines.append(f"| {r['design']} | {r['model'].upper()} | " + " | ".join(cells) + " |")
    if (summary["seed"] != 1).any():
        lines += ["", "## Thiết kế A, trung bình qua các seed (MAE %)", "",
                  "| Model | Số seed | P1-lô | P1-lô (min) | P1 | P2 | P3 |", "|---|---|---|---|---|---|---|"]
        a = summary[summary["design"] == "A"].groupby("model", sort=False)
        for model, g in a:
            lines.append(f"| {model.upper()} | {g['seed'].nunique()} | {_pct(g['MAE_p1_batch'].mean())} | "
                         f"{_pct(g['MAE_p1_batch_argmin'].mean())} | "
                         f"{_pct(g['MAE_p1'].mean())} | {_pct(g['MAE_p2'].mean())} | {_pct(g['MAE_p3'].mean())} |")
        lines.append("")
        lines.append("SGD và PA không xáo trộn nên P1, P2 không đổi theo seed; BatchHuber, LinearSVR gần như không"
                     " phụ thuộc seed; RandomForest, GradientBoosting có phụ thuộc. P3 các seed khác 1 lấy từ lượt chính"
                     " tương ứng.")
    lines += ["", "## Kết quả tune (MAE % trên 2007–2008)", "",
              "| Model | Bộ tham số | MAE | Quy tắc D3 | MAE nhỏ nhất |", "|---|---|---|---|---|"]
    for _, r in tuning.iterrows():
        params = ", ".join(f"{k} = {r[k]}" for k in GRIDS[r["model"]])
        lines.append(f"| {r['model'].upper()} | {params} | {_pct(r['MAE'])} | {'✔' if r['chosen'] else ''} | "
                     f"{'✔' if r['argmin'] else ''} |")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--designs", nargs="+", default=list(DESIGNS), choices=DESIGNS)
    parser.add_argument("--seeds", nargs="+", type=int, default=[1])
    args = parser.parse_args()

    config = load_experiment()
    data = Dataset.load(config)
    start = time.time()
    chosen, tuning = tune(config, data, seed=1)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tuning.to_csv(OUT_DIR / "tuning.csv", index=False)
    print("tune xong:", chosen, f"({time.time() - start:.0f} s)", flush=True)

    tables = []
    for seed in args.seeds:
        for design in args.designs:
            if seed != 1 and design != "A":
                continue                                    # lượt chính chỉ có nhiều seed ở thiết kế A
            batch = run_design(design, config, data, chosen, seed)
            tables.append(compare(design, batch, config, data, seed))
            print(f"{design} seed {seed} xong ({time.time() - start:.0f} s)", flush=True)
    summary = pd.concat(tables, ignore_index=True)
    previous = OUT_DIR / "summary.csv"
    if previous.exists():                                   # giữ các lượt khác đã chạy trước
        old = pd.read_csv(previous)
        keep = ~old.set_index(["design", "model", "seed"]).index.isin(
            summary.set_index(["design", "model", "seed"]).index)
        summary = pd.concat([old[keep], summary], ignore_index=True)
    order = {d: i for i, d in enumerate(DESIGNS)}
    summary = summary.sort_values(["seed", "design", "model"], key=lambda s: s.map(order) if s.name == "design"
                                  else (s.map({m: i for i, m in enumerate(MODELS)}) if s.name == "model" else s))
    summary.to_csv(previous, index=False)
    (OUT_DIR / "summary.md").write_text(markdown(summary, chosen, tuning), encoding="utf-8")
    print("ghi", OUT_DIR / "summary.md")


if __name__ == "__main__":
    main()

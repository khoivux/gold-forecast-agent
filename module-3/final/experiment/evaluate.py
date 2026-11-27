"""Tổng hợp kết quả một thiết kế thành bảng (protocol mục 4, 5). Chỉ đọc ``final/results/<thiết kế>/``.

Bảng ghi vào ``final/results/<thiết kế>/summary/``:

- ``metrics.csv``          DA, MSE, MAE, RMSE + Pesaran–Timmermann, từng model × pipeline (seed 1)
- ``pairs.csv``            3 cặp × 4 model: chênh lệch, DM / McNemar, p-value Holm trên 12 so sánh mỗi thước đo
- ``metrics_no_roll.csv``  như ``metrics.csv`` nhưng bỏ các phiên roll GC=F (D12-1)
- ``by_regime.csv``, ``by_year.csv``      theo chế độ (D8) và theo năm (tuổi mô hình của P1)
- ``event_damage.csv``     thiệt hại / phục hồi quanh các sự kiện D9
- ``drift_hits.csv``       mốc drift P3 tự tìm so với sự kiện D9
- ``forgetting.csv``       quên từng chế độ (D5, chỉ thiết kế A)
- ``seeds.csv``            MAE qua các seed (mục 5.5)
- ``retrain.csv``          offline train lại mỗi 63 phiên so với P1 / P2 / P3 (D12-2)

Chạy từ ``module-3/``::

    python -m final.experiment.evaluate --design A
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from final.experiment.config import RESULTS_DIR, load_experiment
from final.experiment.data import Dataset, Design
from final.experiment.metrics import (by_group, compare_pairs, diebold_mariano, drift_hits, event_damage,
                                      forgetting_summary, holm, pesaran_timmermann, point_metrics)
from final.experiment.run import MODELS

PIPELINES = ("p1", "p2", "p3")


def read_predictions(design: str, model: str, seed: int = 1) -> pd.DataFrame | None:
    """Dự báo từng phiên của một lượt chạy (None nếu chưa chạy)."""
    path = RESULTS_DIR / design / model / f"seed{seed}" / "predictions.csv"
    return pd.read_csv(path, index_col="timestamp", parse_dates=True) if path.exists() else None


def metrics_table(runs: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Bốn thước đo + Pesaran–Timmermann của từng model × pipeline."""
    rows = []
    for model, p in runs.items():
        y = p["y"].to_numpy()
        for pipeline in PIPELINES:
            forecast = p[pipeline].to_numpy()
            pt_stat, pt_p = pesaran_timmermann(y, forecast)
            rows.append({"model": model, "pipeline": pipeline, **point_metrics(y, forecast),
                         "PT": pt_stat, "p_PT": pt_p})
    return pd.DataFrame(rows)


def pairs_table(runs: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Ba cặp pipeline của mỗi model; Holm trên 12 so sánh, riêng cho từng thước đo."""
    table = pd.concat([compare_pairs(p).assign(model=m) for m, p in runs.items()], ignore_index=True)
    for column in ("p_MAE", "p_MSE", "p_DA"):
        table[f"{column}_holm"] = holm(table[column])
    return table[["model", "pair"] + [c for c in table.columns if c not in ("model", "pair")]]


def forgetting_table(design: str) -> pd.DataFrame:
    """Quên của từng chế độ (D5) cho mọi model × pipeline có ma trận."""
    rows = []
    for model in MODELS:
        for pipeline in PIPELINES:
            path = RESULTS_DIR / design / model / "seed1" / f"forgetting_{pipeline}.csv"
            if path.exists():
                forgetting = forgetting_summary(pd.read_csv(path).to_numpy())
                rows += [{"model": model, "pipeline": pipeline, "regime": j + 1, "forgetting_MAE": f}
                         for j, f in enumerate(forgetting)]
    return pd.DataFrame(rows)


def drift_table(design: str, runs: dict[str, pd.DataFrame], config: dict) -> pd.DataFrame:
    """D9: trúng / trễ / bỏ sót theo sự kiện, và số báo động lạc, cho P3 của từng model.

    Dùng mọi lần P3 phát hiện trong cả đoạn online (kể cả phần học không chấm của thiết kế B). Sự kiện nằm trước
    đoạn online (P3 chưa chạy) bị bỏ ra và ghi tên vào cột ``events_before_online``."""
    spec = Design.from_config(design, config)
    online_start = spec.online_end + pd.Timedelta(days=1)
    dates = Dataset.load(config).until(spec.data_end).dates
    dates = dates[dates >= online_start]
    events = config["drift_events"].get(design, config["drift_events"]["A"])
    inside = [e for e in events if online_start <= pd.Timestamp(e) <= dates[-1]]
    before = ", ".join(e for e in events if pd.Timestamp(e) < online_start)
    tables = []
    for model in runs:
        detected = pd.read_csv(RESULTS_DIR / design / model / "seed1" / "drift_events.csv", parse_dates=["timestamp"])
        hits = drift_hits(detected["timestamp"], dates, inside, config["event_hit_window"])
        tables.append(hits.assign(model=model, false_alarms=hits.attrs["false_alarms"],
                                  detected=", ".join(f"{d.date()} {k}" for d, k in
                                                     zip(detected["timestamp"], detected["kinds"])),
                                  events_before_online=before))
    return pd.concat(tables, ignore_index=True) if tables else pd.DataFrame()


def seeds_table(design: str) -> pd.DataFrame:
    """MAE của từng pipeline qua mọi seed đã chạy: trung bình và độ lệch chuẩn."""
    rows = []
    for model in MODELS:
        for folder in sorted((RESULTS_DIR / design / model).glob("seed*")):
            p = read_predictions(design, model, int(folder.name[4:]))
            rows += [{"model": model, "seed": folder.name, "pipeline": k,
                      "MAE": float(np.mean(np.abs(p["y"] - p[k])))} for k in PIPELINES]
    table = pd.DataFrame(rows)
    if table.empty:
        return table
    return table.groupby(["model", "pipeline"])["MAE"].agg(["count", "mean", "std"]).reset_index()


def retrain_table(design: str, runs: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """D12-2: MAE của offline train lại so với ba pipeline, kèm DM trên |e|."""
    rows = []
    for model, p in runs.items():
        path = RESULTS_DIR / design / model / "seed1" / "p1_retrain.csv"
        if not path.exists():
            continue
        retrain = pd.read_csv(path, index_col=0, parse_dates=True).iloc[:, 0].reindex(p.index)
        error = np.abs(p["y"] - retrain).to_numpy()
        for pipeline in PIPELINES:
            stat, p_value = diebold_mariano(error, np.abs(p["y"] - p[pipeline]).to_numpy())
            rows.append({"model": model, "vs": pipeline, "MAE_retrain": error.mean(),
                         "MAE_other": float(np.mean(np.abs(p["y"] - p[pipeline]))), "DM": stat, "p": p_value})
    return pd.DataFrame(rows)


def main() -> None:
    """Đọc mọi lượt chạy của một thiết kế và ghi các bảng tổng hợp."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--design", required=True)
    args = parser.parse_args()
    config = load_experiment()

    runs = {m: p for m in MODELS if (p := read_predictions(args.design, m)) is not None}
    if not runs:
        raise SystemExit(f"chưa có kết quả nào trong {RESULTS_DIR / args.design}")
    out = RESULTS_DIR / args.design / "summary"
    out.mkdir(exist_ok=True)

    metrics_table(runs).to_csv(out / "metrics.csv", index=False)
    pairs_table(runs).to_csv(out / "pairs.csv", index=False)
    metrics_table({m: p[~p["roll"]] for m, p in runs.items()}).to_csv(out / "metrics_no_roll.csv", index=False)
    pd.concat([by_group(p, p["regime"]).assign(model=m) for m, p in runs.items()]).to_csv(
        out / "by_regime.csv", index=False)
    pd.concat([by_group(p, p.index.year).assign(model=m) for m, p in runs.items()]).to_csv(
        out / "by_year.csv", index=False)
    events = config["drift_events"].get(args.design, config["drift_events"]["A"])
    pd.concat([event_damage(p, events).assign(model=m) for m, p in runs.items()]).to_csv(
        out / "event_damage.csv", index=False)
    drift_table(args.design, runs, config).to_csv(out / "drift_hits.csv", index=False)
    forgetting_table(args.design).to_csv(out / "forgetting.csv", index=False)
    seeds_table(args.design).to_csv(out / "seeds.csv", index=False)
    retrain_table(args.design, runs).to_csv(out / "retrain.csv", index=False)
    print(f"→ {out}")


if __name__ == "__main__":
    main()

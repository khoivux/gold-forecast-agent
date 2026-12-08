"""Chi phí vận hành của từng pipeline: thời gian cập nhật mỗi phiên mới và dung lượng phải lưu.

Bổ sung sau kết quả, chỉ để đo chi phí; không đổi pipeline nào của protocol và không đọc gì để ra quyết định mô hình.

Mặc định đo trên **thiết kế A**, cùng thiết kế với bảng kết quả chính: P1, P2, P3 pretrain 2003–2008; P2/P3 học online
từ 2009 đến phiên cuối của snapshot, bỏ các phiên đề thi D5 (cứ 10 phiên test có 1 phiên chỉ chấm, không ai học, như
``runner.run``). ``--design B`` đo như cấu hình chạy thật trong ``forecast.py`` (không có phiên đề thi; P1 học
2003–2023). Kết quả của mỗi thiết kế ghi vào ``results/cost/<thiết kế>/``. Sáu cách cập nhật được so:

=============  ======================================================================================================
P1             đóng băng: không cập nhật gì
P1-R           chính model online của P1, mỗi phiên train lại TỪ ĐẦU trên mọi nhãn đã biết, trừ phiên đề thi (như
               ``run_offline_retrain`` với ``every`` = 1: tuyến tính 5 vòng, cây 1 vòng, cùng bộ chuẩn hoá đóng băng)
OFF-R          tham khảo: bản theo lô (``offline_batch``) train lại TỪ ĐẦU trên mọi nhãn đã biết, mỗi phiên
P2             học 1 mẫu mới (1 lời gọi ``train``)
P3             như P2 + ôn k = 2 mẫu cũ + bộ phát hiện drift + KS mỗi 20 phiên; sau drift học mẫu mới m = 2 lần, N = 50 phiên
P3-k0          P3 không replay (k = 0, ``variants.py``): giữ bộ phát hiện drift và phản ứng khi drift
=============  ======================================================================================================

- **Thời gian mỗi phiên (P2, P3, P3-k0):** chạy lại vòng prequential của ``runner.run`` (cùng thứ tự: học nhãn phiên
  trước → dự báo; phiên đề thi không ai học), bấm giờ riêng lời gọi học của từng pipeline ở từng phiên. Kiểm tra dự
  báo trùng kết quả đã lưu (``results/<thiết kế>/<model>/seed1`` và ``results/variants/<thiết kế>/p3_k0``) để chắc
  đang đo đúng pipeline thật.
- **Thời gian train lại (P1-R, OFF-R):** chi phí một lần train lại tăng theo độ dài lịch sử, nên đo ở ``GROWTH_POINTS``
  mốc dọc đoạn online (mốc cuối = mọi phiên có nhãn của snapshot, tức chi phí của hôm nay), mỗi mốc lặp ``--repeats``
  lần lấy trung vị. Tổng chi phí nếu train lại mọi phiên 2009–2026 được nội suy tuyến tính theo số phiên giữa các mốc
  (không chạy thật 4.487 lần). Tham số theo lô đọc từ ``results/offline_batch/tuning.csv``.
- **Dung lượng:** kích thước file khi lưu bằng ``capymoa.core.io.save_model`` (cách ``forecast.py`` lưu trạng thái),
  trước và sau nén gzip mức 6; cùng số mẫu trong bộ nhớ replay và dữ liệu lịch sử mà pipeline train lại cần giữ.

Kết quả: ``results/cost/<thiết kế>/per_session.csv``, ``summary.csv``, ``retrain.csv``, ``storage.csv``,
``growth.csv``, ``run_info.json``. Tổng hợp và diễn giải: ``final/pipeline_cost.md``.

Chạy từ ``module-3/`` (cần ``.venv``)::

    python -m final.experiment.cost
    python -m final.experiment.cost --models sgd pa --repeats 5
"""

from __future__ import annotations

import argparse
import gc
import gzip
import io
import json
import platform
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning

from final.experiment import offline_batch as ob
from final.experiment.config import RESULTS_DIR, load_detectors, load_experiment, load_tuned
from final.experiment.continual import ContinualConfig, ContinualLearner, DetectorConfig, DriftDetectors, \
    FeatureShiftWarning
from final.experiment.data import Dataset, Design, Prepared, prepare
from final.experiment.models import Model, model_params
from final.experiment.runner import pretrain

COST_DIR = RESULTS_DIR / "cost"
DESIGNS = ("A", "B")
SEED = 1
MODELS = ("sgd", "pa", "arf", "sgbr")
GROWTH_POINTS = 6          # số mốc đo dung lượng model dọc đoạn online


# ------------------------------------------------------------------------------------------------- dung lượng

def serialized(obj) -> tuple[int, int]:
    """(byte thô, byte sau gzip mức 6) khi lưu ``obj`` bằng pickle của CapyMOA (gồm cả phần Java của MOA)."""
    from capymoa.core.io import save_model as dump

    raw = io.BytesIO()
    dump(obj, raw)
    data = raw.getvalue()
    return len(data), len(gzip.compress(data, compresslevel=6))


def replay_stats(learner: ContinualLearner) -> dict:
    """Số mẫu đang nằm trong bộ nhớ replay và số byte của phần dữ liệu (x float64, y, chỉ số phiên)."""
    samples = sum(len(seg.y) for seg in learner.memory.segments)
    nbytes = sum(sum(x.nbytes for x in seg.X) + 16 * len(seg.y) for seg in learner.memory.segments)
    return {"replay_segments": len(learner.memory.segments), "replay_samples": samples, "replay_bytes": nbytes}


def without_memory(learner: ContinualLearner) -> ContinualLearner:
    """Bản sao nông của ``learner`` với bộ nhớ replay rỗng (để tách dung lượng bộ nhớ khỏi phần còn lại)."""
    import copy

    twin = copy.copy(learner)
    twin.memory = copy.copy(learner.memory)
    twin.memory.segments = []
    return twin


# ------------------------------------------------------------------------------------------------- vòng online

def _continual(model: Model, continual: ContinualConfig, detectors: DetectorConfig, prepared: Prepared,
               ks: dict, seed: int) -> ContinualLearner:
    """P3 (hoặc biến thể) dựng giống hệt ``runner.run``."""
    learner = ContinualLearner(
        model, continual, DriftDetectors(detectors, prepared.error_scale),
        FeatureShiftWarning(prepared.X[prepared.pretrain_idx], ks["window"], ks["every"], ks["alpha"],
                            ks["min_ratio"]),
        np.random.default_rng(seed),
    )
    learner.remember_pretrain(prepared.X[prepared.pretrain_idx], prepared.y_scaled[prepared.pretrain_idx],
                              prepared.pretrain_idx)
    return learner


def online(prepared: Prepared, name: str, params: dict, continual: ContinualConfig, continual_k0: ContinualConfig,
           detectors: DetectorConfig, ks: dict) -> tuple[pd.DataFrame, dict, pd.DataFrame, dict]:
    """Vòng prequential của P2 / P3 / P3-k0, bấm giờ từng lời gọi học. Trả (theo phiên, dự báo, dung lượng theo
    thời gian, các model cuối)."""
    timing = {}
    start = time.perf_counter()
    base = pretrain(name, params, prepared, prepared.pretrain_idx, SEED)
    timing["pretrain_p2p3"] = time.perf_counter() - start
    start = time.perf_counter()
    p1 = pretrain(name, params, prepared, prepared.offline_idx, SEED)
    timing["pretrain_p1"] = time.perf_counter() - start

    p2 = base.clone()
    p3 = _continual(base.clone(), continual, detectors, prepared, ks, SEED)
    p3k0 = _continual(base.clone(), continual_k0, detectors, prepared, ks, SEED)
    X, y, ys, sigma = prepared.X, prepared.y, prepared.y_scaled, prepared.sigma
    forecasts = {"p1": {}, "p2": {}, "p3": {}, "p3_k0": {}}
    rows: list[dict] = []
    growth: list[dict] = []
    marks = set(prepared.online_idx[np.linspace(0, len(prepared.online_idx) - 1, GROWTH_POINTS).astype(int)])

    def learn(t: int) -> None:
        row = {"timestamp": prepared.dates[t]}
        gc.disable()
        try:
            s = time.perf_counter_ns()
            p2.train(X[t], ys[t])
            p2.end_session()
            row["p2_us"] = (time.perf_counter_ns() - s) / 1e3
            for key, learner in (("p3", p3), ("p3_k0", p3k0)):
                calls, ks_count = learner.n_train_calls, learner.feature_warning._count
                s = time.perf_counter_ns()
                learner.learn(X[t], ys[t], y[t], forecasts[key][t], t)
                row[f"{key}_us"] = (time.perf_counter_ns() - s) / 1e3
                row[f"{key}_calls"] = learner.n_train_calls - calls
                fw = learner.feature_warning
                row[f"{key}_ks"] = len(fw.recent) == fw.recent.maxlen and (ks_count + 1) % fw.every == 0
        finally:
            gc.enable()
        rows.append(row)

    pending = None
    predict_us = []
    for t in prepared.online_idx:
        if pending is not None:
            learn(pending)
        s = time.perf_counter_ns()
        forecasts["p2"][t] = p2.predict(X[t]) * sigma[t]
        predict_us.append((time.perf_counter_ns() - s) / 1e3)
        forecasts["p1"][t] = p1.predict(X[t]) * sigma[t]
        forecasts["p3"][t] = p3.predict(X[t]) * sigma[t]
        forecasts["p3_k0"][t] = p3k0.predict(X[t]) * sigma[t]
        pending = None if prepared.exam[t] else t          # phiên đề thi D5: chấm nhưng không ai học (runner.run)
        if t in marks:
            growth.append({"timestamp": prepared.dates[t], "sessions_learned": len(rows),
                           **{f"{k}_gz": serialized(m)[1] for k, m in (("p2", p2.clone()), ("p3", p3.model.clone()))},
                           **replay_stats(p3)})
    if pending is not None:
        learn(pending)

    frame = pd.DataFrame(rows).set_index("timestamp")
    frame["predict_us"] = predict_us[: len(frame)]
    timing["predict_median_us"] = float(np.median(predict_us))
    return frame, forecasts, pd.DataFrame(growth), {"p1": p1, "p2": p2, "p3": p3, "p3_k0": p3k0, **timing}


def check_same(prepared: Prepared, name: str, forecasts: dict) -> str:
    """Dự báo của vòng đo phải trùng kết quả đã lưu (nếu có)."""
    test = prepared.test_idx
    notes = []
    design = prepared.design.name
    for path, cols in ((RESULTS_DIR / design / name / f"seed{SEED}" / "predictions.csv", ("p1", "p2", "p3")),
                       (RESULTS_DIR / "variants" / design / "p3_k0" / name / f"seed{SEED}" / "predictions.csv",
                        ("p3_k0",))):
        if not path.exists():
            notes.append(f"không có {path.name} để đối chiếu {cols}")
            continue
        saved = pd.read_csv(path, index_col="timestamp", parse_dates=True)
        for col in cols:
            if col not in saved.columns:
                notes.append(f"{path} thiếu cột {col}")
                continue
            new = np.array([forecasts[col][t] for t in test])
            if len(saved) != len(new) or not np.allclose(saved[col].to_numpy(), new, rtol=1e-8, atol=1e-14):
                raise RuntimeError(f"{name}/{col}: dự báo của vòng đo KHÔNG trùng {path}")
    return "; ".join(notes) or "trùng kết quả đã lưu"


# ------------------------------------------------------------------------------------------------- train lại

def batch_params() -> dict[str, dict]:
    """Tham số theo lô đã chọn (quy tắc D3) trong ``results/offline_batch/tuning.csv``."""
    table = pd.read_csv(RESULTS_DIR / "offline_batch" / "tuning.csv")
    chosen = {}
    for _, row in table[table["chosen"]].iterrows():
        params = {k: v for k, v in row.drop(["model", "MAE", "chosen", "argmin"]).items() if pd.notna(v)}
        for key in ("n_estimators", "max_depth"):
            if key in params:
                params[key] = int(params[key])
        chosen[row["model"]] = params
    return chosen


def retrain(prepared: Prepared, name: str, params: dict, batch: dict, repeats: int) -> pd.DataFrame:
    """Thời gian một lần train lại từ đầu của P1-R (model online) và OFF-R (theo lô) ở các mốc dọc đoạn online.

    Ở mốc phiên t, train trên mọi phiên có nhãn s < t (đúng thông tin P1-R có khi dự báo phiên t), trừ phiên đề thi
    (không ai được học); mốc cuối thêm phiên cuối, tức mọi nhãn của snapshot.
    """
    labelled = np.union1d(prepared.offline_idx, prepared.online_idx)
    labelled = labelled[~prepared.exam[labelled]]
    online_idx = prepared.online_idx
    marks = online_idx[np.linspace(0, len(online_idx) - 1, GROWTH_POINTS).astype(int)]
    rows = []
    for i, t in enumerate(marks):
        known = labelled if i == len(marks) - 1 else labelled[labelled < t]
        online_s, batch_s = [], []
        for _ in range(repeats):
            start = time.perf_counter()
            pretrain(name, params, prepared, known, SEED)
            online_s.append(time.perf_counter() - start)
            learner = ob.build_batch(name, batch, SEED)
            start = time.perf_counter()
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", ConvergenceWarning)
                learner.fit(prepared.X[known], prepared.y_scaled[known])
            batch_s.append(time.perf_counter() - start)
        rows.append({"model": name, "timestamp": prepared.dates[t], "rows": int(known.size),
                     "p1_r_s": float(np.median(online_s)), "offr_s": float(np.median(batch_s)),
                     "history_bytes": int(prepared.X[known].nbytes + 2 * prepared.y[known].nbytes)})
    frame = pd.DataFrame(rows)
    # tổng nếu train lại ở MỌI phiên online: nội suy tuyến tính theo số phiên có nhãn trước phiên đó
    windows = np.searchsorted(labelled, online_idx)
    frame["p1_r_total_s"] = float(np.interp(windows, frame["rows"], frame["p1_r_s"]).sum())
    frame["offr_total_s"] = float(np.interp(windows, frame["rows"], frame["offr_s"]).sum())
    return frame


# ------------------------------------------------------------------------------------------------- báo cáo

def _q(series: pd.Series) -> dict:
    return {"mean": series.mean(), "median": series.median(), "p95": series.quantile(0.95),
            "p99": series.quantile(0.99), "max": series.max(), "total_s": series.sum() / 1e6}


def summarize(per_session: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Thống kê thời gian mỗi phiên (µs) của P2, P3, P3-k0 cho từng model."""
    rows = []
    for name, frame in per_session.items():
        for key in ("p2", "p3", "p3_k0"):
            rows.append({"model": name, "pipeline": key, "sessions": len(frame), **_q(frame[f"{key}_us"])})
        for key in ("p3", "p3_k0"):
            calm = frame[(frame[f"{key}_calls"] == frame[f"{key}_calls"].min()) & ~frame[f"{key}_ks"]]
            boosted = frame[frame[f"{key}_calls"] > frame[f"{key}_calls"].min()]
            ks_rows = frame[frame[f"{key}_ks"]]
            rows.append({"model": name, "pipeline": f"{key} (phiên thường)", "sessions": len(calm),
                         **_q(calm[f"{key}_us"])})
            rows.append({"model": name, "pipeline": f"{key} (phiên tăng cường sau drift)", "sessions": len(boosted),
                         **_q(boosted[f"{key}_us"])})
            rows.append({"model": name, "pipeline": f"{key} (phiên có kiểm định KS)", "sessions": len(ks_rows),
                         **_q(ks_rows[f"{key}_us"])})
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--models", nargs="+", default=list(MODELS), choices=MODELS)
    parser.add_argument("--repeats", type=int, default=3, help="số lần lặp khi đo train lại (lấy trung vị)")
    parser.add_argument("--design", default="A", choices=DESIGNS)
    args = parser.parse_args()

    config, tuned, detector_cfg = load_experiment(), load_tuned(), load_detectors()
    prepared = prepare(Dataset.load(config), Design.from_config(args.design, config), config)
    out_dir = COST_DIR / args.design
    detectors = DetectorConfig.from_dict(detector_cfg)
    continual = ContinualConfig.build(config["continual"], **tuned["continual"])
    continual_k0 = ContinualConfig.build(config["continual"], **{**tuned["continual"], "k": 0})
    ks = config["continual"]["feature_ks"]
    batch = batch_params()
    out_dir.mkdir(parents=True, exist_ok=True)

    per_session, retrain_rows, storage_rows, growth_rows, checks = {}, [], [], [], {}
    for name in args.models:
        params = model_params(config["models"][name], tuned["models"][name])
        frame, forecasts, growth, final = online(prepared, name, params, continual, continual_k0, detectors, ks)
        checks[name] = check_same(prepared, name, forecasts)
        per_session[name] = frame
        growth_rows.append(growth.assign(model=name))
        retrain_rows.append(retrain(prepared, name, params, batch[name], args.repeats).assign(
            pretrain_p1_s=final["pretrain_p1"], pretrain_p2p3_s=final["pretrain_p2p3"],
            predict_median_us=final["predict_median_us"]))
        for key in ("p1", "p2"):
            raw, gz = serialized(final[key])
            storage_rows.append({"model": name, "pipeline": key, "part": "model", "raw": raw, "gz": gz})
        for key in ("p3", "p3_k0"):
            learner = final[key]
            raw, gz = serialized(learner.model)
            storage_rows.append({"model": name, "pipeline": key, "part": "model", "raw": raw, "gz": gz})
            raw_all, gz_all = serialized(learner)
            raw_nomem, gz_nomem = serialized(without_memory(learner))
            storage_rows.append({"model": name, "pipeline": key, "part": "bộ nhớ replay",
                                 "raw": raw_all - raw_nomem, "gz": gz_all - gz_nomem, **replay_stats(learner)})
            storage_rows.append({"model": name, "pipeline": key, "part": "phát hiện drift + KS + khác",
                                 "raw": raw_nomem - raw, "gz": gz_nomem - gz})
            storage_rows.append({"model": name, "pipeline": key, "part": "tổng trạng thái", "raw": raw_all,
                                 "gz": gz_all, "drift_events": len(learner.events)})
        print(f"xong {name}: {checks[name]}", flush=True)

    sessions = pd.concat(per_session, names=["model"])
    sessions.to_csv(out_dir / "per_session.csv", float_format="%.3f")
    summary = summarize(per_session)
    summary.to_csv(out_dir / "summary.csv", index=False, float_format="%.3f")
    pd.concat(retrain_rows, ignore_index=True).to_csv(out_dir / "retrain.csv", index=False, float_format="%.4f")
    pd.DataFrame(storage_rows).to_csv(out_dir / "storage.csv", index=False)
    pd.concat(growth_rows, ignore_index=True).to_csv(out_dir / "growth.csv", index=False)
    info = {"design": args.design, "seed": SEED, "repeats": args.repeats, "first_online": str(prepared.dates[
        prepared.online_idx[0]].date()), "last_online": str(prepared.dates[prepared.online_idx[-1]].date()),
            "cpu": platform.processor(), "python": platform.python_version(), "checks": checks,
            "batch_params": batch}
    (out_dir / "run_info.json").write_text(json.dumps(info, indent=2, ensure_ascii=False, default=str),
                                           encoding="utf-8")
    print("ghi", out_dir)


if __name__ == "__main__":
    main()

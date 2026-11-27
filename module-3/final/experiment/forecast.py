"""Dự báo hằng ngày cho demo: SGD + P3 (online + continual) trên dữ liệu "sống" → file JSON cho M1.

Không thuộc protocol thí nghiệm và không dùng để ra quyết định nào cho luận văn. Đây là bước "chạy thật" của tổ
hợp dùng cho demo, SGD + P3 (đề tài là online + continual). Tổ hợp tốt nhất là SGD + P2, có ở ``forecasts.p2``
để đối chiếu (xem ``final/results/metrics_all_pipelines.md``).

Cách làm: dựng lại đúng lượt chạy **thiết kế B** (chuẩn hoá và P1 chốt trên 2003–2023; P2/P3 pretrain 2003–2008
rồi học online liên tục, không có phiên đề thi), đi hết các phiên đã có nhãn, rồi dự báo phiên cuối (vừa đóng
cửa, chưa có nhãn) cho log return của phiên kế tiếp. Không lưu model giữa các ngày: mỗi lần chạy học lại từ đầu
(SGD chỉ mất vài giây), nên bộ nhớ replay và bộ phát hiện drift luôn ở đúng trạng thái như trong thí nghiệm.
Trên snapshot, dự báo trùng hệt ``final/results/B/sgd/seed1/predictions.csv`` (``final/tests/test_forecast.py``).

Chạy từ ``module-3/``, bằng môi trường có CapyMOA + Java (``.venv``)::

    python -m final.experiment.forecast              # dữ liệu sống final/data/processed/ (sau update_daily)
    python -m final.experiment.forecast --snapshot   # snapshot của luận văn, để thử khi chưa có dữ liệu sống

Đầu ra trong ``final/data/processed/`` (không vào git):

- ``forecast_latest.json``: ghi đè mỗi lần chạy. M1 đọc file này hoặc trả nó ở ``GET /continual/drift-status``;
  có sẵn hai trường Agent của M1 đang đọc là ``champion_model`` và ``drift_detected``.
- ``forecast_log.csv``: mỗi phiên một dòng (chạy lại cùng phiên thì thay dòng cũ); cột ``actual`` tự điền khi đã
  có nhãn của phiên đó, để so dự báo thật với thực tế kể từ ngày bắt đầu chạy.

``--snapshot`` chỉ ghi ``forecast_snapshot.json``.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from final.data_pipeline.download_raw import load_config as load_data_config
from final.data_pipeline.snapshot import load_snapshot
from final.experiment.config import FINAL, load_detectors, load_experiment, load_tuned
from final.experiment.continual import ContinualConfig, DetectorConfig
from final.experiment.data import Dataset, Design, Prepared, prepare
from final.experiment.metrics import point_metrics
from final.experiment.models import model_params
from final.experiment.runner import PIPELINES, RunResult, run

DESIGN = "B"           # P2/P3 học online liên tục từ 2009, không có phiên đề thi
MODEL = "sgd"
PIPELINE = "p3"        # tổ hợp dùng cho demo
SEED = 1
RECENT = 60            # số phiên đã có nhãn gần nhất để tính MAE / DA
RECENT_EVENTS = 5      # số lần drift gần nhất ghi vào JSON
OUT_DIR = FINAL / "data" / "processed"
SCHEMA_VERSION = 1
LOG_COLUMNS = ["as_of", "generated_at", "p1", "p2", "p3", "sigma20", "gold_price", "drift_detected",
               "last_drift", "feature_warning", "actual"]
NOTES = [
    "Demo dùng SGD + P3 vì đề tài là online + continual; tổ hợp tốt nhất trên đoạn test là SGD + P2 "
    "(forecasts.p2).",
    "Lợi suất vàng theo ngày rất nhiễu: trên đoạn test không tổ hợp nào hơn rõ trung bình lịch sử "
    "(final/results/metrics_all_pipelines.md). Không dùng làm khuyến nghị giao dịch.",
    "drift_detected = P3 còn trong adapt_sessions lần học tăng cường sau lần xác nhận drift gần nhất. "
    "Các lần báo drift chủ yếu trùng những đợt biến động tăng.",
    "signals theo cách gọi của M1: D1 drift feature (KS, chỉ cảnh báo), D2 concept drift (ADWIN + Page-Hinkley "
    "trên |sai số|); D3 (tương quan) và D4 (giải thích) M3 không làm nên là n/a.",
    "Mỗi lần chạy học lại từ đầu trên dữ liệu hiện có; nguồn sửa lùi dữ liệu cũ thì dự báo của các phiên cũ có "
    "thể đổi nhẹ.",
]


@dataclass
class Forecast:
    """Một lần dự báo: lượt chạy thiết kế B trên dữ liệu đến phiên cuối, và dự báo cho phiên kế tiếp."""

    prepared: Prepared
    result: RunResult
    row: int                       # vị trí phiên cuối (chưa có nhãn) trong ``prepared.dates``
    forecasts: dict[str, float]    # p1, p2, p3 → log return dự báo của phiên kế tiếp
    boost_n: int                   # P3 học tăng cường trong ``boost_n`` lần học sau mỗi drift
    ks_every: int                  # chu kỳ kiểm định KS của cảnh báo P(x)

    @property
    def as_of(self) -> pd.Timestamp:
        """Phiên cuối có dữ liệu; dự báo là cho phiên ngay sau nó."""
        return self.prepared.dates[self.row]


def run_forecast(dataset: Dataset, config: dict, tuned: dict, detectors: dict, model: str = MODEL,
                 seed: int = SEED) -> Forecast:
    """Dựng lại lượt chạy thiết kế B trên ``dataset`` rồi dự báo phiên cuối (phiên này phải chưa có nhãn)."""
    row = len(dataset.dates) - 1
    if not np.isnan(dataset.y[row]):
        raise ValueError("phiên cuối đã có nhãn: dữ liệu phải kết thúc ở phiên chưa biết lợi suất kế tiếp")
    prepared = prepare(dataset, Design.from_config(DESIGN, config), config)
    params = model_params(config["models"][model], tuned["models"][model])
    continual = ContinualConfig.build(config["continual"], **tuned["continual"])
    ks = config["continual"]["feature_ks"]
    result = run(prepared, model, params, continual, DetectorConfig.from_dict(detectors), seed, ks)
    x, sigma = prepared.X[row], prepared.sigma[row]
    forecasts = {p: float(result.models[p].predict(x) * sigma) for p in PIPELINES}
    return Forecast(prepared, result, row, forecasts, continual.boost_n, int(ks["every"]))


def _day(stamp) -> str:
    """Ngày dạng yyyy-mm-dd."""
    return str(pd.Timestamp(stamp).date())


def drift_status(fc: Forecast) -> dict:
    """Trạng thái drift của P3 ở phiên cuối.

    - ``adapting``: P3 còn trong ``boost_n`` lần học tăng cường sau lần xác nhận drift gần nhất. Drift ở phiên s
      được xác nhận lúc học nhãn của s, nên đến phiên cuối P3 đã học ``sessions_ago`` = (phiên cuối − s) lần
      kể từ đó (tính cả lần học phiên s).
    - ``feature_warning.active``: lần kiểm định KS gần nhất (mỗi ``ks_every`` lần học) có cảnh báo P(x).
    """
    dates, events = fc.prepared.dates, fc.result.drift_events
    last_event, adapting = None, False
    if len(events):
        stamp, kinds = events["timestamp"].iloc[-1], events["kinds"].iloc[-1].split("+")
        ago = fc.row - int(dates.get_loc(stamp))
        adapting = ago < fc.boost_n
        last_event = {"date": _day(stamp), "kinds": kinds, "sessions_ago": ago}
    recent = [{"date": _day(t), "kinds": k.split("+")}
              for t, k in zip(events["timestamp"].tail(RECENT_EVENTS), events["kinds"].tail(RECENT_EVENTS))]
    warnings = fc.result.feature_warnings
    warned = bool(warnings) and fc.row - int(dates.get_loc(warnings[-1])) <= fc.ks_every
    return {
        "adapting": bool(adapting),
        "adapt_sessions": int(fc.boost_n),
        "last_event": last_event,
        "recent_events": recent,
        "events_total": int(len(events)),
        "feature_warning": {"active": bool(warned), "last_date": _day(warnings[-1]) if warnings else None},
    }


def signals(drift: dict) -> dict:
    """Bốn tín hiệu theo cách gọi của M1 (``module-1/docs/m1_m2_collaboration_spec.md``): D1 drift feature,
    D2 concept drift theo sai số, D3 drift tương quan, D4 drift giải thích. M3 không làm D3, D4."""
    last = drift["last_event"]
    relation = drift["adapting"] and last is not None and "relation" in last["kinds"]
    return {"D1": "warning" if drift["feature_warning"]["active"] else "ok",
            "D2": "drift" if relation else "ok", "D3": "n/a", "D4": "n/a"}


def recent_performance(fc: Forecast) -> dict | None:
    """MAE và DA (thang gốc) của P1, P2, P3 và trung bình lịch sử trên ``RECENT`` phiên đã có nhãn gần nhất.

    Trung bình lịch sử tính như ``tables.benchmarks``: trung bình mọi nhãn đã biết trước phiên t, từ đầu pretrain.
    """
    p = fc.prepared
    frame = fc.result.predictions.iloc[-RECENT:]
    if frame.empty:
        return None
    idx = p.test_idx[-RECENT:]
    first = int(p.pretrain_idx[0])
    total = np.concatenate([[0.0], np.cumsum(np.nan_to_num(p.y))])
    forecasts = {**{q: frame[q].to_numpy() for q in PIPELINES},
                 "hist_mean": (total[idx] - total[first]) / (idx - first)}
    scores = {name: point_metrics(frame["y"].to_numpy(), f) for name, f in forecasts.items()}
    return {"sessions": int(len(frame)), "from": _day(frame.index[0]), "to": _day(frame.index[-1]),
            "mae": {k: s["MAE"] for k, s in scores.items()}, "da": {k: s["DA"] for k, s in scores.items()}}


def _json_safe(value):
    """NaN / vô cực → None để file là JSON hợp lệ."""
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {k: _json_safe(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_json_safe(v) for v in value]
    return value


def payload(fc: Forecast, source: str, gold_price: float | None) -> dict:
    """Nội dung ``forecast_latest.json``."""
    value, p = fc.forecasts[PIPELINE], fc.prepared
    drift = drift_status(fc)
    body = {
        "schema_version": SCHEMA_VERSION,
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "as_of": _day(fc.as_of),
        "champion_model": f"{MODEL}_{PIPELINE}",
        "drift_detected": drift["adapting"],
        "signals": signals(drift),
        "forecast": {
            "target": "log return của phiên kế tiếp sau as_of: ln(P[t+1] / P[t])",
            "log_return": value,
            "direction": "up" if value > 0 else "down" if value < 0 else "flat",
            "sigma20": float(p.sigma[fc.row]),
            "gold_price": gold_price,
            "implied_price": None if gold_price is None else gold_price * math.exp(value),
        },
        "forecasts": dict(fc.forecasts),
        "drift": drift,
        "recent_performance": recent_performance(fc),
        "model": {
            "name": "SGD: SGDRegressor (loss Huber) + trung bình Polyak",
            "pipeline": "P3: online + continual (replay luôn bật, phản ứng khi drift)",
            "design": DESIGN,
            "seed": SEED,
            "pretrain": f"{_day(p.dates[p.pretrain_idx[0]])} → {_day(p.dates[p.pretrain_idx[-1]])}",
            "sessions_learned_online": int(fc.result.cost["sessions_learned"]),
        },
        "data": {"source": source, "first_session": _day(p.dates[0]), "last_session": _day(fc.as_of),
                 "sessions": int(len(p.dates))},
        "notes": NOTES,
    }
    return _json_safe(body)


def log_record(body: dict) -> dict:
    """Một dòng của ``forecast_log.csv`` lấy từ nội dung JSON."""
    last = body["drift"]["last_event"]
    return {"as_of": body["as_of"], "generated_at": body["generated_at"], **body["forecasts"],
            "sigma20": body["forecast"]["sigma20"], "gold_price": body["forecast"]["gold_price"],
            "drift_detected": body["drift_detected"], "last_drift": last["date"] if last else None,
            "feature_warning": body["drift"]["feature_warning"]["active"], "actual": np.nan}


def update_log(path: Path, record: dict, dataset: Dataset) -> pd.DataFrame:
    """Thêm hoặc thay dòng của phiên ``record["as_of"]``; điền ``actual`` (nhãn thật) cho các phiên đã có nhãn."""
    rows = []
    if path.exists():
        old = pd.read_csv(path, dtype={"as_of": str, "last_drift": str})
        rows = old[old["as_of"] != record["as_of"]].to_dict("records")
    log = pd.DataFrame([*rows, record], columns=LOG_COLUMNS)
    labels = pd.Series(dataset.y, index=[_day(d) for d in dataset.dates])
    known = log["as_of"].map(labels)
    log["actual"] = known.where(known.notna(), log["actual"])
    log = log.sort_values("as_of", ignore_index=True)
    log.to_csv(path, index=False, float_format="%.10g")
    return log


def main() -> None:
    """Đọc tham số dòng lệnh, dự báo, ghi JSON (và nhật ký khi chạy trên dữ liệu sống)."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--snapshot", action="store_true", help="chạy trên snapshot của luận văn thay cho dữ liệu sống")
    parser.add_argument("--out", type=Path, default=OUT_DIR, help="thư mục ghi kết quả (mặc định final/data/processed)")
    args = parser.parse_args()

    config = load_experiment()
    if args.snapshot:
        dataset = Dataset.load(config)
        gold, _, _ = load_snapshot(config["data"]["snapshot"])
        source = f"snapshot {config['data']['snapshot']}"
    else:
        dataset = Dataset.load_live(config)
        gold = pd.read_csv(FINAL / load_data_config()["data"]["processed_file"], parse_dates=["timestamp"],
                           index_col="timestamp")
        source = "dữ liệu sống (final/data/processed)"
    fc = run_forecast(dataset, config, load_tuned(), load_detectors())
    price = gold["gold_price"].get(fc.as_of)
    body = payload(fc, source, None if price is None or np.isnan(price) else float(price))

    args.out.mkdir(parents=True, exist_ok=True)
    target = args.out / ("forecast_snapshot.json" if args.snapshot else "forecast_latest.json")
    target.write_text(json.dumps(body, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    if not args.snapshot:
        update_log(args.out / "forecast_log.csv", log_record(body), dataset)
    last = body["drift"]["last_event"]
    seen = ""
    if last:
        seen = f" (lần gần nhất {last['date']}: {'+'.join(last['kinds'])}, {last['sessions_ago']} phiên trước)"
    print(f"[{body['generated_at']}] {body['as_of']}: P3 dự báo log return phiên kế tiếp "
          f"{body['forecast']['log_return']:+.5f} ({body['forecast']['direction']}), "
          f"P2 {body['forecasts']['p2']:+.5f}; drift: {'đang thích nghi' if body['drift_detected'] else 'không'}"
          f"{seen} → {target}", flush=True)


if __name__ == "__main__":
    main()

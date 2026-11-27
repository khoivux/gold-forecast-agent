"""Dự báo hằng ngày cho demo: SGD + P3 (online + continual) trên dữ liệu "sống" → file JSON cho M1.

Không thuộc protocol thí nghiệm và không dùng để ra quyết định nào cho luận văn. Đây là bước "chạy thật" của tổ
hợp dùng cho demo, SGD + P3 (đề tài là online + continual). Tổ hợp tốt nhất là SGD + P2, có ở ``forecasts.p2``
để đối chiếu (xem ``final/results/metrics_all_pipelines.md``).

Cách làm, theo đúng lượt chạy **thiết kế B** (chuẩn hoá và P1 chốt trên 2003–2023; P2/P3 pretrain 2003–2008 rồi
học online liên tục, không có phiên đề thi):

- **Học tăng dần (mặc định).** Sau mỗi lần chạy, toàn bộ trạng thái được lưu vào ``forecast_state.pkl.gz``: model
  P1, P2, P3, bộ nhớ replay, bộ phát hiện drift (cả phần Java của MOA), bộ sinh số ngẫu nhiên, bộ chuẩn hoá và các
  dự báo đã đưa ra. Hôm sau chương trình nạp lại trạng thái đó; với mỗi phiên mới, nó học nhãn vừa biết của phiên
  trước (nhãn phiên t là lợi suất t → t+1, chỉ biết khi phiên t+1 đóng cửa), rồi dự báo phiên mới. Ngày thường
  là đúng một phiên: nạp model → học 1 mẫu mới (P3 ôn thêm 2 mẫu cũ) → dự báo → lưu.
- **Dựng lại từ đầu** khi chưa có trạng thái, khi cấu hình hoặc phiên bản thư viện đổi, khi các phiên cũ trong dữ
  liệu đổi (nguồn sửa lịch), hoặc khi gọi ``--rebuild``: đi lại từ 2003 như thí nghiệm rồi lưu trạng thái.

Hai cách cho cùng một kết quả: học tăng dần từng ngày trên snapshot ra dự báo trùng hệt
``final/results/B/sgd/seed1/predictions.csv`` của lượt chạy liền mạch (``final/tests/test_forecast.py``).

Chạy từ ``module-3/``, bằng môi trường có CapyMOA + Java (``.venv``)::

    python -m final.experiment.forecast              # dữ liệu sống: bảng features_daily trong database module-1
    python -m final.experiment.forecast --rebuild    # bỏ trạng thái đã lưu, dựng lại từ 2003
    python -m final.experiment.forecast --snapshot   # snapshot của luận văn, để thử khi chưa có dữ liệu sống

Dữ liệu sống đọc từ SQLite của module-1 (``data.live_db`` trong ``data.yaml``, hoặc biến ``M1_DB_PATH``); chỉ
đọc, nên chạy sau khi module-1 cập nhật xong. Thí nghiệm vẫn đọc snapshot.

Đầu ra trong ``final/data/processed/`` (không vào git):

- ``forecast_state.pkl.gz``: trạng thái để hôm sau học tiếp (ghi xong mới thay file cũ).

- ``forecast_latest.json``: ghi đè mỗi lần chạy. M1 đọc file này hoặc trả nó ở ``GET /continual/drift-status``;
  có sẵn hai trường Agent của M1 đang đọc là ``champion_model`` và ``drift_detected``.
- ``forecast_log.csv``: mỗi phiên một dòng (chạy lại cùng phiên thì thay dòng cũ); cột ``actual`` tự điền khi đã
  có nhãn của phiên đó, để so dự báo thật với thực tế kể từ ngày bắt đầu chạy.

``--snapshot`` chỉ ghi ``forecast_snapshot.json``.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd

from final.data_pipeline.snapshot import load_snapshot
from final.experiment.config import FINAL, load_detectors, load_experiment, load_tuned
from final.experiment.continual import ContinualConfig, ContinualLearner, DetectorConfig
from final.experiment.data import Dataset, Design, Prepared, Scaler, prepare, read_live
from final.experiment.metrics import point_metrics
from final.experiment.models import Model, model_params
from final.experiment.runner import PIPELINES, RunResult, run

DESIGN = "B"           # P2/P3 học online liên tục từ 2009, không có phiên đề thi
MODEL = "sgd"
PIPELINE = "p3"        # tổ hợp dùng cho demo
SEED = 1
RECENT = 60            # số phiên đã có nhãn gần nhất để tính MAE / DA
RECENT_EVENTS = 5      # số lần drift gần nhất ghi vào JSON
OUT_DIR = FINAL / "data" / "processed"
STATE_FILE = OUT_DIR / "forecast_state.pkl.gz"
STATE_VERSION = 2      # 2: dữ liệu sống đọc từ database module-1, trạng thái cũ phải dựng lại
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
    "Model được lưu sau mỗi lần chạy (forecast_state.pkl.gz); lần sau nạp lại, học nhãn mới rồi dự báo "
    "(model.update cho biết lần này học tăng dần hay dựng lại từ đầu và học bao nhiêu phiên).",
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


# --------------------------------------------------------------------------- học tăng dần: lưu / nạp trạng thái

class StateMismatch(Exception):
    """Trạng thái đã lưu không khớp dữ liệu hiện tại (phiên cũ đổi, thiếu nhãn): phải dựng lại từ đầu."""


@dataclass
class LiveState:
    """Mọi thứ cần để học tiếp đúng như chưa từng dừng. Lưu bằng pickle của JPype (cách lưu model của CapyMOA)."""

    version: int
    fingerprint: str                         # cấu hình + phiên bản thư viện lúc dựng; khác thì dựng lại
    dates: pd.DatetimeIndex                  # các phiên đã đi qua; vị trí trong đây là chỉ số phiên model đã dùng
    scaler: Scaler                           # chuẩn hoá đóng băng (2003–2023) lúc dựng
    p1: Model
    p2: Model
    p3: ContinualLearner                     # model + bộ nhớ replay + bộ phát hiện drift + bộ sinh số ngẫu nhiên
    forecasts: dict[str, dict[int, float]]   # pipeline → {chỉ số phiên: dự báo thang gốc}
    learned: int                             # số phiên P2/P3 đã học online
    saved_at: str = ""


def fingerprint(config: dict, tuned: dict, detectors: dict) -> str:
    """Dấu của mọi thứ quyết định lượt chạy; đổi một trong số đó thì trạng thái cũ không dùng được."""
    parts = {"version": STATE_VERSION, "design": config["designs"][DESIGN], "seed": SEED,
             "data": {k: v for k, v in config["data"].items() if k != "snapshot"}, "exam_every": config["exam_every"],
             "continual": config["continual"], "model": config["models"][MODEL],
             "tuned": {"model": tuned["models"][MODEL], "continual": tuned["continual"]}, "detectors": detectors,
             "packages": {p: version(p) for p in ("numpy", "scikit-learn", "capymoa")}}
    return hashlib.sha256(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()[:16]


def state_from(fc: Forecast, dataset: Dataset, config: dict, mark: str) -> LiveState:
    """Trạng thái sau một lượt dựng lại từ đầu (``run_forecast``), gồm cả dự báo của phiên cuối."""
    live = fc.result.live
    forecasts = {p: dict(live["forecasts"][p]) for p in PIPELINES}
    for p in PIPELINES:
        forecasts[p][fc.row] = fc.forecasts[p]
    scaler = Scaler.fit(dataset.X_raw[fc.prepared.offline_idx], config["data"]["clip_sigma"])
    return LiveState(STATE_VERSION, mark, fc.prepared.dates, scaler, live["p1"], live["p2"], live["p3"], forecasts,
                     int(live["learned"]))


def save_state(state: LiveState, path: Path) -> None:
    """Ghi trạng thái (nén gzip); ghi vào file tạm rồi mới thay file cũ để không bao giờ còn file ghi dở."""
    from capymoa.core.io import save_model as dump

    state.saved_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with gzip.open(tmp, "wb", compresslevel=6) as file:
        dump(state, file)
    tmp.replace(path)


def load_state(path: Path) -> LiveState:
    """Đọc trạng thái đã lưu bằng ``save_state``."""
    from capymoa.core.io import load_model as load

    with gzip.open(path, "rb") as file:
        return load(file)


def _result(state: LiveState, prepared: Prepared) -> RunResult:
    """Gói trạng thái thành ``RunResult`` để ``payload`` (và ``forecast_xai``) dùng y như sau một lượt chạy đủ."""
    test = prepared.test_idx
    predictions = pd.DataFrame(
        {"y": prepared.y[test], **{p: [state.forecasts[p][t] for t in test] for p in PIPELINES},
         "exam": prepared.exam[test], "regime": prepared.regime[test], "roll": prepared.roll[test]},
        index=pd.Index(prepared.dates[test], name="timestamp"),
    )
    events = state.p3.events
    drift = pd.DataFrame({"timestamp": [prepared.dates[e.step] for e in events],
                          "kinds": ["+".join(e.kinds) for e in events],
                          "scored": [prepared.dates[e.step] >= prepared.design.test_start for e in events]})
    cost = {"sessions_learned": state.learned, "train_calls_p2": state.learned,
            "train_calls_p3": state.p3.n_train_calls}
    return RunResult(predictions, drift, [prepared.dates[s] for s in state.p3.warnings], cost,
                     models={"p1": state.p1, "p2": state.p2, "p3": state.p3.model},
                     live={"p1": state.p1, "p2": state.p2, "p3": state.p3, "forecasts": state.forecasts,
                           "learned": state.learned})


def step_forecast(state: LiveState, dataset: Dataset, config: dict) -> Forecast:
    """Học tiếp từ trạng thái đã lưu: với mỗi phiên mới t, học nhãn của phiên trước rồi dự báo t (như ``runner.run``).

    Đổi ``state`` tại chỗ. Ném ``StateMismatch`` nếu các phiên đã đi qua không còn như cũ hoặc thiếu nhãn.
    """
    row = len(dataset.dates) - 1
    if not np.isnan(dataset.y[row]):
        raise ValueError("phiên cuối đã có nhãn: dữ liệu phải kết thúc ở phiên chưa biết lợi suất kế tiếp")
    last = len(state.dates) - 1                  # phiên cuối đã dự báo lần trước, chưa học
    if row < last or not dataset.dates[: last + 1].equals(state.dates):
        raise StateMismatch("các phiên cũ trong dữ liệu đã đổi so với trạng thái đã lưu")
    prepared = prepare(dataset, Design.from_config(DESIGN, config), config)
    prepared = replace(prepared, X=state.scaler.transform(dataset.X_raw))   # giữ đúng bộ chuẩn hoá lúc dựng
    if prepared.exam.any():
        raise StateMismatch("thiết kế có phiên đề thi; học tăng dần chỉ hỗ trợ thiết kế không đề thi")
    X, y, ys, sigma = prepared.X, prepared.y, prepared.y_scaled, prepared.sigma
    pending = last
    for t in range(last + 1, row + 1):
        if np.isnan(y[pending]):
            raise StateMismatch(f"phiên {_day(prepared.dates[pending])} chưa có nhãn")
        state.p2.train(X[pending], ys[pending])
        state.p2.end_session()
        state.p3.learn(X[pending], ys[pending], y[pending], state.forecasts["p3"][pending], pending)
        state.learned += 1
        for key, model in (("p1", state.p1), ("p2", state.p2), ("p3", state.p3)):
            state.forecasts[key][t] = model.predict(X[t]) * sigma[t]
        pending = t
    state.dates = prepared.dates
    forecasts = {p: float(state.forecasts[p][row]) for p in PIPELINES}
    return Forecast(prepared, _result(state, prepared), row, forecasts, state.p3.config.boost_n,
                    state.p3.feature_warning.every)


def forecast_live(dataset: Dataset, config: dict, tuned: dict, detectors: dict, path: Path = STATE_FILE,
                  rebuild: bool = False) -> tuple[Forecast, dict]:
    """Nạp trạng thái và học tiếp; dựng lại từ đầu khi cần. Lưu trạng thái mới. Trả về (dự báo, cách cập nhật)."""
    mark = fingerprint(config, tuned, detectors)
    state, reason = None, "yêu cầu --rebuild" if rebuild else None
    if not rebuild:
        if not path.exists():
            reason = "chưa có trạng thái đã lưu"
        else:
            try:
                state = load_state(path)
                if getattr(state, "version", None) != STATE_VERSION or state.fingerprint != mark:
                    state, reason = None, "cấu hình hoặc phiên bản thư viện đã đổi"
            except Exception as error:  # noqa: BLE001 — file hỏng hay khác phiên bản: dựng lại là an toàn
                state, reason = None, f"không đọc được trạng thái ({type(error).__name__})"
    if state is not None:
        before, start = state.learned, len(state.dates)
        try:
            fc = step_forecast(state, dataset, config)
            update = {"mode": "incremental", "learned_now": state.learned - before,
                      "new_sessions": [_day(d) for d in fc.prepared.dates[start:]],
                      "state_saved_before": state.saved_at}
        except StateMismatch as error:
            state, reason = None, str(error)
    if state is None:
        fc = run_forecast(dataset, config, tuned, detectors)
        state = state_from(fc, dataset, config, mark)
        update = {"mode": "rebuild", "reason": reason, "learned_now": state.learned}
    save_state(state, path)
    update.update(state_file=path.name, state_saved_at=state.saved_at, sessions_learned_total=state.learned)
    return fc, update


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


def payload(fc: Forecast, source: str, gold_price: float | None, update: dict | None = None) -> dict:
    """Nội dung ``forecast_latest.json``. ``update``: cách cập nhật model lần này (``forecast_live``)."""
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
            "update": update or {"mode": "rebuild", "reason": "chạy một lần, không lưu trạng thái"},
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
    parser.add_argument("--rebuild", action="store_true", help="bỏ trạng thái đã lưu, học lại từ 2003")
    args = parser.parse_args()

    config = load_experiment()
    if args.snapshot:
        dataset = Dataset.load(config)
        gold, _, _ = load_snapshot(config["data"]["snapshot"])
        source = f"snapshot {config['data']['snapshot']}"
    else:
        gold = read_live()                       # một lần đọc: feature và giá cùng một bản dữ liệu
        dataset = Dataset.from_frame(gold, config, "dữ liệu sống")
        source = f"module-1 features_daily (dựng lúc {gold.attrs['built_at']})"
    if args.snapshot:                            # snapshot: chạy một lần, không đụng trạng thái của dữ liệu sống
        fc, update = run_forecast(dataset, config, load_tuned(), load_detectors()), None
    else:
        fc, update = forecast_live(dataset, config, load_tuned(), load_detectors(), args.out / STATE_FILE.name,
                                   rebuild=args.rebuild)
    price = gold["gold_price"].get(fc.as_of)
    body = payload(fc, source, None if price is None or np.isnan(price) else float(price), update)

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
    if update:
        how = (f"học tăng dần {update['learned_now']} phiên mới {update['new_sessions']}"
               if update["mode"] == "incremental" else f"dựng lại từ đầu ({update['reason']})")
        print(f"   model: {how}; đã học tổng {update['sessions_learned_total']} phiên; lưu {update['state_file']}",
              flush=True)


if __name__ == "__main__":
    # Chạy qua module đã import đúng tên, để LiveState được pickle là final.experiment.forecast.LiveState
    # (nếu là __main__.LiveState thì nơi khác — test, api — không nạp lại được trạng thái).
    from final.experiment.forecast import main as run_main

    run_main()

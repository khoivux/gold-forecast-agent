"""Lịch sử dự báo: mỗi phiên một dòng trong bảng ``forecast_history``.

Sau khi ocl-xai dự báo xong (``forecast_xai_latest.json``), data-pipeline lưu bản dự báo đó vào database để không bị
ghi đè hôm sau. ``actual_return`` được điền khi phiên kế tiếp đã có giá (lấy từ ``features_daily.target_return``).

    python -m data_agent.forecast_history                 # lưu dự báo mới nhất + điền kết quả thật
    python -m data_agent.forecast_history --import-log    # nhập thêm các dòng cũ từ forecast_log.csv (một lần)
"""
from __future__ import annotations

import argparse
import json
import logging
import math
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from data_agent import config, storage

logger = logging.getLogger(__name__)

TABLE = "forecast_history"
COLUMNS = ["as_of", "generated_at", "model_version", "direction", "expected_return", "p1", "p2", "p3", "sigma20",
           "gold_price", "implied_price", "ci_low", "ci_high", "uncertainty", "drift_detected", "last_drift",
           "contexts", "natural_language", "llm_used", "data_source", "origin"]
# Ghi đè khi lưu lại cùng một phiên, trừ khoá và ``actual_return`` (điền riêng, không có trong COLUMNS).
UPDATABLE = [c for c in COLUMNS if c != "as_of"]


def _num(value) -> float | None:
    if value is None:
        return None
    value = float(value)
    return None if math.isnan(value) else value


def record_from_payload(body: dict) -> dict:
    """Một dòng lịch sử từ nội dung ``forecast_xai_latest.json``."""
    explanation = body.get("explanation") or {}
    prediction = explanation.get("prediction") or {}
    forecast = body.get("forecast") or {}
    forecasts = body.get("forecasts") or {}
    interval = prediction.get("confidence_interval_95") or [None, None]
    last = (body.get("drift") or {}).get("last_event")
    return {
        "as_of": body["as_of"], "generated_at": body.get("generated_at"),
        "model_version": prediction.get("model_version") or body.get("champion_model"),
        "direction": prediction.get("direction"),
        "expected_return": _num(prediction.get("log_return", forecast.get("log_return"))),
        "p1": _num(forecasts.get("p1")), "p2": _num(forecasts.get("p2")), "p3": _num(forecasts.get("p3")),
        "sigma20": _num(forecast.get("sigma20")), "gold_price": _num(forecast.get("gold_price")),
        "implied_price": _num(forecast.get("implied_price")),
        "ci_low": _num(interval[0]), "ci_high": _num(interval[1]), "uncertainty": _num(explanation.get("uncertainty")),
        "drift_detected": int(bool(body.get("drift_detected"))), "last_drift": last["date"] if last else None,
        "contexts": json.dumps(explanation.get("contexts"), ensure_ascii=False) if explanation.get("contexts") else None,
        "natural_language": body.get("natural_language"), "llm_used": int(bool(body.get("llm_used"))),
        "data_source": (body.get("data") or {}).get("source"), "origin": "live",
    }


def record_from_log(row: pd.Series) -> dict:
    """Một dòng của ``forecast_log.csv`` (chỉ có số, không có concept / lời giải thích)."""
    p3 = _num(row.get("p3"))
    return {
        "as_of": str(row["as_of"]), "generated_at": row.get("generated_at"), "model_version": "sgd_p3",
        "direction": None if p3 is None else ("bullish" if p3 > 0 else "bearish"), "expected_return": p3,
        "p1": _num(row.get("p1")), "p2": _num(row.get("p2")), "p3": p3, "sigma20": _num(row.get("sigma20")),
        "gold_price": _num(row.get("gold_price")), "implied_price": None, "ci_low": None, "ci_high": None,
        "uncertainty": None, "drift_detected": int(str(row.get("drift_detected")).lower() == "true"),
        "last_drift": None if pd.isna(row.get("last_drift")) else str(row["last_drift"]), "contexts": None,
        "natural_language": None, "llm_used": 0, "data_source": "forecast_log.csv", "origin": "log_import",
    }


def save(record: dict, overwrite: bool = True) -> None:
    """Thêm dòng của phiên ``as_of``. Đã có: ghi đè (``overwrite``) hoặc giữ nguyên; không bao giờ xoá kết quả thật."""
    storage.init_db()
    values = {**record, "saved_at": datetime.now(timezone.utc).isoformat()}
    names = ", ".join(COLUMNS + ["saved_at"])
    marks = ", ".join("?" * (len(COLUMNS) + 1))
    action = ("DO UPDATE SET " + ", ".join(f"{c} = EXCLUDED.{c}" for c in UPDATABLE) + ", saved_at = EXCLUDED.saved_at"
              if overwrite else "DO NOTHING")
    with storage.get_conn() as conn:
        conn.execute(f"INSERT INTO {TABLE} ({names}) VALUES ({marks}) ON CONFLICT (as_of) {action}",
                     tuple(values.get(c) for c in COLUMNS + ["saved_at"]))


def fill_actuals() -> int:
    """Điền ``actual_return`` cho các phiên đã có giá phiên kế tiếp. Trả về số dòng được điền."""
    storage.init_db()
    if not storage.has_table(storage.FEATURE_TABLE):
        return 0
    known = (f"SELECT f.target_return FROM {storage.FEATURE_TABLE} f WHERE f.date = {TABLE}.as_of "
             "AND f.target_return IS NOT NULL")
    with storage.get_conn() as conn:
        cursor = conn.execute(f"UPDATE {TABLE} SET actual_return = ({known}) "
                              f"WHERE actual_return IS NULL AND EXISTS ({known})")
        return cursor.rowcount


def read_history(limit: int | None = None) -> pd.DataFrame:
    """Lịch sử mới nhất trước; thêm cột ``hit`` (đoán đúng hướng, NaN khi chưa có kết quả)."""
    storage.init_db()
    query = f"SELECT * FROM {TABLE} ORDER BY as_of DESC" + (f" LIMIT {int(limit)}" if limit else "")
    frame = storage.read_sql(query)
    frame["hit"] = [float("nan") if pd.isna(a) or pd.isna(e) else float((a > 0) == (e > 0))
                    for a, e in zip(frame["actual_return"], frame["expected_return"])]
    return frame


def save_latest(path: Path | None = None) -> str:
    """Lưu dự báo mới nhất của ocl-xai rồi điền kết quả thật; trả về phiên đã lưu."""
    path = Path(path or config.M3_FORECAST_JSON)
    if not path.exists():
        raise FileNotFoundError(f"chưa có {path}: chạy ocl-xai (final.experiment.forecast_xai) trước")
    body = json.loads(path.read_text(encoding="utf-8"))
    save(record_from_payload(body))
    filled = fill_actuals()
    logger.info("Lịch sử dự báo: lưu phiên %s, điền kết quả thật cho %d phiên", body["as_of"], filled)
    return body["as_of"]


def import_log(path: Path | None = None) -> int:
    """Nhập các dòng của ``forecast_log.csv``; phiên đã có trong bảng được giữ nguyên."""
    path = Path(path or config.M3_FORECAST_JSON.with_name("forecast_log.csv"))
    if not path.exists():
        raise FileNotFoundError(f"không thấy {path}")
    log = pd.read_csv(path, dtype={"as_of": str, "last_drift": str})
    for _, row in log.iterrows():
        save(record_from_log(row), overwrite=False)
    fill_actuals()
    return len(log)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--file", type=Path, help="đường dẫn forecast_xai_latest.json (mặc định: của ocl-xai)")
    parser.add_argument("--import-log", action="store_true", help="nhập thêm các dòng cũ từ forecast_log.csv")
    args = parser.parse_args()
    if args.import_log:
        print(f"Đã nhập {import_log()} dòng từ forecast_log.csv (phiên đã có được giữ nguyên)")
    print(f"Đã lưu dự báo phiên {save_latest(args.file)}")


if __name__ == "__main__":
    main()

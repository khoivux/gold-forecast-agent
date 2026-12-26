"""Dự báo hằng ngày CÓ GIẢI THÍCH: ``forecast.py`` (SGD + P3) + XAI (``final/xai``) + lời giải thích của LLM.

Không sửa ``forecast.py`` (giữ nguyên kết quả đã đối chiếu với thí nghiệm). File này dùng lại đúng lượt dự báo đó
(dữ liệu sống: học tăng dần từ trạng thái đã lưu) rồi thêm:

    "explanation":       Explanation Object (hợp đồng v1.0 với M1, ``final/xai/explanation.py``)
    "natural_language":  đoạn giải thích của Claude (hoặc template khi không có key / câu trả lời có số lạ)
    "llm_used", "llm_validation"
    "concept_weights":   W_c = Σ w_i theo concept
    (``explanation.explanation_drift`` liệt kê trọng số trái dấu lý thuyết; không đẩy vào ``signals.D4`` vì với
    mô hình hiện tại nhiều trọng số nhỏ trái dấu thường xuyên, nên tín hiệu luôn bật sẽ không có ích cho M1.)

Chạy từ ``ocl-xai/`` (cần CapyMOA + Java như ``forecast.py``)::

    python -m final.experiment.forecast_xai              # dữ liệu sống → forecast_xai_latest.json
    python -m final.experiment.forecast_xai --snapshot   # snapshot luận văn → forecast_xai_snapshot.json
    python -m final.experiment.forecast_xai --no-llm     # không gọi Claude, chỉ template

``final/experiment/api.py`` đọc file này (hoặc gọi ``compute_payload``) để trả cho web.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from final.experiment.config import FINAL, load_detectors, load_experiment, load_tuned
from final.xai.concepts import load_concepts
from final.xai.explanation import build_explanation
from final.xai.llm import explain_in_words

OUT_DIR = FINAL / "data" / "processed"
LATEST_FILE = "forecast_xai_latest.json"
SNAPSHOT_FILE = "forecast_xai_snapshot.json"


def output_path(snapshot: bool, out_dir: Path = OUT_DIR) -> Path:
    """Đường dẫn file JSON (sống hoặc snapshot)."""
    return out_dir / (SNAPSHOT_FILE if snapshot else LATEST_FILE)


def explanation_for(fc, dataset, base: dict, concepts=None, recent: int | None = None) -> dict:
    """Explanation Object cho phiên cuối của lượt dự báo ``fc`` (kết quả ``forecast.run_forecast``)."""
    from final.experiment.forecast import MODEL, PIPELINE, RECENT

    p3 = fc.result.models[PIPELINE]
    weights, intercept = p3.prediction_weights()
    frame = fc.result.predictions.tail(recent or RECENT)
    errors = (frame[PIPELINE] - frame["y"]).to_numpy(float)
    return build_explanation(
        weights=weights, intercept=intercept,
        x_scaled=fc.prepared.X[fc.row], x_raw=dataset.X_raw[fc.row],
        feature_names=list(fc.prepared.feature_names), sigma=float(fc.prepared.sigma[fc.row]),
        recent_errors=errors, as_of=base["as_of"], model_version=f"{MODEL}_{PIPELINE}",
        gold_price=base["forecast"]["gold_price"],
        drift_status={"drift_detected": base["drift_detected"], "signals": base["signals"]},
        concepts=concepts, generated_at=base["generated_at"],
    )


def combine(base: dict, explanation: dict, words: dict) -> dict:
    """Gộp nội dung ``forecast_latest.json`` với phần giải thích."""
    return {
        **base,
        "explanation": explanation,
        "natural_language": words["natural_language"],
        "llm_used": words["llm_used"],
        "llm_validation": words["validation"],
        "concept_weights": explanation["concept_weights"],
    }


def cache_is_current(body: dict | None) -> bool:
    """Bản dự báo đã ghi đã dựa trên phiên cuối của ``features_daily`` (so ngày, như trạng thái học tăng dần).

    True => chưa có phiên mới để học, tính lại chỉ tốn thời gian (và phí LLM) mà ra kết quả cũ.
    """
    if not body:
        return False
    from final.experiment.data import read_live

    try:
        return body.get("as_of") == str(read_live().index[-1].date())
    except Exception:  # noqa: BLE001 - không đọc được database: để lần tính lại báo lỗi rõ ràng
        return False


def compute_payload(snapshot: bool = False, use_llm: bool = True, rebuild: bool = False) -> tuple[dict, object]:
    """Chạy dự báo + XAI + LLM; trả (nội dung JSON, dataset). Cần CapyMOA (bộ phát hiện drift của P3).

    Dữ liệu sống: học tăng dần từ trạng thái đã lưu (``forecast.forecast_live``, dùng chung file trạng thái với
    ``forecast.py``), nên mỗi lần chạy chỉ học các phiên mới: đúng vòng đời online + continual. Snapshot: chạy một
    lượt đầy đủ, không đụng trạng thái.
    """
    from final.snapshot import load_snapshot
    from final.experiment.data import Dataset, read_live
    from final.experiment.forecast import _json_safe, forecast_live, payload, run_forecast

    config = load_experiment()
    if snapshot:
        dataset = Dataset.load(config)
        gold, _, _ = load_snapshot(config["data"]["snapshot"])
        source = f"snapshot {config['data']['snapshot']}"
    else:
        gold = read_live()
        dataset = Dataset.from_frame(gold, config, "dữ liệu sống")
        source = f"data-pipeline features_daily (dựng lúc {gold.attrs['built_at']})"
    if snapshot:
        fc, update = run_forecast(dataset, config, load_tuned(), load_detectors()), None
    else:
        fc, update = forecast_live(dataset, config, load_tuned(), load_detectors(), rebuild=rebuild)
    price = gold["gold_price"].get(fc.as_of)
    gold_price = None if price is None or (isinstance(price, float) and math.isnan(price)) else float(price)
    base = payload(fc, source, gold_price, update)
    explanation = explanation_for(fc, dataset, base, concepts=load_concepts())
    words = explain_in_words(explanation, use_llm=use_llm)
    return _json_safe(combine(base, explanation, words)), dataset


def write_payload(body: dict, target: Path) -> Path:
    """Ghi JSON (NaN đã thành null)."""
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(body, indent=2, ensure_ascii=False, allow_nan=False, default=float),
                      encoding="utf-8")
    return target


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--snapshot", action="store_true", help="chạy trên snapshot của luận văn")
    parser.add_argument("--no-llm", action="store_true", help="không gọi Claude, chỉ dùng template")
    parser.add_argument("--rebuild", action="store_true", help="bỏ trạng thái đã lưu, học lại từ 2003")
    parser.add_argument("--force", action="store_true", help="tính lại dù chưa có phiên mới")
    parser.add_argument("--out", type=Path, default=OUT_DIR)
    args = parser.parse_args()

    if not (args.snapshot or args.rebuild or args.force):
        cache = output_path(False, args.out)
        if cache.exists() and cache_is_current(json.loads(cache.read_text(encoding="utf-8"))):
            print(f"Chưa có phiên mới sau {cache.name}, giữ nguyên (dùng --force để tính lại)", flush=True)
            return
    body, dataset = compute_payload(snapshot=args.snapshot, use_llm=not args.no_llm, rebuild=args.rebuild)
    target = write_payload(body, output_path(args.snapshot, args.out))
    if not args.snapshot:
        from final.experiment.forecast import log_record, update_log
        update_log(args.out / "forecast_log.csv", log_record(body), dataset)

    top = body["explanation"]["contexts"][0] if body["explanation"]["contexts"] else None
    top_text = f"{top['name']} ({top['share_pct']:.0f}%)" if top else "-"
    print(f"[{body['generated_at']}] {body['as_of']}: log return {body['forecast']['log_return']:+.5f} "
          f"({body['forecast']['direction']}), concept chính: {top_text}, "
          f"LLM: {'có' if body['llm_used'] else 'template'} -> {target}", flush=True)


if __name__ == "__main__":
    # gọi qua module đã import đúng tên để trạng thái pickle là final.experiment.forecast.LiveState (xem forecast.py)
    from final.experiment.forecast_xai import main as run_main

    run_main()

"""Dự báo hằng ngày CÓ XAI: gọi lại logic của forecast.py, thêm Explanation Object vào JSON output.

Không sửa forecast.py (giữ nguyên kết quả thí nghiệm). File này là **thin wrapper** cho demo:

    forecast_latest.json         ← forecast.py viết (không có XAI)
    forecast_xai_latest.json     ← file này viết (forecast + XAI, dùng cho demo M1)

Chạy từ module-3/::

    python -m final.experiment.forecast_xai              # dữ liệu sống
    python -m final.experiment.forecast_xai --snapshot   # snapshot luận văn

Schema ``forecast_xai_latest.json`` = toàn bộ trường của ``forecast_latest.json`` +
    "explanation": { ... }     # Explanation Object (mục 2.5.4.5 báo cáo)
    "concept_weights": { ... } # W_c = Σ w_i theo concept (theo dõi drift trọng số)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from final.experiment.config import FINAL, load_detectors, load_experiment, load_tuned
from final.experiment.continual import ContinualConfig, DetectorConfig
from final.experiment.data import Dataset, Design, prepare
from final.experiment.xai_llm import (
    build_full_explanation,
    concept_weight_summary,
    _load_concepts as load_concepts,
)
from final.experiment.forecast import (
    DESIGN,
    MODEL,
    PIPELINE,
    SEED,
    Forecast,
    _json_safe,
    payload,
    run_forecast,
    update_log,
    log_record,
)
from final.experiment.models import model_params
from final.data_pipeline.download_raw import load_config as load_data_config
from final.data_pipeline.snapshot import load_snapshot

OUT_DIR = FINAL / "data" / "processed"


def explanation_for(fc: Forecast, dataset: Dataset, concepts: dict) -> dict:
    """Build Explanation Object cho phiên cuối của lượt chạy forecast.

    Args:
        fc: kết quả của run_forecast().
        dataset: Dataset (cần X_raw - feature thô trước z-score).
        concepts: dict từ load_concepts().

    Returns:
        Explanation Object dict (JSON-serialisable).
    """
    p3 = fc.result.models["p3"]
    row = fc.row

    # Trọng số Polyak-averaged (w, b)
    w, b = p3.prediction_weights()
    x_scaled = fc.prepared.X[row]      # feature đã z-score (Prepared.X)
    x_raw    = dataset.X_raw[row]      # feature thô (Dataset.X_raw)
    fname    = list(fc.prepared.feature_names)
    pred_scaled = p3.predict(x_scaled)
    sigma20  = float(fc.prepared.sigma[row])

    return build_full_explanation(
        w=w, b=b,
        x_scaled=x_scaled, x_raw=x_raw,
        feature_names=fname,
        prediction_scaled=pred_scaled,
        sigma20=sigma20,
        concepts=concepts,
        call_llm=True,
    )


def concept_weights_for(fc: Forecast, concepts: dict) -> dict:
    """Tổng trọng số theo concept W_c = Σ w_i (không × x_i) của P3 tại phiên cuối."""
    p3 = fc.result.models["p3"]
    w, _ = p3.prediction_weights()
    fname = list(fc.prepared.feature_names)
    return concept_weight_summary(w, fname, concepts)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--snapshot", action="store_true",
                        help="chạy trên snapshot của luận văn")
    parser.add_argument("--out", type=Path, default=OUT_DIR)
    args = parser.parse_args()

    config     = load_experiment()
    tuned      = load_tuned()
    detectors  = load_detectors()
    concepts   = load_concepts()

    if args.snapshot:
        dataset = Dataset.load(config)
        gold, _, _ = load_snapshot(config["data"]["snapshot"])
        source = f"snapshot {config['data']['snapshot']}"
    else:
        dataset = Dataset.load_live(config)
        gold = pd.read_csv(
            FINAL / load_data_config()["data"]["processed_file"],
            parse_dates=["timestamp"], index_col="timestamp",
        )
        source = "dữ liệu sống (final/data/processed)"

    # Chạy dự báo (giống forecast.py)
    fc = run_forecast(dataset, config, tuned, detectors)
    price = gold["gold_price"].get(fc.as_of)
    gold_price = None if price is None or (isinstance(price, float) and np.isnan(price)) else float(price)

    # JSON cơ bản từ forecast.py
    base = payload(fc, source, gold_price)

    # Thêm explanation + concept weights
    explanation  = explanation_for(fc, dataset, concepts)
    cw           = concept_weights_for(fc, concepts)

    # Explanation drift summary: flag concept nào trái chiều lý thuyết
    drift_flags: list[dict] = []
    for c in explanation.get("contexts", []):
        if c["expected_sign"] != 0 and not c["agrees_with_theory"]:
            drift_flags.append({
                "concept": c["name"],
                "expected_sign": c["expected_sign"],
                "actual_direction": "positive" if c["signed_sum"] > 0 else "negative",
                "note": "Quan hệ học được trái chiều lý thuyết kinh tế",
            })

    full = {
        **base,
        "explanation": explanation,
        "natural_language": explanation.get("natural_language", ""),
        "llm_used": explanation.get("llm_used", False),
        "concept_weights": cw,
        "explanation_drift_flags": drift_flags,
    }

    args.out.mkdir(parents=True, exist_ok=True)
    fname = "forecast_xai_snapshot.json" if args.snapshot else "forecast_xai_latest.json"
    target = args.out / fname
    target.write_text(
        json.dumps(_json_safe(full), indent=2, ensure_ascii=False, allow_nan=False),
        encoding="utf-8",
    )

    # Cập nhật log (chỉ khi chạy dữ liệu sống)
    if not args.snapshot:
        update_log(args.out / "forecast_log.csv", log_record(base), dataset)

    fc_val = base["forecast"]["log_return"]
    top_c  = explanation["concepts"][0]["name"] if explanation["concepts"] else "-"
    print(
        f"[{base['generated_at']}] {base['as_of']}: "
        f"log return {fc_val:+.5f} ({base['forecast']['direction']}), "
        f"concept chính: {top_c} ({explanation['concepts'][0]['share_pct']:.0f}%)"
        f" -> {target}",
        flush=True,
    )


if __name__ == "__main__":
    main()






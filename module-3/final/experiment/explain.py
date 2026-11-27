"""Build Explanation Object từ LinearModel (M-SGD / M-PA) sau mỗi phiên dự báo.

Explanation Object là cầu nối giữa module-3 (dự báo + XAI) và module-1 (AI Agent trả lời người dùng).
Luồng:

    LinearModel.prediction_weights()          # (w, b) trọng số Polyak-averaged tại phiên t
        ↓
    attribution: φ_i = w_i · x_i             # Shapley chính xác cho model tuyến tính + z-score
        ↓
    concept_scores: Σ φ_i theo concept         # tổng có dấu → lấy |·| → tỷ phần
        ↓
    evidence: concepts.yaml → evidence_templates
        ↓
    Explanation Object (dict, JSON-serialisable)

``build_explanation`` là hàm chính; phần còn lại là helper.

Chạy demo từ module-3/::

    python -m final.experiment.explain --snapshot
    python -m final.experiment.explain                     # dữ liệu sống
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from final.experiment.config import FINAL

CONCEPTS_FILE = FINAL / "config" / "concepts.yaml"

# Ngưỡng phân loại sức mạnh concept (tỉ phần đóng góp):
# strong: concept chiếm ≥ 20% tổng attribution
# moderate: 10%–20%
# weak: <10%
STRONG_THRESHOLD = 0.20
MODERATE_THRESHOLD = 0.10


# ─────────────────────────────────────────── load ──

def load_concepts() -> dict[str, dict]:
    """Đọc final/config/concepts.yaml, trả về dict {concept_name: body}."""
    return yaml.safe_load(CONCEPTS_FILE.read_text(encoding="utf-8"))["concepts"]


# ─────────────────────────────────────────── attribution ──

def compute_attribution(
    w: np.ndarray,
    x: np.ndarray,
    feature_names: list[str],
) -> dict[str, float]:
    """Attribution chính xác: φ_i = w_i · x_i (mô hình tuyến tính + z-score đóng băng → E[x_i] = 0).

    Args:
        w: vector trọng số Polyak-averaged (không gồm hệ số chặn).
        x: vector feature đã chuẩn hoá z-score của phiên cần giải thích.
        feature_names: danh sách tên feature theo thứ tự cột của x.

    Returns:
        dict {feature_name: attribution_value}
    """
    phi = w * x
    return {name: float(val) for name, val in zip(feature_names, phi)}


# ─────────────────────────────────────────── concept scoring ──

def concept_scores(
    attribution: dict[str, float],
    concepts: dict[str, dict],
) -> dict[str, float]:
    """Điểm đóng góp của từng concept: |tổng có dấu φ_i của các feature thuộc concept|.

    Dùng tổng có dấu trước khi lấy |·| để giữ hiệu ứng triệt tiêu bên trong concept
    (lấy |φ_i| từng feature rồi cộng sẽ làm phình concept nhiều feature — đã kiểm chứng
    ở vòng 18b của experiments/).
    """
    scores: dict[str, float] = {}
    for name, body in concepts.items():
        signed_sum = sum(attribution.get(f, 0.0) for f in body["features"])
        scores[name] = abs(signed_sum)
    return scores


def concept_shares(scores: dict[str, float]) -> dict[str, float]:
    """Tỉ phần đóng góp của từng concept (tổng = 1). Trả về 0 nếu tổng = 0."""
    total = sum(scores.values())
    if total < 1e-12:
        return {k: 0.0 for k in scores}
    return {k: v / total for k, v in scores.items()}


def strength(share: float) -> str:
    """'strong' | 'moderate' | 'weak' theo tỉ phần đóng góp."""
    if share >= STRONG_THRESHOLD:
        return "strong"
    if share >= MODERATE_THRESHOLD:
        return "moderate"
    return "weak"


# ─────────────────────────────────────────── evidence ──

def build_evidence(
    feature_name: str,
    raw_value: float,
    attribution: float,
    templates: dict,
) -> str | None:
    """Tạo câu evidence cho một feature từ evidence_templates trong concepts.yaml.

    Trả về None nếu không tìm thấy template phù hợp.
    """
    t = templates.get(feature_name)
    if t is None:
        return None
    unit = t.get("unit", "raw_value")
    positive = attribution >= 0
    template_key = "positive" if positive else "negative"
    template = t.get(template_key, "")
    try:
        if unit == "percent":
            return template.format(value=raw_value)
        elif unit == "ratio":
            return template.format(value=raw_value)
        else:  # raw_value
            return template.format(value=raw_value)
    except (KeyError, ValueError):
        return f"{feature_name} = {raw_value:.4f}"


# ─────────────────────────────────────────── main builder ──

def build_explanation(
    *,
    w: np.ndarray,
    b: float,
    x_scaled: np.ndarray,
    x_raw: np.ndarray,
    feature_names: list[str],
    prediction_scaled: float,
    sigma20: float,
    concepts: dict[str, dict] | None = None,
    top_concepts: int = 4,
) -> dict[str, Any]:
    """Build Explanation Object đầy đủ cho một phiên dự báo.

    Args:
        w: trọng số Polyak-averaged (shape: n_features).
        b: hệ số chặn.
        x_scaled: feature đã chuẩn hoá z-score (shape: n_features).
        x_raw: feature thô TRƯỚC chuẩn hoá (cùng shape, dùng cho evidence template).
        feature_names: danh sách tên feature.
        prediction_scaled: ŷ_scaled = w·x + b (nhãn chia σ20).
        sigma20: σ20 của phiên — dự báo gốc = prediction_scaled × sigma20.
        concepts: dict từ concepts.yaml; None thì tự load.
        top_concepts: số concept hiển thị nhiều nhất trong object.

    Returns:
        dict JSON-serialisable theo schema Explanation Object (mục 2.5.4.5 của báo cáo).
    """
    if concepts is None:
        concepts = load_concepts()

    # Bước 2: attribution φ_i = w_i · x_i
    phi = compute_attribution(w, x_scaled, feature_names)

    # Bước 3: concept scores và shares
    scores = concept_scores(phi, concepts)
    shares = concept_shares(scores)

    # Sắp xếp concept theo đóng góp giảm dần
    ordered = sorted(shares.items(), key=lambda kv: kv[1], reverse=True)

    # Build từng concept object
    concept_objects: list[dict] = []
    for cname, share in ordered[:top_concepts]:
        body = concepts[cname]
        feat_list = body["features"]
        tmpl = body.get("evidence_templates", {})

        # Attribution và evidence cho từng feature trong concept
        feature_items = []
        for fname in feat_list:
            fi = feature_names.index(fname) if fname in feature_names else -1
            if fi < 0:
                continue
            phi_val = phi.get(fname, 0.0)
            raw_val = float(x_raw[fi])
            ev = build_evidence(fname, raw_val, phi_val, tmpl)
            feature_items.append({
                "name": fname,
                "raw_value": raw_val,
                "scaled_value": float(x_scaled[fi]),
                "attribution": phi_val,
                "evidence": ev,
            })

        # Chiều tổng có dấu của concept
        signed_sum = sum(phi.get(f, 0.0) for f in feat_list)

        # expected_sign: lấy từ feature có expected_sign != 0 (nếu nhất quán)
        exp_signs = {
            tmpl[f].get("expected_sign", 0)
            for f in feat_list if f in tmpl
        }
        exp_signs.discard(0)
        exp_sign = exp_signs.pop() if len(exp_signs) == 1 else 0

        concept_objects.append({
            "name": cname,
            "description": body.get("description", ""),
            "score": scores[cname],
            "share_pct": round(share * 100, 1),
            "strength": strength(share),
            "signed_sum": signed_sum,
            "expected_sign": exp_sign,
            "agrees_with_theory": bool(exp_sign != 0 and
                                       ((exp_sign > 0 and signed_sum > 0) or
                                        (exp_sign < 0 and signed_sum < 0))),
            "features": feature_items,
        })

    # Tổng baseline term (hệ số chặn)
    log_return = float(prediction_scaled * sigma20)

    return {
        "prediction": {
            "log_return": log_return,
            "direction": "up" if log_return > 0 else "down" if log_return < 0 else "flat",
            "sigma20": float(sigma20),
            "baseline_term": float(b * sigma20),
        },
        "concepts": concept_objects,
        "all_concept_shares": {k: round(v * 100, 1) for k, v in shares.items()},
        "top_attributions": sorted(
            [{"feature": k, "attribution": v} for k, v in phi.items()],
            key=lambda x: abs(x["attribution"]), reverse=True
        )[:8],
        "note": (
            "Attribution φ_i = w_i·x_i là giá trị Shapley chính xác (mô hình tuyến tính + z-score). "
            "Giải thích cách mô hình dùng tín hiệu, không phải lời khuyên đầu tư."
        ),
    }


# ─────────────────────────────────────────── concept weight drift ──

def concept_weight_summary(
    w: np.ndarray,
    feature_names: list[str],
    concepts: dict[str, dict] | None = None,
) -> dict[str, float]:
    """Tổng trọng số theo concept W_c = Σ w_i (không × x_i).

    Dùng để theo dõi đường đi trọng số (hình 3 chương kết quả) và
    so sánh với expected_sign: W_c trái dấu với expected_sign là bằng
    chứng quan hệ đã đổi chiều.

    Returns:
        dict {concept_name: W_c (float)}
    """
    if concepts is None:
        concepts = load_concepts()
    result: dict[str, float] = {}
    for cname, body in concepts.items():
        fi_list = [feature_names.index(f) for f in body["features"] if f in feature_names]
        result[cname] = float(np.sum(w[fi_list])) if fi_list else 0.0
    return result


# ─────────────────────────────────────────── CLI demo ──

def _demo(snapshot: bool) -> None:
    """Chạy dự báo + giải thích rồi in ra màn hình."""
    from final.experiment.config import load_detectors, load_experiment, load_tuned
    from final.experiment.continual import ContinualConfig, DetectorConfig
    from final.experiment.data import Dataset, Design
    from final.experiment.models import model_params
    from final.experiment.runner import PIPELINES, run
    from final.experiment.data import prepare

    config = load_experiment()
    dataset = Dataset.load(config) if snapshot else Dataset.load_live(config)

    DESIGN, MODEL, SEED = "B", "sgd", 1
    design = Design.from_config(DESIGN, config)
    prepared = prepare(dataset, design, config)
    params = model_params(config["models"][MODEL], load_tuned()["models"][MODEL])
    continual = ContinualConfig.build(config["continual"], **load_tuned()["continual"])
    ks = config["continual"]["feature_ks"]
    result = run(prepared, MODEL, params, continual, DetectorConfig.from_dict(load_detectors()), SEED, ks)

    # Lấy model P3 và phiên cuối
    p3 = result.models["p3"]
    row = len(prepared.dates) - 1

    # Lấy trọng số Polyak-averaged
    w, b = p3.prediction_weights()
    x_scaled = prepared.X[row]
    x_raw = dataset.X_raw[row]  # feature thô trước z-score
    fname = list(prepared.feature_names)
    prediction_scaled = p3.predict(x_scaled)

    concepts = load_concepts()
    obj = build_explanation(
        w=w, b=b, x_scaled=x_scaled, x_raw=x_raw,
        feature_names=fname, prediction_scaled=prediction_scaled,
        sigma20=float(prepared.sigma[row]), concepts=concepts,
    )

    # In tóm tắt — dùng sys.stdout.buffer.write để tránh lỗi encoding trên Windows
    import sys as _sys
    def _p(text: str) -> None:
        _sys.stdout.buffer.write((text + "\n").encode("utf-8"))
        _sys.stdout.buffer.flush()

    fc_val = obj["prediction"]["log_return"]
    _p("\n=== Explanation Object Demo ===")
    _p(f"Du bao log return: {fc_val:+.5f} ({obj['prediction']['direction']})")
    _p(f"Sigma20: {obj['prediction']['sigma20']:.4f}")
    _p(f"\nTop {len(obj['concepts'])} concepts (theo ti phan dong gop):")
    for c in obj["concepts"]:
        theory_ok = c.get("agrees_with_theory", False)
        exp = c["expected_sign"]
        theory_str = "OK" if theory_ok else ("FLIP" if exp != 0 else "?")
        _p(f"  {c['share_pct']:5.1f}%  {c['strength']:8s}  {c['name']}"
           f"  [expected: {'+' if exp > 0 else '-' if exp < 0 else '?'}]  {theory_str}")
        for fi in c["features"]:
            phi_val = fi.get("attribution", 0.0)
            _p(f"           phi={phi_val:+.5f}  raw={fi.get('raw_value',0):.4f}  {fi['name']}")
    _p(f"\nNote: {obj['note'][:80]}...")

    # Ghi JSON ra file thay vì stdout
    out_path = Path(__file__).parent.parent.parent / "explain_demo_out.json"
    out_path.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")
    _p(f"\nJSON da ghi ra: {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--snapshot", action="store_true")
    args = parser.parse_args()
    _demo(snapshot=args.snapshot)


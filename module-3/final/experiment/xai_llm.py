"""XAI pipeline đầy đủ cho module-3: LinearExplainer (SHAP) + Context Engine + Claude LLM.

Thay thế explain.py (dùng công thức đóng φ_i = w_i·x_i) bằng pipeline chuẩn:
  LinearModel.prediction_weights() → w, b
  shap.LinearExplainer             → SHAP values chính xác
  ContextEngine (từ M2)            → concept scores + evidence
  Claude API                       → natural language explanation

Chạy từ module-3/::

    python -m final.experiment.xai_llm --snapshot
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import shap
import yaml

logger = logging.getLogger(__name__)

CONCEPTS_FILE = Path(__file__).resolve().parent.parent / "config" / "concepts.yaml"

# ── Ngưỡng strength ──────────────────────────────────────────────────────────
STRONG    = 0.20
MODERATE  = 0.10

# ── Claude API ───────────────────────────────────────────────────────────────
CLAUDE_URL   = "https://api.anthropic.com/v1/messages"
CLAUDE_MODEL = os.getenv("LLM_MODEL", "claude-haiku-5-5")

SYSTEM_PROMPT = """\
Ban la chuyen gia phan tich thi truong vang.
Dua HOAN TOAN vao Explanation Object JSON duoi day, viet mot doan giai thich ngan gon (toi da 150 tu) cho nguoi dung.

Quy tac NGHIEM NGAT:
1. KHONG tu them so lieu hoac nguyen nhan khong co trong JSON.
2. KHONG dua loi khuyen dau tu.
3. Phai de cap uncertainty / do tin cay.
4. Phai co disclaimer cuoi.
5. Viet bang tieng Viet, dung gach dau dong.
6. Thu tu: Du bao → Yeu to chinh → Do tin cay → Disclaimer.
"""

USER_TEMPLATE = """\
Explanation Object:
{obj}

Hay dien giai ket qua du bao tren cho nguoi dung."""


# ── Load concepts ─────────────────────────────────────────────────────────────

def _load_concepts(owner_filter: str | None = None) -> dict[str, dict]:
    """Đọc concepts.yaml của module-3 (final/config/concepts.yaml).
    owner_filter: giữ tham số cho tương thích nhưng không dùng vì
    file này không có field owner — tất cả concepts đều là của M3.
    """
    raw = yaml.safe_load(CONCEPTS_FILE.read_text(encoding="utf-8"))
    return dict(raw.get("concepts", {}))


# ── SHAP LinearExplainer ───────────────────────────────────────────────────────

def compute_shap_linear(
    w: np.ndarray,
    b: float,
    x_scaled: np.ndarray,
    feature_names: list[str],
    n_background: int = 100,
) -> dict[str, float]:
    """Tính SHAP values bằng shap.LinearExplainer cho LinearModel.

    shap.LinearExplainer với background = zero vector cho kết quả
    tương đương công thức đóng φ_i = w_i·x_i (vì E[x_i]=0 sau z-score),
    nhưng dùng API chuẩn của thư viện SHAP.

    Args:
        w: trọng số Polyak-averaged (n_features,).
        b: hệ số chặn.
        x_scaled: feature đã chuẩn hóa z-score (n_features,).
        feature_names: danh sách tên feature.
        n_background: số sample nền (zero vectors — phù hợp vì E[x]=0).

    Returns:
        dict {feature_name: shap_value}
    """
    from sklearn.linear_model import Ridge

    n = len(w)
    # Dựng sklearn model giả: fit với 1 sample để Ridge có coef_
    proxy = Ridge(alpha=0.0, fit_intercept=True)
    proxy.coef_     = w.copy()
    proxy.intercept_ = np.array([b])
    # Ridge cần X đã fit — dùng dummy fit với 2 mẫu
    dummy_X = np.zeros((2, n))
    dummy_y = np.array([b, b])
    proxy.fit(dummy_X, dummy_y)
    # Gán lại trọng số đúng (Ridge.fit ghi đè)
    proxy.coef_      = w.copy()
    proxy.intercept_ = np.array([b])

    # Background: mean = zero (phù hợp với z-score đóng băng)
    background = np.zeros((n_background, n))
    masker   = shap.maskers.Independent(background)
    explainer  = shap.LinearExplainer(proxy, masker)
    sv = explainer.shap_values(x_scaled.reshape(1, -1))[0]
    return {name: float(v) for name, v in zip(feature_names, sv)}


# ── Context Engine ────────────────────────────────────────────────────────────

def _strength(share: float) -> str:
    if share >= STRONG:   return "strong"
    if share >= MODERATE: return "moderate"
    return "weak"


def compute_contexts(
    shap_values: dict[str, float],
    feature_values_raw: dict[str, float],
    concepts: dict[str, dict],
    top_n: int = 5,
) -> list[dict]:
    """Gom SHAP values theo concept (tổng có dấu → |·| → tỉ phần)."""
    # Tính score từng concept
    raw: dict[str, float] = {}
    for cname, body in concepts.items():
        signed = sum(shap_values.get(f, 0.0) for f in body.get("features", []))
        raw[cname] = abs(signed)

    total = sum(raw.values()) or 1e-12
    shares = {k: v / total for k, v in raw.items()}

    # Build evidence từ template
    result = []
    for cname, body in concepts.items():
        share = shares.get(cname, 0.0)
        tmpl  = body.get("evidence_templates", {})
        feats = []
        for fname in body.get("features", []):
            if fname not in shap_values:
                continue
            phi  = shap_values[fname]
            rval = feature_values_raw.get(fname, 0.0)
            # Build evidence string
            t = tmpl.get(fname, {})
            key = "positive" if phi >= 0 else "negative"
            ev  = None
            try:
                ev = t.get(key, "").format(value=rval)
            except (KeyError, ValueError):
                ev = f"{fname} = {rval:.4f}"
            feats.append({
                "name": fname,
                "raw_value": rval,
                "shap_value": phi,
                "evidence": ev or f"{fname} = {rval:.4f}",
            })
        result.append({
            "name":        cname,
            "description": body.get("description", ""),
            "score":       raw.get(cname, 0.0),
            "share_pct":   round(share * 100, 1),
            "strength":    _strength(share),
            "signed_sum":  sum(shap_values.get(f, 0.0) for f in body.get("features", [])),
            "features":    sorted(feats, key=lambda x: abs(x["shap_value"]), reverse=True),
        })

    result.sort(key=lambda x: x["score"], reverse=True)
    return result[:top_n]


# ── Claude LLM ────────────────────────────────────────────────────────────────

def _llm_enabled() -> bool:
    return bool(os.getenv("ANTHROPIC_API_KEY", "").strip())


def call_claude(explanation_obj: dict) -> str | None:
    """Gọi Claude để diễn giải Explanation Object thành ngôn ngữ tự nhiên.
    Trả None nếu không có key hoặc lỗi → caller dùng template fallback.
    """
    if not _llm_enabled():
        return None
    try:
        r = httpx.post(
            CLAUDE_URL, timeout=45,
            headers={
                "x-api-key": os.getenv("ANTHROPIC_API_KEY"),
                "anthropic-version": "2023-06-01",
                "content-type": "application/json",
            },
            json={
                "model": CLAUDE_MODEL,
                "max_tokens": 500,
                "temperature": 0,
                "system": SYSTEM_PROMPT,
                "messages": [{
                    "role": "user",
                    "content": USER_TEMPLATE.format(
                        obj=json.dumps(explanation_obj, indent=2, ensure_ascii=False)
                    ),
                }],
            },
        )
        r.raise_for_status()
        texts = [b.get("text", "") for b in r.json().get("content", []) if b.get("type") == "text"]
        return "".join(texts).strip() or None
    except Exception as e:
        logger.warning("Claude loi, dung template fallback: %s", e)
        return None


def _template_fallback(obj: dict) -> str:
    """Fallback khi không có LLM key."""
    pred = obj.get("prediction", {})
    direction = "tang" if pred.get("direction") == "up" else "giam"
    top = obj.get("contexts", [{}])[0]
    top_name  = top.get("name", "?")
    top_share = top.get("share_pct", 0)
    lr = pred.get("log_return", 0)
    return (
        f"Du bao: vang {direction} {abs(lr)*100:.2f}% phien toi.\n"
        f"Yeu to chinh: {top_name} ({top_share:.0f}%).\n"
        f"Day la giai thich co che mo hinh, khong phai loi khuyen dau tu."
    )


# ── Main builder ──────────────────────────────────────────────────────────────

def build_full_explanation(
    *,
    w: np.ndarray,
    b: float,
    x_scaled: np.ndarray,
    x_raw: np.ndarray,
    feature_names: list[str],
    prediction_scaled: float,
    sigma20: float,
    concepts: dict[str, dict] | None = None,
    call_llm: bool = True,
) -> dict[str, Any]:
    """Pipeline đầy đủ: SHAP → Context → LLM.

    Args:
        w: trọng số Polyak-averaged.
        b: intercept.
        x_scaled: feature đã z-score (input vào model).
        x_raw: feature thô TRƯỚC z-score (dùng trong evidence template).
        feature_names: danh sách tên.
        prediction_scaled: ŷ_scaled = w·x + b.
        sigma20: σ20 để đổi về log return gốc.
        concepts: None → tự load từ concepts.yaml.
        call_llm: True → gọi Claude; False → chỉ template.

    Returns:
        dict với các key:
            prediction, shap_values, contexts,
            natural_language, llm_used, note
    """
    if concepts is None:
        concepts = _load_concepts()

    log_return = float(prediction_scaled * sigma20)
    feat_raw_dict = {n: float(x_raw[i]) for i, n in enumerate(feature_names)}

    # 1. SHAP
    shap_values = compute_shap_linear(w, b, x_scaled, feature_names)

    # 2. Context Engine
    contexts = compute_contexts(shap_values, feat_raw_dict, concepts)

    # 3. Assemble object
    obj: dict[str, Any] = {
        "prediction": {
            "log_return":  log_return,
            "direction":   "up" if log_return > 0 else "down" if log_return < 0 else "flat",
            "sigma20":     float(sigma20),
        },
        "shap_values":   {k: round(v, 6) for k, v in shap_values.items()},
        "contexts":      contexts,
        "note": (
            "SHAP tinh bang shap.LinearExplainer (background = zero vector, "
            "phu hop voi z-score dong bang). "
            "Giai thich co che mo hinh, khong phai loi khuyen dau tu."
        ),
    }

    # 4. LLM
    nl = call_claude(obj) if call_llm else None
    obj["natural_language"] = nl or _template_fallback(obj)
    obj["llm_used"] = nl is not None

    return obj



# ── Concept weight summary (đường đi trọng số) ───────────────────────────────

def concept_weight_summary(
    w: np.ndarray,
    feature_names: list[str],
    concepts: dict[str, dict] | None = None,
) -> dict[str, float]:
    """W_c = Σ w_i theo concept — dùng để theo dõi drift trọng số qua thời gian."""
    if concepts is None:
        concepts = _load_concepts()
    result: dict[str, float] = {}
    for cname, body in concepts.items():
        fi_list = [feature_names.index(f) for f in body.get("features", []) if f in feature_names]
        result[cname] = float(np.sum(w[fi_list])) if fi_list else 0.0
    return result


# ── CLI demo ──────────────────────────────────────────────────────────────────

def _demo(snapshot: bool) -> None:
    from final.experiment.config import load_detectors, load_experiment, load_tuned
    from final.experiment.continual import ContinualConfig, DetectorConfig
    from final.experiment.data import Dataset, Design, prepare
    from final.experiment.models import model_params
    from final.experiment.runner import run

    config   = load_experiment()
    dataset  = Dataset.load(config) if snapshot else Dataset.load_live(config)
    design   = Design.from_config("B", config)
    prepared = prepare(dataset, design, config)
    params   = model_params(config["models"]["sgd"], load_tuned()["models"]["sgd"])
    continual = ContinualConfig.build(config["continual"], **load_tuned()["continual"])
    ks = config["continual"]["feature_ks"]
    result = run(prepared, "sgd", params, continual,
                 DetectorConfig.from_dict(load_detectors()), 1, ks)

    p3  = result.models["p3"]
    row = len(prepared.dates) - 1
    w, b = p3.prediction_weights()
    x_scaled = prepared.X[row]
    x_raw    = dataset.X_raw[row]
    fname    = list(prepared.feature_names)
    pred_scaled = p3.predict(x_scaled)

    obj = build_full_explanation(
        w=w, b=b, x_scaled=x_scaled, x_raw=x_raw,
        feature_names=fname, prediction_scaled=pred_scaled,
        sigma20=float(prepared.sigma[row]),
    )

    import sys
    out = sys.stdout.buffer
    out.write(b"\n=== XAI Full Pipeline Demo ===\n")
    out.write(f"log return = {obj['prediction']['log_return']:+.5f}\n".encode())
    out.write(f"LLM used   = {obj['llm_used']}\n".encode())
    out.write(b"\nTop concepts:\n")
    for c in obj["contexts"]:
        out.write(f"  {c['share_pct']:5.1f}%  {c['strength']:8s}  {c['name']}\n".encode())
    out.write(b"\nNatural language:\n")
    out.write(obj["natural_language"].encode("utf-8"))
    out.write(b"\n")

    # Ghi JSON ra file
    out_path = Path(__file__).resolve().parent.parent.parent / "xai_full_demo.json"
    out_path.write_text(
        json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    out.write(f"\nJSON -> {out_path}\n".encode())
    out.flush()


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--snapshot", action="store_true")
    args = p.parse_args()
    _demo(snapshot=args.snapshot)




